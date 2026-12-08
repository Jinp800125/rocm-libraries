################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################


from ..ExecutionPolicy import isPersistent
from rocisa.code import Module, Label, ValueSet
from rocisa.instruction import SSendMsgRtnB32
from rocisa.container import vgpr, sgpr, SMEMModifiers, replaceHolder, EXEC,\
    VOP3PModifiers, ContinuousRegister
from rocisa.instruction import SAbsI32, SAddCU32, SAddI32, SAddU32, SAndB32, SBarrier, \
    SBranch, SBfmB32, SCBranchSCC0, SCBranchSCC1, SCMovB32, SCSelectB32, SCSelectB64, SCmpEQU32, SCmpEQU64, \
    SCmpGeI32, SCmpGeU32, SCmpGtI32, SCmpGtU32, SCmpLeU32, SCmpLtU32, SEndpgm, SFf1B32, SFlbitI32B32, \
    SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SLoadB32, \
    SMaxU32, SMinU32, SMovB32, SMovB64, SMulI32, SNop, SOrB32, SSExtI16toI32, SSleep, SStoreB32, SSubU32, SXorB32, \
    SWaitCnt, VAddF32, VAddF64, VAddPKF16, VAddU32, VLShiftRightB32, VMovB32, VMovB64, VMulF32, VMulF64, \
    VReadfirstlaneB32, VReadlaneB32, VWritelaneB32, VCvtBF16toFP32, VCvtU32toF32, VCvtU32toF64, VRcpIFlagF32, \
    VRcpF64, VCvtF32toU32, VCvtF64toU32, VMulU32U24, VMulLOU32, VSubU32, VCmpXGeU32, VCmpXGtU32, VCmpXEqU32
from rocisa.functions import scalarStaticDivideAndRemainder, sMagicDiv2, \
    vectorStaticMultiply, BranchIfNotZero, scalarUInt24DivideAndRemainder, \
    vectorUInt32CeilDivideAndRemainder

from ..Common import roundUp, log2, ceilDivide, clusterEnabled, persistentSpatialCluster

def clusterRemapEnabled(kernel):
    """True when ClusterAIDRemap is emitted. It then exits the padded work-groups of the
    rounded-up grid itself, at their remapped position, whenever the remap runs."""
    cs, ck = kernel["ClusterDim"]
    return (clusterEnabled(kernel["ClusterDim"]) and kernel["ClusterAIDMapping"] != -1
            and not isPersistent(kernel) and not len(kernel["SpaceFillingAlgo"])
            and not cs & (cs - 1) and not ck & (ck - 1))

def persistentClusterAIDRemapEnabled(kernel):
    """True when PersistentClusterAIDRemap is emitted."""
    return persistentSpatialCluster(kernel) and kernel["ClusterAIDMapping"] == -2

def PersistentClusterAIDRemap(writer, kernel, sgprGrid):
    """Renumber persistent cluster workers so each AID's GL2 serves a contiguous half of them.

    A persistent spatial-cluster worker is one hardware cluster, id w in WorkGroup0, and w alone
    fixes the work it owns: for StreamK the DP tiles w + k*W, then a contiguous SK range; for
    DataParallel the cluster blocks w + k*W. Contiguous ids therefore touch contiguous blocks
    at every step. Clusters are dispatched round-robin over 8 XCCs; XCCs [0,4) and [4,8) form
    the two AIDs. With W workers (sgprGrid, in clusters) and Wf = W - W % 8, each of the first
    Wf workers reads its xcc from MSG_RTN_GET_SE_AID_ID and takes
        w' = aid * Wf/2 + (w//8)*4 + xcc%4,  aid = xcc // 4
    The last W % 8 keep their id. Everything downstream (tiles, iteration range, partial slot,
    fixup flags) is derived from w', so it stays consistent.

    For StreamK each AID then owns a contiguous half of the cluster blocks;
    ClusterTileMapping.materialize orders them so that half is a split along the dim that
    duplicates the smaller operand (split N when M <= N, else split M), as ClusterAIDRemap does
    for non-persistent DataParallel.

    As for ClusterAIDRemap, w -> w' is a bijection only if the dispatch is strictly round-robin
    over XCCs within the launch. Otherwise two workers share a w' and the blocks of the missing
    one are never computed; for StreamK the fixup of its tile also waits on a flag that is never
    set.
    """
    module = Module("PersistentClusterAIDRemap")
    if not persistentClusterAIDRemapEnabled(kernel):
        return module
    numXCC, xccPerAID = 8, 4

    module.addComment1("remap persistent cluster workers onto AIDs: one contiguous half of the workers per GL2")
    labelEnd = Label(writer.labels.getNameInc("ClusterWorkerAIDRemapEnd"), "")
    with writer.allocTmpSgpr(3, tag="ClusterWorkerAIDRemap") as tmp:
        sHalf, sX, sT = tmp.idx, tmp.idx + 1, tmp.idx + 2
        module.add(SAndB32(dst=sgpr(sHalf), src0=sgpr(sgprGrid), src1=hex(~(numXCC - 1) & 0xFFFFFFFF), comment="Wf = W - W % 8"))
        module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr(sHalf), comment="w >= Wf: keep the id"))
        module.add(SCBranchSCC1(labelName=labelEnd.getLabelName()))
        module.add(SSendMsgRtnB32(dst=sgpr(sX), src=135, comment="MSG_RTN_GET_SE_AID_ID, [31:16] = XCC"))
        module.add(SWaitCnt(kmcnt=0, comment="wait SE_AID_ID"))
        module.add(SLShiftRightB32(dst=sgpr(sX), shiftHex=hex(16), src=sgpr(sX)))
        module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(numXCC - 1), comment="xcc from hardware"))
        module.add(SLShiftRightB32(dst=sgpr(sHalf), shiftHex=hex(1), src=sgpr(sHalf), comment="Wf / 2"))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(log2(xccPerAID)), src=sgpr(sX), comment="aid"))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sHalf), comment="aid * Wf/2"))
        module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(xccPerAID - 1), comment="xcc % 4"))
        module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sX), comment="aid * Wf/2 + xcc % 4"))
        module.add(SLShiftRightB32(dst=sgpr("WorkGroup0"), shiftHex=hex(log2(numXCC)), src=sgpr("WorkGroup0"), comment="w // 8"))
        module.add(SLShiftLeftB32(dst=sgpr("WorkGroup0"), shiftHex=hex(log2(xccPerAID)), src=sgpr("WorkGroup0"), comment="(w // 8) * 4"))
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sT), comment="w' = aid*Wf/2 + (w//8)*4 + xcc%4"))
    module.add(labelEnd)
    return module

def scalarUInt24DivideAndRemainderPair(qReg, dReg, divReg, rReg, tmpVgprRes, wavewidth, doRemainder=True, doQuotient=True):

    module = Module()
    tmpVgpr = tmpVgprRes.idx
    tmpVgpr1 = tmpVgprRes.idx+2
    divRegVgpr = tmpVgprRes.idx+4
    dRegVgpr = tmpVgprRes.idx+5
    module.addComment0("Start of pair-wise integer division. [s%s / s%s, s%s / s%s]"%(str(dReg[0]), str(divReg[0]), str(dReg[1]), str(divReg[1])))
    module.add(VMovB32(dst=vgpr(tmpVgpr), src=sgpr(divReg[0]), comment=""))
    module.add(VWritelaneB32(dst=vgpr(tmpVgpr), src0=sgpr(divReg[1]), src1=1, comment=""))
    module.add(VMovB32(dst=vgpr(tmpVgpr1), src=sgpr(dReg[0]), comment=""))
    module.add(VWritelaneB32(dst=vgpr(tmpVgpr1), src0=sgpr(dReg[1]), src1=1, comment=""))

    module.add(VMovB32(dst=vgpr(divRegVgpr), src=vgpr(tmpVgpr), comment=""))
    module.add(VMovB32(dst=vgpr(dRegVgpr), src=vgpr(tmpVgpr1), comment=""))

    module.add(VCvtU32toF64(dst=vgpr(tmpVgpr,2), src=vgpr(tmpVgpr)))
    module.add(VRcpF64(dst=vgpr(tmpVgpr,2), src=vgpr(tmpVgpr,2)))
    module.add(VCvtU32toF64(dst=vgpr(tmpVgpr1,2), src=vgpr(tmpVgpr1)))
    module.add(VMulF64(dst=vgpr(tmpVgpr,2), src0=vgpr(tmpVgpr,2), src1=vgpr(tmpVgpr1,2)))
    module.add(VCvtF64toU32(dst=vgpr(tmpVgpr), src=vgpr(tmpVgpr,2)))

    module.add(VMulLOU32(dst=vgpr(tmpVgprRes.idx+1), src0=vgpr(tmpVgpr), src1=vgpr(divRegVgpr), comment=""))
    module.add(VSubU32(dst=vgpr(tmpVgpr1), src0=vgpr(dRegVgpr), src1=vgpr(tmpVgprRes.idx+1)))
    module.add(VCmpXGeU32(EXEC(), vgpr(tmpVgpr1), vgpr(divRegVgpr)))
    module.add(VAddU32(dst=vgpr(tmpVgpr), src0=vgpr(tmpVgpr), src1=1))

    if wavewidth == 64:
        module.add(SMovB64(dst=EXEC(), src=-1, comment="reset mask"))
    else:
        module.add(SMovB32(dst=EXEC(), src=-1, comment="reset mask"))

    if doRemainder:
        module.add(VMulLOU32(dst=vgpr(tmpVgprRes.idx+1), src0=vgpr(tmpVgpr), src1=vgpr(divRegVgpr), comment=""))
        module.add(VSubU32(dst=vgpr(tmpVgpr1), src0=vgpr(dRegVgpr), src1=vgpr(tmpVgprRes.idx+1)))

    if doQuotient:
        module.addComment0("Store quotients to [s%u, s%u]"%(qReg[0], qReg[1]))
        module.add(VReadlaneB32(dst=sgpr(qReg[0]), src0=vgpr(tmpVgpr), src1=0, comment=""))
        module.add(VReadlaneB32(dst=sgpr(qReg[1]), src0=vgpr(tmpVgpr), src1=1, comment=""))
    else:
        module.add(SNop(waitState=0, comment=""))

    if doRemainder:
        module.addComment0("Store remainders to [s%u, s%u]"%(rReg[0], rReg[1]))
        module.add(VReadlaneB32(dst=sgpr(rReg[0]), src0=vgpr(tmpVgpr1), src1=0, comment=""))
        module.add(VReadlaneB32(dst=sgpr(rReg[1]), src0=vgpr(tmpVgpr1), src1=1, comment=""))

    module.addComment0("End of pair-wise integer division. [s%s / s%s, s%s / s%s]"%(str(dReg[0]), str(divReg[0]), str(dReg[1]), str(divReg[1])))
    return module

def wgmXCC(writer, kernel, tmpSgprNumWorkGroups):
    ##  WGM sgpr bit layout (StreamK path, WorkGroupMappingXCC == -1):
    ##
    ##   31────22  21──14  13──10  9────0
    ##  ┌──────────┬──────┬──────┬──────────┐
    ##  │  K (10)  │ck(8) │XCC(4)│ WGM(10)  │
    ##  └──────────┴──────┴──────┴──────────┘
    ##
    ##  WGM     [9:0]    Workgroup mapping (signed 10-bit, range -511..511).
    ##  WGMXCC  [13:10]  Number of XCDs (0-15). Mapping skipped when <= 1.
    ##  chunk   [21:14]  Chunk size for chiplet_transform_chunked (0-255).
    ##  K       [31:22]  Split-K factor for K-Coherent reorder (0-1023).
    ##                   K > 1 enables chunked K-Coherent: K-first->K-last
    ##                   conversion runs first, then chiplet_transform_chunked
    ##                   distributes K-last positions across XCDs.
    ##
    module = Module("WGMXCC")
    module.addComment1("remap workgroup to XCCs")

    sgprWGM = "WGM"
    label_skipWGMXCC = Label(label="skip_WGMXCC", comment="skip WGMXCC if no enough WGs to remap")

    if clusterEnabled(kernel["ClusterDim"]):
        module.add(SBranch(label_skipWGMXCC.getLabelName()))
    if(isPersistent(kernel) and kernel["WorkGroupMappingXCC"] == -1):
        SgprWGMXCC    = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprWGMXCC")
        SgprChunkSize = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprChunkSize", preventOverflow=False)
        SgprK         = writer.sgprPool.checkOut(1, tag="wgmXCC_SgprK", preventOverflow=False)
        SgprIndex     = "WorkGroup0"

        module.addComment0("Extract WGMXCC [13:10]")
        module.add(SLShiftRightB32(dst=sgpr(SgprWGMXCC), shiftHex=hex(10), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprWGMXCC), src0=sgpr(SgprWGMXCC), src1=hex(0xF), comment=""))
        module.add(SCmpGtU32(src0=sgpr(SgprWGMXCC), src1=1, comment="No mapping if WGMXCC <= 1"))
        module.add(SCBranchSCC0(label_skipWGMXCC.getLabelName()))

        module.addComment0("Extract chunk [21:14], K [31:22]")
        module.add(SLShiftRightB32(dst=sgpr(SgprChunkSize), shiftHex=hex(14), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprChunkSize), src0=sgpr(SgprChunkSize), src1=hex(0xFF), comment=""))
        module.add(SLShiftRightB32(dst=sgpr(SgprK), shiftHex=hex(22), src=sgpr(sgprWGM), comment=""))
        module.add(SAndB32(dst=sgpr(SgprK), src0=sgpr(SgprK), src1=hex(0x3FF), comment=""))

        label_skipChunked = Label(label="skip_chunked", comment="skip chunked remap; fall to contiguous group")
        label_kcoherent   = Label(label="kcoherent", comment="chunked K-Coherent path")

        # Path selection:
        #   chunk <= 1               -> contiguous group only
        #   chunk > 1, K <= 1        -> plain chunked
        #   chunk > 1, K  > 1        -> chunked K-Coherent
        module.addComment0("chunk > 1 required for both plain chunked and K-Coherent")
        module.add(SCmpGtU32(src0=sgpr(SgprChunkSize), src1=1, comment="chunk > 1?"))
        module.add(SCBranchSCC0(label_skipChunked.getLabelName()))
        module.addComment0("chunk > 1: K > 1 -> K-Coherent; else plain chunked")
        module.add(SCmpGtU32(src0=sgpr(SgprK), src1=1, comment="K > 1?"))
        module.add(SCBranchSCC1(label_kcoherent.getLabelName()))
        module.add(chiplet_transform_chunked(writer, kernel, SgprWGMXCC, SgprIndex, tmpSgprNumWorkGroups, SgprChunkSize))
        module.add(SBranch(label_skipWGMXCC.getLabelName()))

        # ---- Chunked K-Coherent path (K > 1) ----
        module.add(label_kcoherent)
        """
        Step 1: K-first -> K-last conversion for the first K*MN WGs.
          K = split_factor (floor division), MN = numWGs / K.
          K*MN <= numWGs; tail WGs (>= K*MN) are identity-mapped.
        Step 2: chiplet_transform_chunked distributes K-last positions across XCDs.

        Use the preloaded tmpSgprNumWorkGroups (== skGrid) for the dividend so we
        avoid waiting on the bulk SMEM load for sgpr[skGrid].
        """
        label_skipKConvert = Label(label="skip_kconvert", comment="tail WG: skip K-first to K-last conversion")

        with writer.allocTmpSgpr(4, 2) as tmpSgprKC:
            sgprMN     = tmpSgprKC.idx
            sgprKval   = tmpSgprKC.idx + 1
            sgprMNval  = tmpSgprKC.idx + 2
            sgprKMN    = tmpSgprKC.idx + 3

            tmpVgpr    = writer.vgprPool.checkOutAligned(6, 2)
            tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

            module.addComment0("Pair divmod: [MN, mn] = [numWGs, WG0] / [K, K], remainders [_, k]")
            module.add(scalarUInt24DivideAndRemainderPair(
                qReg=[sgprMN, sgprMNval],
                dReg=[tmpSgprNumWorkGroups, "WorkGroup0"],
                divReg=[SgprK, SgprK],
                rReg=[sgprKMN, sgprKval],
                tmpVgprRes=tmpVgprRes,
                wavewidth=kernel["WavefrontSize"],
                doRemainder=True))
            writer.vgprPool.checkIn(tmpVgpr)

            module.addComment0("K_MN = K * MN; skip conversion for tail WGs")
            module.add(SMulI32(dst=sgpr(sgprKMN), src0=sgpr(SgprK), src1=sgpr(sgprMN)))
            module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr(sgprKMN), comment="WorkGroup0 >= K*MN?"))
            module.add(SCBranchSCC1(label_skipKConvert.getLabelName()))

            module.addComment0("WorkGroup0 = mn + MN * k  (K-last position)")
            module.add(SMulI32(dst=sgpr(sgprKval), src0=sgpr(sgprMN), src1=sgpr(sgprKval)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(sgprMNval), src1=sgpr(sgprKval)))

        module.add(label_skipKConvert)
        module.addComment0("chiplet_transform_chunked in K-last space")
        module.add(chiplet_transform_chunked(writer, kernel, SgprWGMXCC, SgprIndex, tmpSgprNumWorkGroups, SgprChunkSize))
        module.add(SBranch(label_skipWGMXCC.getLabelName()))

        # ---- Contiguous group path (chunk <= 1) ----
        module.add(label_skipChunked)
        """
        Contiguous group formula:
          x, g   = divmod(old_wg, WGMXCC)
          q, r   = divmod(numWGs, WGMXCC)
          group  = q + (1 if g < r else 0)
          offset = 0 if g < r else r
          new    = x + offset + g * group
        """
        with writer.allocTmpSgpr(6, 2, tag="wgmXCC_tmpSgprRes") as tmpSgprRes:
            SgprX      = tmpSgprRes.idx + 1
            SgprG      = tmpSgprRes.idx + 2
            SgprQ      = tmpSgprRes.idx + 3
            SgprR      = tmpSgprRes.idx + 4
            SgprO      = tmpSgprRes.idx + 5
            # Reuse some sgprs
            tmpSgpr = SgprWGMXCC
            group   = SgprQ

            tmpVgpr     = writer.vgprPool.checkOutAligned(4,2, tag="wgmXCC_tmpVgpr")
            tmpVgprRes  = ContinuousRegister(tmpVgpr, 4)

            module.addComment0("divmod(old_wg, WGMXCC)")
            module.add(scalarUInt24DivideAndRemainder(qReg=SgprX, rReg=SgprG, dReg="WorkGroup0", divReg=SgprWGMXCC, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            module.addComment0("divmod(numWGs, WGMXCC) -- preloaded tmpSgprNumWorkGroups (== skGrid)")
            module.add(scalarUInt24DivideAndRemainder(qReg=SgprQ, rReg=SgprR, dReg=tmpSgprNumWorkGroups, divReg=SgprWGMXCC, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            writer.vgprPool.checkIn(tmpVgpr)
            module.add(SCmpLtU32(src0=sgpr(SgprG), src1=sgpr(SgprR)))
            module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=hex(1), src1=hex(0), comment="Select multiplier"))
            module.add(SCSelectB32(dst=sgpr(SgprO), src0=hex(0), src1=sgpr(SgprR), comment="Select remainder"))
            module.add(SAddU32(dst=sgpr(group), src0=sgpr(SgprQ), src1=sgpr(tmpSgpr), comment="Adjust multiplier"))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(SgprX), src1=sgpr(SgprO)))
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(SgprG), src1=sgpr(group)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr)))

        writer.sgprPool.checkIn(SgprWGMXCC)
        writer.sgprPool.checkIn(SgprChunkSize)
        writer.sgprPool.checkIn(SgprK)
        module.add(label_skipWGMXCC)
    else:
        with writer.allocTmpSgpr(6, 2, tag="wgmXCC_tmpSgprRes2") as tmpSgprRes:
            tmpSgpr      = tmpSgprRes.idx
            tmpSgpr0     = tmpSgpr+1
            tmpSgpr1     = tmpSgpr0+1
            tmpSgpr2     = tmpSgpr1+1
            WGMXCCSgpr   = tmpSgpr2+1
            CU_CountSgpr = WGMXCCSgpr+1

            module.add(SLShiftRightB32(dst=sgpr(WGMXCCSgpr), shiftHex=hex(16), src=sgpr(sgprWGM), comment="Get WGMXCC"))
            module.add(SFf1B32(dst=sgpr(WGMXCCSgpr), src=sgpr(WGMXCCSgpr), comment="Get log(WGMXCC)"))
            module.add(SLShiftRightB32(dst=sgpr(CU_CountSgpr), shiftHex=hex(22), src=sgpr(sgprWGM), comment="Get CU_Count"))

            module.addComment0("remap WGs if WGMXCC > 1 ( log(WGMXCC) > 0 )")
            module.add(SCmpGtI32(src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SCBranchSCC0(label_skipWGMXCC.getLabelName()))

            module.addComment0("only remap WGs in the range")
            tmpVgpr     = writer.vgprPool.checkOutAligned(4,2, tag="wgmXCC_tmpVgpr2")
            tmpVgprRes  = ContinuousRegister(tmpVgpr, 4)
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgprNumWorkGroups)))
            module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr0)))
            module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr0)))
            module.add(SCBranchSCC1(label_skipWGMXCC.getLabelName()))

            label_XCCG_nonzero = Label(label="XCCG_nonzero", comment="")
            module.add(SCmpEQU32(src0=sgpr(CU_CountSgpr), src1=0, comment="CU_Count == 0 ?"))
            module.add(SCBranchSCC0(label_XCCG_nonzero.getLabelName()))

            # CU_count == 0
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr0), shiftHex=sgpr(WGMXCCSgpr), src=sgpr("WorkGroup0")))
            module.add(SBfmB32(dst=sgpr(tmpSgpr1), src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SAndB32(dst=sgpr(tmpSgpr1), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr1)))
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr2), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgprNumWorkGroups)))
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(tmpSgpr2)))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))
            module.add(SBranch(label_skipWGMXCC.getLabelName()))

            # CU_count > 0
            module.add(label_XCCG_nonzero)
            module.addComment0("temp0 = (wg//CU_Count)*CU_Count")
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr0, dReg="WorkGroup0", divReg=CU_CountSgpr, rReg=tmpSgpr1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            module.add(SMulI32(dst=sgpr(tmpSgpr0), src0=sgpr(tmpSgpr0), src1=sgpr(CU_CountSgpr)))
            module.addComment0("temp1 = (wg%CU_Count)//WGMXCC")
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr1), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr1)))
            module.addComment0("temp0 = temp0 + temp1")
            module.add(SAddU32(dst=sgpr(tmpSgpr0), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))
            module.addComment0("temp1 = (wg%WGMXCC) * ((WGs - (WGs//CU_Count) * CU_Count) if (wg > (WGs//CU_Count) * CU_Count) else CU_Count)//WGMXCC")
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr1, dReg=tmpSgprNumWorkGroups, divReg=CU_CountSgpr, rReg=-1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(CU_CountSgpr)))
            module.add(SSubU32(dst=sgpr(tmpSgpr2), src0=sgpr(tmpSgprNumWorkGroups), src1=sgpr(tmpSgpr1)))
            module.add(SCmpGtU32(src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr1)))
            module.add(SCSelectB32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr2), src1=sgpr(CU_CountSgpr)))
            module.add(SLShiftRightB32(dst=sgpr(tmpSgpr1), shiftHex=sgpr(WGMXCCSgpr), src=sgpr(tmpSgpr1)))
            module.add(SBfmB32(dst=sgpr(tmpSgpr2), src0=sgpr(WGMXCCSgpr), src1=0))
            module.add(SAndB32(dst=sgpr(tmpSgpr2), src0=sgpr("WorkGroup0"), src1=sgpr(tmpSgpr2)))
            writer.vgprPool.checkIn(tmpVgpr)
            module.add(SMulI32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(tmpSgpr2)))
            module.addComment0("WorkGroup0 = temp0 + temp1")
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr1)))

            module.add(label_skipWGMXCC)

    return module

def decodeWGM(kernel, dst, sgprWGM):
    """The signed WorkGroupMapping value packed into the runtime field sgprWGM."""
    module = Module("decodeWGM")
    module.add(SMovB32(dst=sgpr(dst), src=sgpr(sgprWGM), comment="Restore WGM"))
    if(kernel["WorkGroupMappingXCC"] == -1):
        # New bit layout: WGM is in bits [9:0] (10-bit signed, range -511..511).
        # Sign-extend from bit 9: (val & 0x3FF) ^ 0x200 - 0x200
        module.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x3FF), comment="extract bits [9:0]"))
        module.add(SXorB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x200), comment="flip sign bit"))
        module.add(SSubU32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0x200), comment="sign-extend 10-bit"))
    else:
        module.add(SSExtI16toI32(dst=sgpr(dst), src=sgpr(dst), comment="Restore WGM"))
    return module

def DefaultWGM(writer, kernel, sgprWGM, wg0="WorkGroup0", wg1="WorkGroup1"):
    """Remap the tile coordinates in wg0/wg1 in place.

    ReuseAcrossPersistent passes scratch registers to learn which M-tile a tile
    it has not claimed yet will read; everyone else remaps WorkGroup0/1.
    """
    module = Module("graWGMCalc")
    module.addComment0("WGM Calculation")

    # We allocate a temp sgpr and keep sgpr[WGM] untouched.
    tmpWGM = writer.sgprPool.checkOut(1, tag="DefaultWGM_tmpWGM")
    module.add(decodeWGM(kernel, tmpWGM, sgprWGM))

    wgmLabel         = Label(label=writer.labels.getNameInc("WGM"), comment="")
    wgmLabelPositive = Label(label=writer.labels.getNameInc("WGMPositive"), comment="")

    if clusterEnabled(kernel["ClusterDim"]):
      # tmpWGM holds the decoded, signed WGM; ClusterAIDRemap uses it as the band height in
      # clusters, then the WG-unit WGM below is skipped so the order is not applied twice.
      module.add(ClusterAIDRemap(writer, kernel, tmpWGM))
      module.add(SBranch(wgmLabel.getLabelName()))

    module.add(SCmpGtI32(src0=sgpr(tmpWGM), src1=1, comment="WGM > 1 ?"))
    module.add(SCBranchSCC1(labelName=wgmLabelPositive.getLabelName(), comment="branch if WGM > 1"))
    with writer.allocTmpSgprList(nums=[2,1,1], tag="DefaultWGM_tmpSgprInfoList") as tmpSgprInfoList:
        wgmDivisor = tmpSgprInfoList[0].idx
        wgmDivisor2 = tmpSgprInfoList[0].idx + 1
        blockId2 = tmpSgprInfoList[1].idx
        wgSerial2 = tmpSgprInfoList[2].idx
        wgmDivisorMagicNumber = tmpSgprInfoList[0].idx + 1
        wgmAbs = tmpWGM
        tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)

        # TODO: Unify this when sgpr is enough
        for wgmType in [True, False]: # Negative/Positive
            if wgmType:
                workgroupFirst = wg1
                workgroupSecond = wg0
                numWorkgroupsFirst = "NumWorkGroups1"
                numWorkgroupsSecond = "NumWorkGroups0"
            else:
                workgroupFirst = wg0
                workgroupSecond = wg1
                numWorkgroupsFirst = "NumWorkGroups0"
                numWorkgroupsSecond = "NumWorkGroups1"

            if not wgmType:
                module.add(wgmLabelPositive)
                module.add(SMovB32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="WGM"))
            else:
                module.add(SCmpGeI32(src0=sgpr(tmpWGM), src1=0, comment="WGM >= 0 ?"))
                module.add(SCBranchSCC1(labelName=wgmLabel.getLabelName(), comment="branch if WGM >= 0"))
                module.add(SAbsI32(dst=sgpr(wgmAbs), src=sgpr(tmpWGM), comment="abs(WGM)"))
            # note this overwrites blockId2+1
            module.add(scalarUInt24DivideAndRemainder(qReg=blockId2, dReg=workgroupSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
            module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="quotient * non-magic divisor"))
            module.add(SSubU32(dst=sgpr(wgSerial2), src0=sgpr(workgroupSecond), src1=sgpr(wgSerial2), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(numWorkgroupsFirst), comment="(wg1 %% WGM)*%s"%numWorkgroupsFirst))
            module.add(SAddU32(dst=sgpr(wgSerial2), src0=sgpr(wgSerial2), src1=sgpr(workgroupFirst), comment="wgSerial = wg0 + (wg1 %% WGM)*%s"%numWorkgroupsFirst))

            module.add(scalarUInt24DivideAndRemainder(qReg=wgmDivisor, dReg=numWorkgroupsSecond, divReg=wgmAbs, rReg=wgSerial2, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
            module.add(SMulI32(dst=sgpr(wgmDivisor2), src0=sgpr(wgmAbs), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
            module.add(SSubU32(dst=sgpr(wgmDivisorMagicNumber), src0=sgpr(numWorkgroupsSecond), src1=sgpr(wgmDivisor2), comment="%s=remainder"%numWorkgroupsSecond))
            module.add(SCmpEQU32(src0=sgpr(wgmDivisorMagicNumber), src1=0, comment="remainder == 0 ?"))
            module.add(SCMovB32(dst=sgpr(wgmDivisorMagicNumber), src=sgpr(wgmAbs), comment="remainder = WGM if remainder == 0"))

            module.add(SCmpGeU32(src0=sgpr(blockId2), src1=sgpr(wgmDivisor), comment="blockId >= numFullBlocks ?"))
            module.add(SCSelectB32(dst=sgpr(wgmDivisor), src0=sgpr(wgmDivisorMagicNumber), src1=sgpr(wgmAbs)))

            # For WGM >= 1
            # WorkGroup0 = wgSerial2 / wgmDivisor
            # WorkGroup1 = wgSerial2 - (wgmDivisor * WorkGroup0)
            module.add(scalarUInt24DivideAndRemainder(qReg=workgroupFirst, dReg=wgSerial2, divReg=wgmDivisor, rReg=workgroupSecond, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
            module.add(SMulI32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupFirst), src1=sgpr(wgmDivisor), comment="quotient * non-magic divisor"))
            module.add(SSubU32(dst=sgpr(workgroupSecond), src0=sgpr(wgSerial2), src1=sgpr(workgroupSecond), comment="%s=remainder"%workgroupSecond))
            module.add(SMulI32(dst=sgpr(blockId2), src0=sgpr(blockId2), src1=sgpr(wgmAbs), comment="blockId * WGM"))
            module.add(SAddU32(dst=sgpr(workgroupSecond), src0=sgpr(workgroupSecond), src1=sgpr(blockId2), comment="wg1 += blockId * WGM"))
            if wgmType:
                module.add(SBranch(wgmLabel.getLabelName()))

    module.add(wgmLabel)

    writer.sgprPool.checkIn(tmpWGM)
    tmpVgprRes = None
    writer.vgprPool.checkIn(tmpVgpr)

    return module

def ClusterAIDRemap(writer, kernel, sgprWGM):
    """Permute cluster ids so each AID's GL2 serves a contiguous half of the cluster grid.

    Clusters are dispatched round-robin over 8 XCCs; XCCs [0,4) and [4,8) form the two AIDs,
    each with its own GL2. With ClusterAIDMapping == -2 each cluster reads its xcc from
    MSG_RTN_GET_SE_AID_ID. Over a Cx x Cy cluster grid (the launch grid rounded up to
    ClusterDim) with Nc = Cx*Cy and Nf = Nc - Nc % 8, the first Nf dispatch ids c get
        aid = xcc // 4,  j = (c//8)*4 + xcc%4  in [0, Nf/2)
    If the hardware dispatch is strictly round-robin over XCCs within the launch, then
    xcc = (c + s) % 8 for a fixed starting XCC s and (aid, j) is a bijection onto
    {0,1} x [0, Nf/2).

    The grid is split along N (both GL2s read all of A, B is read once) or along M, whichever
    duplicates the smaller operand; an odd number of clusters along the split dim is handled by
    the middle row below. With S clusters along the split
    dim and F along the other, AID a owns the S0 x F rectangle at a*(S - S0), S0 = S // 2,
    R = S0*F. j < R lands in that rectangle at index j. The rest goes to a pool, in order:
    AID0 then AID1 overflow (j - R, when Nf/2 > R), then the last Nc % 8 clusters; the pool
    fills the middle row (when S is odd), then rectangle indices [Nf/2, R) of AID0, then of AID1.

    Inside a rectangle the runtime WorkGroupMapping orders clusters, in cluster units:
    |WGM| <= 1 keeps row-major order along the split dim; otherwise H = |WGM| and, as in
    DefaultWGM, WGM > 0 bands along cy and WGM < 0 along cx. With Lp clusters along the
    banded dim and Lq along the other, b = j // (H*Lq), r = j % (H*Lq), h = min(H, Lp - b*H):
    p = b*H + r % h, q = r // h. Peer positions inside a cluster are kept.

    For a whole-cluster grid with Nc % 8 == 0 and an even S there is no pool and this is the
    plain half split. Otherwise a cluster can move between the boundary and the interior, so the padded
    work-groups exit here at their remapped position (clusterPadEarlyExit leaves them alive
    while the remap runs) and the multicast masks reduced to the real peers in the prologue
    are recomputed for the remapped position.

    Skipped at runtime unless GSU == 1.
    """
    module = Module("ClusterAIDRemap")
    cs, ck = kernel["ClusterDim"]
    if not clusterRemapEnabled(kernel):
        return module
    numXCC, xccPerAID = 8, 4
    log2cs, log2ck = int(log2(cs)), int(log2(ck))

    module.addComment1("remap clusters onto AIDs: one contiguous half of the cluster grid per GL2")
    labelEnd      = Label(writer.labels.getNameInc("ClusterAIDRemapEnd"), "")
    labelLeftover = Label(writer.labels.getNameInc("ClusterAIDLeftover"), "")
    labelPool     = Label(writer.labels.getNameInc("ClusterAIDPool"), "")
    labelRect     = Label(writer.labels.getNameInc("ClusterAIDRect"), "")
    labelBand     = Label(writer.labels.getNameInc("ClusterAIDBand"), "")
    labelMap      = Label(writer.labels.getNameInc("ClusterAIDMap"), "")

    with writer.allocTmpSgpr(16, tag="ClusterAIDRemap") as tmp:
        sCx, sCy, sHalf, sC, sX, sSM, sS, sF, sS0, sR, sMid, sOv, sU, sRect, sIdx, sT = range(tmp.idx, tmp.idx + 16)

        # ---- preconditions: otherwise skip the remap and keep the original cluster order ----
        if kernel["GlobalSplitU"] != 0:
            module.add(SAndB32(dst=sgpr(sT), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
            module.add(SCmpEQU32(src0=sgpr(sT), src1=1, comment="GSU == 1?"))
            module.add(SCBranchSCC0(labelName=labelEnd.getLabelName()))
        module.add(SAddU32(dst=sgpr(sCx), src0=sgpr("NumWorkGroups0"), src1=cs - 1))
        module.add(SLShiftRightB32(dst=sgpr(sCx), shiftHex=hex(log2cs), src=sgpr(sCx), comment="Cx = ceil(tilesM / Cs)"))
        module.add(SAddU32(dst=sgpr(sCy), src0=sgpr("NumWorkGroups1"), src1=ck - 1))
        module.add(SLShiftRightB32(dst=sgpr(sCy), shiftHex=hex(log2ck), src=sgpr(sCy), comment="Cy = ceil(tilesN / Ck)"))
        module.add(SMulI32(dst=sgpr(sHalf), src0=sgpr(sCx), src1=sgpr(sCy), comment="Nc"))
        module.add(SAndB32(dst=sgpr(sHalf), src0=sgpr(sHalf), src1=hex(~(numXCC - 1) & 0xFFFFFFFF), comment="Nf = Nc - Nc % 8"))

        # ---- dispatch id c of this cluster; keep only the peer position in WorkGroup0/1 ----
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(log2ck), src=sgpr("WorkGroup1"), comment="cy"))
        module.add(SMulI32(dst=sgpr(sC), src0=sgpr(sT), src1=sgpr(sCx)))
        module.add(SLShiftRightB32(dst=sgpr(sT), shiftHex=hex(log2cs), src=sgpr("WorkGroup0"), comment="cx"))
        module.add(SAddU32(dst=sgpr(sC), src0=sgpr(sC), src1=sgpr(sT), comment="c = cx + Cx*cy"))
        module.add(SAndB32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="peer x"))
        module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="peer y"))

        # ---- XCC this cluster runs on ----
        module.add(SSendMsgRtnB32(dst=sgpr(sX), src=135, comment="MSG_RTN_GET_SE_AID_ID, [31:16] = XCC"))
        module.add(SWaitCnt(kmcnt=0, comment="wait SE_AID_ID"))
        module.add(SLShiftRightB32(dst=sgpr(sX), shiftHex=hex(16), src=sgpr(sX)))
        module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(numXCC - 1), comment="xcc from hardware"))

        # ---- split dim: sSM = 0 split N (along cy), 1 split M (along cx) ----
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr("NumWorkGroups0"), src1=kernel["MacroTile0"], comment="M (A rows)"))
        module.add(SMulI32(dst=sgpr(sSM), src0=sgpr("NumWorkGroups1"), src1=kernel["MacroTile1"], comment="N (B cols)"))
        module.add(SCmpLeU32(src0=sgpr(sT), src1=sgpr(sSM), comment="duplicate the smaller operand"))
        module.add(SCSelectB32(dst=sgpr(sSM), src0=0, src1=1, comment="M <= N: split N, else split M"))

        # ---- S along the split dim, F along the other; AID rectangles S0 x F, R = S0*F ----
        module.add(SCmpEQU32(src0=sgpr(sSM), src1=1, comment="split M?"))
        module.add(SCSelectB32(dst=sgpr(sS), src0=sgpr(sCx), src1=sgpr(sCy), comment="S"))
        module.add(SCSelectB32(dst=sgpr(sF), src0=sgpr(sCy), src1=sgpr(sCx), comment="F"))
        module.add(SLShiftRightB32(dst=sgpr(sS0), shiftHex=hex(1), src=sgpr(sS), comment="S0 = S / 2"))
        module.add(SMulI32(dst=sgpr(sR), src0=sgpr(sS0), src1=sgpr(sF), comment="R = S0 * F"))
        module.add(SAndB32(dst=sgpr(sMid), src0=sgpr(sS), src1=1))
        module.add(SMulI32(dst=sgpr(sMid), src0=sgpr(sMid), src1=sgpr(sF), comment="middle row size: (S % 2) * F"))
        module.add(SLShiftRightB32(dst=sgpr(sHalf), shiftHex=hex(1), src=sgpr(sHalf), comment="Nf / 2"))
        module.add(SSubU32(dst=sgpr(sOv), src0=sgpr(sHalf), src1=sgpr(sR)))
        module.add(SSubU32(dst=sgpr(sU), src0=sgpr(sR), src1=sgpr(sHalf)))
        module.add(SCmpGeU32(src0=sgpr(sHalf), src1=sgpr(sR), comment="Nf/2 >= R?"))
        module.add(SCSelectB32(dst=sgpr(sOv), src0=sgpr(sOv), src1=0, comment="overflow per AID = max(0, Nf/2 - R)"))
        module.add(SCSelectB32(dst=sgpr(sU), src0=0, src1=sgpr(sU), comment="unfilled per rectangle = max(0, R - Nf/2)"))

        # ---- (aid, j) for the first Nf clusters; the last Nc % 8 go to the pool ----
        module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=hex(1), src=sgpr(sHalf), comment="Nf"))
        module.add(SCmpGeU32(src0=sgpr(sC), src1=sgpr(sT), comment="c >= Nf?"))
        module.add(SCBranchSCC1(labelName=labelLeftover.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr(sRect), shiftHex=hex(log2(xccPerAID)), src=sgpr(sX), comment="aid"))
        module.add(SLShiftRightB32(dst=sgpr(sIdx), shiftHex=hex(log2(numXCC)), src=sgpr(sC), comment="c // 8"))
        module.add(SLShiftLeftB32(dst=sgpr(sIdx), shiftHex=hex(log2(xccPerAID)), src=sgpr(sIdx), comment="(c // 8) * 4"))
        module.add(SAndB32(dst=sgpr(sX), src0=sgpr(sX), src1=hex(xccPerAID - 1), comment="xcc % 4"))
        module.add(SAddU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sX), comment="j = (c//8)*4 + xcc%4"))
        module.add(SCmpLtU32(src0=sgpr(sIdx), src1=sgpr(sR), comment="j < R: inside this AID's rectangle"))
        module.add(SCBranchSCC1(labelName=labelRect.getLabelName()))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sRect), src1=sgpr(sOv), comment="aid * overflow"))
        module.add(SSubU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sR)))
        module.add(SAddU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sT), comment="pool = aid*overflow + j - R"))
        module.add(SBranch(labelName=labelPool.getLabelName()))
        module.add(labelLeftover)
        module.add(SSubU32(dst=sgpr(sIdx), src0=sgpr(sC), src1=sgpr(sT), comment="c - Nf"))
        module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=hex(1), src=sgpr(sOv)))
        module.add(SAddU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sT), comment="pool = 2*overflow + c - Nf"))

        # ---- pool: middle row, then rectangle indices [Nf/2, R) of AID0, then of AID1 ----
        module.add(labelPool)
        module.add(SCmpLtU32(src0=sgpr(sIdx), src1=sgpr(sMid), comment="middle row?"))
        module.add(SCSelectB32(dst=sgpr(sCx), src0=sgpr(sS0), src1=0, comment="split coord = S0"))
        module.add(SCSelectB32(dst=sgpr(sCy), src0=sgpr(sIdx), src1=0, comment="other coord = pool"))
        module.add(SCBranchSCC1(labelName=labelMap.getLabelName()))
        module.add(SSubU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sMid)))
        module.add(SCmpGeU32(src0=sgpr(sIdx), src1=sgpr(sU), comment="past AID0's unfilled part?"))
        module.add(SCSelectB32(dst=sgpr(sRect), src0=1, src1=0, comment="rectangle"))
        module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sU), src1=0))
        module.add(SSubU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sT)))
        module.add(SAddU32(dst=sgpr(sIdx), src0=sgpr(sIdx), src1=sgpr(sHalf), comment="index = Nf/2 + pool"))

        # ---- index inside rectangle sRect -> (split coord, other coord) in sCx / sCy ----
        module.add(labelRect)
        tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "ClusterAIDRemap_div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)

        # divide(q, d, div, r): unsigned sgpr division, q = d // div, r = d % div.
        # q, d, div and r must be distinct; exact only for 24-bit values (cluster counts are far
        # below 2^24); clobbers SCC, so do not reuse a compare across it.
        def divide(q, d, div, r):
            return scalarUInt24DivideAndRemainder(qReg=q, dReg=d, divReg=div, rReg=r, tmpVgprRes=tmpVgprRes,
                                                  wavewidth=kernel["WavefrontSize"], doRemainder=True)

        # banded dim: sMid = 1 if it is the split dim. |WGM| <= 1 is row-major along the split dim
        # (H = 1, banded split dim); otherwise WGM > 0 bands along cy, i.e. the split dim for split N.
        # sHalf, sOv, sMid, sC, sX, sR, sU are dead past the pool.
        sH, sBS, sLp, sLq, sB, sQ, sP = sOv, sMid, sC, sX, sR, sU, sHalf
        module.add(SAbsI32(dst=sgpr(sH), src=sgpr(sgprWGM), comment="|WGM|"))
        module.add(SCmpGtU32(src0=sgpr(sH), src1=1, comment="WGM bands inside the rectangle?"))
        module.add(SCBranchSCC1(labelName=labelBand.getLabelName()))
        module.add(SMovB32(dst=sgpr(sH), src=1, comment="H = 1"))
        module.add(SMovB32(dst=sgpr(sBS), src=1, comment="row-major along the split dim"))
        module.add(labelBand)
        module.add(SCmpGtI32(src0=sgpr(sgprWGM), src1=0, comment="WGM > 0: bands along cy"))
        module.add(SCSelectB32(dst=sgpr(sT), src0=1, src1=0))
        module.add(SXorB32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sSM), comment="1: banded dim is the split dim"))
        module.add(SCmpEQU32(src0=sgpr(sH), src1=1))
        module.add(SCSelectB32(dst=sgpr(sBS), src0=1, src1=sgpr(sT)))
        module.add(SCmpEQU32(src0=sgpr(sBS), src1=1))
        module.add(SCSelectB32(dst=sgpr(sLp), src0=sgpr(sS0), src1=sgpr(sF), comment="Lp"))
        module.add(SCSelectB32(dst=sgpr(sLq), src0=sgpr(sF), src1=sgpr(sS0), comment="Lq"))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sH), src1=sgpr(sLq), comment="H * Lq"))
        module.add(divide(sB, sIdx, sT, sQ))
        module.add(SMulI32(dst=sgpr(sB), src0=sgpr(sB), src1=sgpr(sH), comment="b * H"))
        module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sLp), src1=sgpr(sB)))
        module.add(SMinU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sH), comment="h = min(H, Lp - b*H)"))
        module.add(divide(sLq, sQ, sT, sP))
        module.add(SAddU32(dst=sgpr(sP), src0=sgpr(sP), src1=sgpr(sB), comment="p = b*H + r % h"))
        writer.vgprPool.checkIn(tmpVgpr)
        module.add(SCmpEQU32(src0=sgpr(sBS), src1=1))
        module.add(SCSelectB32(dst=sgpr(sCx), src0=sgpr(sP), src1=sgpr(sLq), comment="split coord in rectangle"))
        module.add(SCSelectB32(dst=sgpr(sCy), src0=sgpr(sLq), src1=sgpr(sP), comment="other coord"))
        module.add(SSubU32(dst=sgpr(sT), src0=sgpr(sS), src1=sgpr(sS0)))
        module.add(SMulI32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sRect)))
        module.add(SAddU32(dst=sgpr(sCx), src0=sgpr(sCx), src1=sgpr(sT), comment="+ rect * (S - S0)"))

        # ---- (split coord, other coord) to (cx, cy) ----
        module.add(labelMap)
        module.add(SCmpEQU32(src0=sgpr(sSM), src1=1, comment="split M?"))
        module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sCy), src1=sgpr(sCx), comment="cy"))
        module.add(SCSelectB32(dst=sgpr(sHalf), src0=sgpr(sCx), src1=sgpr(sCy), comment="cx"))

        # ---- new (cx, cy) back to WorkGroup0/1, peer position unchanged ----
        module.add(SLShiftLeftB32(dst=sgpr(sHalf), shiftHex=hex(log2cs), src=sgpr(sHalf), comment="new cx * Cs"))
        module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sHalf), comment="WorkGroup0 = new cx * Cs + peer x"))
        module.add(SLShiftLeftB32(dst=sgpr(sT), shiftHex=hex(log2ck), src=sgpr(sT), comment="new cy * Ck"))
        module.add(SAddU32(dst=sgpr("WorkGroup1"), src0=sgpr("WorkGroup1"), src1=sgpr(sT), comment="WorkGroup1 = new cy * Ck + peer y"))

    # ---- padded peers of a boundary cluster exit at their remapped position ----
    labelPadExit   = Label(writer.labels.getNameInc("ClusterAIDRemapPadExit"), "")
    labelPadNoExit = Label(writer.labels.getNameInc("ClusterAIDRemapPadNoExit"), "")
    module.add(SCmpGeU32(src0=sgpr("WorkGroup0"), src1=sgpr("NumWorkGroups0"), comment="padded if WorkGroup0 >= tilesM"))
    module.add(SCBranchSCC1(labelName=labelPadExit.getLabelName()))
    module.add(SCmpLtU32(src0=sgpr("WorkGroup1"), src1=sgpr("NumWorkGroups1"), comment="real if WorkGroup1 < tilesN"))
    module.add(SCBranchSCC1(labelName=labelPadNoExit.getLabelName()))
    module.add(labelPadExit)
    module.add(SEndpgm(comment="padded work-group: exit before any load/barrier"))
    module.add(labelPadNoExit)

    module.add(clusterRemapMulticastMasks(writer, kernel))
    module.add(labelEnd)
    return module

def clusterRemapMulticastMasks(writer, kernel):
    """Recompute the multicast masks for the remapped cluster position.

    computeMulticastMaskReduction uses NumWorkGroups0/1 as scratch, so they are saved and
    restored around it."""
    from .ClusterLoad import ClusterLoadTDM
    module = Module("ClusterRemapMulticastMasks")
    clusterComp = ClusterLoadTDM.find(writer)
    if not (kernel["Multicast"] and clusterComp):
        return module
    cs, ck = kernel["ClusterDim"]
    module.addComment1("multicast masks of the remapped cluster position")
    with writer.allocTmpSgpr(7, tag="ClusterRemapMulticastMasks") as tmp:
        sTmp = tmp.idx
        module.add(SMovB32(dst=sgpr(sTmp + 5), src=sgpr("NumWorkGroups0"), comment="save tilesM"))
        module.add(SMovB32(dst=sgpr(sTmp + 6), src=sgpr("NumWorkGroups1"), comment="save tilesN"))
        module.add(SAndB32(dst=sgpr(sTmp + 1), src0=sgpr("WorkGroup0"), src1=hex(cs - 1), comment="wg_x"))
        module.add(SAndB32(dst=sgpr(sTmp + 2), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="wg_y"))
        module.add(SMovB32(dst=sgpr(sTmp + 3), src=cs, comment="nwg_x"))
        module.add(clusterComp.computeMasks(writer, kernel, sgprWgX=sTmp + 1, sgprWgY=sTmp + 2,
                                            sgprNWgX=sTmp + 3, sTmp=sTmp))
        module.add(SMovB32(dst=sgpr("NumWorkGroups0"), src=sgpr(sTmp + 5), comment="restore tilesM"))
        module.add(SMovB32(dst=sgpr("NumWorkGroups1"), src=sgpr(sTmp + 6), comment="restore tilesN"))
    return module

def chiplet_transform_chunked(writer, kernel, sgprNumXCC, sgprIndex, sgprNumWG, sgprChunkSize):
    module = Module()

    sgprTmp  = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprTmp", preventOverflow=False)
    sgprTmp2 = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprTmp2", preventOverflow=False)

    sgprLocalId = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprLocalId", preventOverflow=False)
    sgprChunkId = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprChunkId", preventOverflow=False)
    sgprPosInChunk = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprPosInChunk", preventOverflow=False)
    sgprXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_chunked_sgprXCC", preventOverflow=False)

    tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="chiplet_transform_chunked_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

    labelEnd = Label(writer.labels.getUniqueNamePrefix("ChipletTransformChunkEnd"), comment="")
    module.addComment0("Chiplet Transform Chunked")

    # Compute sgprTmp = numWG, sgprTmp2 = numXCC * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp2), src0=sgpr(sgprNumXCC), src1=sgpr(sgprChunkSize), comment="Compute total number of tiles"))
    # compute (numWG // (numXCC * chunkSize)) and localId = index // numXCC, note: sgprPosInChunk is not used
    module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprLocalId,sgprTmp], dReg=[sgprIndex,sgprNumWG], \
                                                  divReg=[sgprNumXCC,sgprTmp2], rReg=[sgprXCC, sgprPosInChunk], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
    # (numWG // (numXCC * chunkSize)) * (numXCC * chunkSize)
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprTmp), src1=sgpr(sgprTmp2), comment=""))
    # check,     if index > (num_workgroups // (num_xcds * chunk_size)) * (num_xcds * chunk_size)
    module.add(SCmpGtU32(src0=sgpr(sgprIndex), src1=sgpr(sgprTmp), comment=""))
    module.add(SCBranchSCC1(labelEnd.getLabelName()))

    # Calculate: index = chunk_idx * num_xcds * chunk_size + xcd * chunk_size + pos_in_chunk
    # chunk ID, pos_in_chunk
    module.add(scalarUInt24DivideAndRemainder(qReg=sgprChunkId, dReg=sgprLocalId, divReg=sgprChunkSize, rReg=sgprPosInChunk, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
    # xcc * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprXCC), src1=sgpr(sgprChunkSize), comment=""))
    # chunkId * numxcc * chunk_size
    module.add(SMulI32(dst=sgpr(sgprTmp2), src0=sgpr(sgprChunkId), src1=sgpr(sgprTmp2), comment=""))
    module.add(SAddU32(dst=sgpr(sgprTmp), src0=sgpr(sgprTmp), src1=sgpr(sgprPosInChunk), comment=""))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprTmp), src1=sgpr(sgprTmp2), comment=""))

    module.add(labelEnd)

    writer.sgprPool.checkIn(sgprXCC)
    writer.sgprPool.checkIn(sgprPosInChunk)
    writer.sgprPool.checkIn(sgprChunkId)
    writer.sgprPool.checkIn(sgprLocalId)
    writer.sgprPool.checkIn(sgprTmp)
    writer.sgprPool.checkIn(sgprTmp2)
    writer.vgprPool.checkIn(tmpVgpr)

    return module

# Remap 1D workgroup ID
def chiplet_transform(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN):

    numXCC = 8
    module = Module()

    sgprXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprXCC")
    sgprPOSINXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprPOSINXCC")
    sgprNumXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprNumXCC")

    sgprMinPerXCC = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprMinPerXCC")
    sgprExtraWG = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprExtraWG")
    sgprTmp = writer.sgprPool.checkOut(1, tag="chiplet_transform_sgprTmp")

    tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="chiplet_transform_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 6)

    module.add(SMovB32(dst=sgpr(sgprNumXCC), src=numXCC, comment=""))
    module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesN), comment="Compute total number of tiles"))

    # POSINXCC = Index // NumXCC
    # - ID in XCC
    # XCC = Index % NumXCC
    # - XCC ID
    #
    # MinPerXCC = TotalNumTiles // NumXCC
    # ExtraWG = TotalNumTiles % NumXCC
    module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprPOSINXCC,sgprMinPerXCC], dReg=[sgprIndex,sgprTmp], \
                                                  divReg=[sgprNumXCC,sgprNumXCC], rReg=[sgprXCC,sgprExtraWG], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"]))

    module.add(SMulI32(dst=sgpr(sgprIndex), src0=sgpr(sgprXCC), src1=sgpr(sgprMinPerXCC), comment=""))
    module.add(SCmpLtU32(sgpr(sgprXCC), sgpr(sgprExtraWG), comment=""))
    module.add(SCSelectB32(dst=sgpr(sgprTmp), src0=sgpr(sgprXCC), src1=sgpr(sgprExtraWG)))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTmp), comment=""))
    module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprPOSINXCC), comment=""))

    writer.sgprPool.checkIn(sgprXCC)
    writer.sgprPool.checkIn(sgprPOSINXCC)
    writer.sgprPool.checkIn(sgprNumXCC)
    writer.sgprPool.checkIn(sgprMinPerXCC)
    writer.sgprPool.checkIn(sgprExtraWG)
    writer.sgprPool.checkIn(sgprTmp)
    writer.vgprPool.checkIn(tmpVgpr)

    return module

###################################################################################################
###################################################################################################
# SpaceFillingCurveWalk:
# Main entry point for space-fill walk
#
# Inputs: sgprWGM, sgprIndex
# sgprWGM: Stores num tiles in M/N directions for each level.
#   Format: (msb) [GridDimN_L2, GridDimM_L2, GridDimN_L1, GridDimM_L1] (lsb)
#       GridDim{M,N}_L{1,2} - Number of tiles in the M,N dims for each level. 8bit values each.
# sgprIndex: 1D global index [0, numTotalTiles]
#
# Conventions:
#      M,Y are used to reference rows of C matrix.
#      N,X are used to reference cols of C matrix.
#
###################################################################################################
###################################################################################################
def SpaceFillingCurveWalk(writer, kernel, sgprWGM):
    module = Module("remapSpaceFillingCurveWalk")

    # Currently disable check, since we ensure correct values are passed host-side
    checkWGMForZeroes = False
    if checkWGMForZeroes:
        # if gridDim is zero in wgm, set to 1.
        ts = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_ts")
        for i in range(4):
            module.add(SAndB32(dst=sgpr(ts), src0=sgpr(sgprWGM), src1=hex(0x000000ff << (i * 8)), comment=""))
            module.add(SCmpEQU32(src0=sgpr(ts), src1=0, comment=""))
            module.add(SCSelectB32(dst=sgpr(ts), src0=hex(0x00000001 << (i * 8)), src1=sgpr(ts)))
            module.add(SOrB32(dst=sgpr(sgprWGM), src0=sgpr(sgprWGM), src1=sgpr(ts)))
        writer.sgprPool.checkIn(ts)

    # For non-streamK kernels we need to recompute the 1D global tile index
    # For StreamK we store the global tile index when its computed in tileIndexToWorkGroup(...) in StreamK.py
    sgprIndex = "WorkGroup0"
    if not isPersistent(kernel):
        sgprTmp = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTmp")
        # Recompute the 1D ID from 2D IDs
        module.add(SMulI32(dst=sgpr(sgprTmp), src0=sgpr("WorkGroup1"), src1=sgpr("NumWorkGroups0"), comment=""))
        module.add(SAddU32(dst=sgpr(sgprIndex), src0=sgpr("WorkGroup0"), src1=sgpr(sgprTmp), comment=""))
        writer.sgprPool.checkIn(sgprTmp)
    else:
        module.add(SMovB32(dst=sgpr(sgprIndex), src=sgpr("PersistentTileID"), comment=""))

    # Global number of WGs in M, N directions.
    # sgprNumTiles{M,N} may be overwritten so we store NumWorkGroups{0,1} values in them.
    sgprNumTilesM = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprNumTilesM")
    sgprNumTilesN = writer.sgprPool.checkOut(1, tag="spaceFillingCurveWalk_sgprNumTilesN")
    module.add(SMovB32(dst=sgpr(sgprNumTilesM), src=sgpr("NumWorkGroups0")))
    module.add(SMovB32(dst=sgpr(sgprNumTilesN), src=sgpr("NumWorkGroups1")))

    # Store sgprs in sgprsToStore to a single vgpr. This allows them to be
    # reused as tmps sgprs. The values are restored at the end of this subroutine (SpaceFillingCurveWalk)
    # If sgprsToStore is set to empty array, no sgprs are stored in a vgpr.
    sgprsToStore = ["NumWorkGroups0", "NumWorkGroups1", "Alpha", "Beta",\
                    "WorkGroup2", "StreamKLocalStart", "PersistentIterationEnd", \
                    "LoopCounterL", "OrigLoopCounterL", "SizesSum"]
    if len(sgprsToStore):
        vgprSgprPool = writer.vgprPool.checkOut(1, tag="SpaceFillingCurveWalk_vgprSgprPool")
    for sgprVarsId in range(len(sgprsToStore)):
        sgprVars = sgprsToStore[sgprVarsId]
        if sgprVars not in writer.sgprs:
            continue
        module.add(VWritelaneB32(dst=vgpr(vgprSgprPool), src0=sgpr(sgprVars), src1=sgprVarsId, comment="Storing %s to vgpr"%sgprVars))
        writer.addSgprVarToPool(sgprVars)

    # Apply XCC remap
    # Apply a permtutation of all sgprIndex values. This will overwrite sgprIndex.
    useXCCRemap = len(kernel["SpaceFillingAlgo"])
    if useXCCRemap:
      module.add(chiplet_transform(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN))


    # Starting (M,N) tile offset
    sgprGlobal       = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprGlobal")
    sgprGlobalY      = sgprGlobal
    sgprGlobalX      = sgprGlobal+1

    # Init X,Y tile offets to zero, these will be iteratively updated at each level to
    # point to a specific tile of C
    module.add(SMovB64(dst=sgpr(sgprGlobal,2), src=0))

    numLevels = writer.states.WGMTransformLevels
    if numLevels > 1:

    ##############################################################################################
    #
    # Partition C with MxN tiles to 4 blocks as follows
    #
    # | B0 | B3 |
    # | B1 | B2 |
    #
    #  Set M = M1 + M2, N = N1 + N2
    #
    #  B0 - Subpartition with M1xN1 tiles
    #    - The multi-level walks are applied to this block
    #
    #  Single level walks are applied to the remaining blocks, these contain the edge tiles
    #  B1 - Subpartition with M2xN1 tiles
    #  B2 - Subpartition with M2xN2 tiles
    #  B3 - Subpartition with M1xN2 tiles
    #
    #  M1 = RoundDown(GlobalGridM, GridM_L1 * GridM_L2), M1 is a multiple of GridM_L1 * GridM_L2
    #  N1 = RoundDown(GlobalGridN, GridN_L1 * GridN_L2), N1 is a multiple of GridN_L1 * GridN_L2
    #
    ##############################################################################################

        # Allocate as 64b aligned to use b64 SALUs when possible
        sgprNumTilesMN1 = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprNumTilesMN1")
        sgprNumTilesMN2 = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillingCurveWalk_sgprNumTilesMN2")
        sgprNumTilesM1 = sgprNumTilesMN1
        sgprNumTilesN1 = sgprNumTilesMN1+1
        sgprNumTilesM2 = sgprNumTilesMN2
        sgprNumTilesN2 = sgprNumTilesMN2+1

        sgprTemp = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTemp")
        sgprTemp2 = writer.sgprPool.checkOut(1, tag="SpaceFillingCurveWalk_sgprTemp2")

        tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="SpaceFillingCurveWalk_tmpVgpr")
        tmpVgprRes = ContinuousRegister(tmpVgpr, 6)
        # Fetch GridM_L1, GridM_L2 and calculate GridM_L1 * GridM_L2
        module.add(SAndB32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprWGM), src1="0x000000ff"))
        if numLevels == 3:
            module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0x00ff0000"))
            module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
            module.add(SMulI32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprTemp), src1=sgpr(sgprNumTilesM1)))
        # Fetch GridN_L1, GridN_L2 and calculate GridN_L1 * GridN_L2
        module.add(SAndB32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprWGM), src1="0x0000ff00"))
        module.add(SLShiftRightB32(dst=sgpr(sgprNumTilesN1), src=sgpr(sgprNumTilesN1), shiftHex=8, comment=""))
        if numLevels == 3:
            module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0xff000000"))
            module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=24, comment=""))
            module.add(SMulI32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprTemp), src1=sgpr(sgprNumTilesN1)))

        # Calculate M2,N2
        module.add(scalarUInt24DivideAndRemainderPair(qReg=[], dReg=[sgprNumTilesM,sgprNumTilesN], \
                                                      divReg=[sgprNumTilesM1,sgprNumTilesN1], rReg=[sgprNumTilesM2,sgprNumTilesN2], \
                                                      tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, doQuotient=False))
        writer.vgprPool.checkIn(tmpVgpr)

        labelTransformN = Label(writer.labels.getUniqueNamePrefix("TransformNLevels"), comment="")
        labelTransform1 = Label(writer.labels.getUniqueNamePrefix("Transform1Level"), comment="")
        labelTransformsEnd = Label(writer.labels.getUniqueNamePrefix("TransformsEnd"), comment="")

        # Check if sgprIndex points to a tile in Block0 (M1xN1)
        module.add(SSubU32(dst=sgpr(sgprNumTilesN1), src0=sgpr(sgprNumTilesN), src1=sgpr(sgprNumTilesN2), comment=""))
        module.add(SSubU32(dst=sgpr(sgprNumTilesM1), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesM2), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprNumTilesM1)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCBranchSCC1(labelName=labelTransformN.getLabelName(), comment=""))


        # Check if sgprIndex points to a tile in Block1 (M2xN1)
        # Global offsets start at tile (M1, 0)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesN1)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprGlobalY)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesM), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesM)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesN), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprNumTilesN)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Check if sgprIndex points to a tile in Block2 (M2xN2)
        # Global offsets start at tile (M1, N1)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM2), src1=sgpr(sgprNumTilesN2)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB64(dst=sgpr(sgprGlobalY,2), src0=sgpr(sgprNumTilesM1,2), src1=sgpr(sgprGlobalY,2)))
        module.add(SCSelectB64(dst=sgpr(sgprNumTilesM,2), src0=sgpr(sgprNumTilesM2,2), src1=sgpr(sgprNumTilesM,2)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Check if sgprIndex points to a tile in Block3 (M1xN2)
        # Global offsets start at tile (0, N1)
        module.add(SSubU32(dst=sgpr(sgprIndex), src0=sgpr(sgprIndex), src1=sgpr(sgprTemp), comment=""))
        module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprNumTilesN2)))
        module.add(SCmpLtU32(sgpr(sgprIndex), sgpr(sgprTemp), comment=""))
        module.add(SCSelectB32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprNumTilesN1), src1=sgpr(sgprGlobalX)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesM), src0=sgpr(sgprNumTilesM1), src1=sgpr(sgprNumTilesM)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesN), src0=sgpr(sgprNumTilesN2), src1=sgpr(sgprNumTilesN)))
        module.add(SCBranchSCC1(labelName=labelTransform1.getLabelName(), comment=""))

        # Start of multi-level walk code-path
        module.add(labelTransformN)
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM1, sgprNumTilesN1, sgprWGM, sgprGlobalY, sgprGlobalX, numLevels))
        module.add(SBranch(labelName=labelTransformsEnd.getLabelName()))

        # Start of single-level walk code-path, to handle edge tiles
        module.add(labelTransform1)
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, 1))

        module.add(labelTransformsEnd)

        writer.sgprPool.checkIn(sgprNumTilesMN1)
        writer.sgprPool.checkIn(sgprNumTilesMN2)
        writer.sgprPool.checkIn(sgprTemp)
        writer.sgprPool.checkIn(sgprTemp2)

    else:
        module.add(TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, 1))

    writer.sgprPool.checkIn(sgprGlobal)
    writer.sgprPool.checkIn(sgprNumTilesM)
    writer.sgprPool.checkIn(sgprNumTilesN)

    # Restore sgprs listed in sgprsToStore to their original sgprs
    for sgprVarsId in range(len(sgprsToStore)):
        sgprVars = sgprsToStore[sgprVarsId]
        if sgprVars not in writer.sgprs:
            continue
        module.add(VReadlaneB32(dst=sgpr(sgprVars), src0=vgpr(vgprSgprPool), src1=sgprVarsId, comment="Restoring %s to sgpr"%sgprVars))
        writer.removeSgprVarFromPool(sgprVars)

    if len(sgprsToStore):
        module.add(SNop(waitState=1, comment=""))
        writer.vgprPool.checkIn(vgprSgprPool)

    return module

###################################################################################################
# TransformNLevels:
# Main driver of nested orderings, only supports 1,2,3 Levels. This applies ordering to a subpartition
# of C matrix
#
# Inputs:
#   - sgprIndex: 1D tile index for subpartition ranges [0, numTilesM * numTilesN - 1]
#   - sgprNumTiles{M,N}: Number of C-matrix tiles in subpartition in {M,N} dim
#   - sgprWGM: Stores num tiles in M/N directions for each level.
#      Format: (msb) [GridDimN_L2, GridDimM_L2, GridDimN_L1, GridDimM_L1] (lsb)
#   - sgprGlobal{Y,X}: Stores global tile offset. Initial offsets are set to upper left corner of
#        the subpartition. This will be updated with local index computations in this subroutine
#
# Level-1
#   - First level has local grid size of (GridDimM_L1 x GridDimN_L1)
# Level-2
#   - Second level has local grid size of (GridDimM_L2 x GridDimN_L2)
# Level-3
#   - Third level has local grid size of GM x GN where
#      G{M,N} = floor(NumTiles{M,N} // (GridDim{M,N}_L1 * GridDim{M,N}_L2)) * (GridDim{M,N}_L1 * GridDim{M,N}_L2)
#      The grid sizes at this level is not explicitly specified, it is computed using grid sizes from previous
#      levels and the global number of M/N tiles in the subpartition
###################################################################################################
def TransformNLevels(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprWGM, sgprGlobalY, sgprGlobalX, numLevels):

    module = Module()
    numLevels = min(numLevels, writer.states.WGMTransformLevels)

    sgprCumulativeDenominator = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeDenominator")

    if numLevels > 1:
        sgprCumulativeX = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeX")
        sgprCumulativeY = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprCumulativeY")
        sgprBlockM       = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprBlockM")
        sgprBlockN       = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprBlockN")

    sgprLocalXY      = writer.sgprPool.checkOutAligned(2,2, tag="TransformNLevels_sgprLocalXY")
    sgprLocalY       = sgprLocalXY
    sgprLocalX       = sgprLocalXY + 1
    sgprTemp         = writer.sgprPool.checkOut(1, tag="TransformNLevels_sgprTemp")

    SFCO = kernel["SpaceFillingAlgo"]

    # Default cumulative values
    module.add(SMovB32(dst=sgpr(sgprCumulativeDenominator), src=1))
    if numLevels > 1:
        module.add(SMovB32(dst=sgpr(sgprCumulativeX), src=1))
        module.add(SMovB32(dst=sgpr(sgprCumulativeY), src=1))
        module.add(SMovB32(dst=sgpr(sgprTemp), src=sgpr(sgprWGM)))

    if numLevels > 1:
        # Multi-level code-path
        for lvl in range(numLevels):
            module.addComment0("Transform Level-%u"%lvl)

            if lvl != numLevels - 1:
                # Read grid dims for WGM if not last level
                module.add(SAndB32(dst=sgpr(sgprBlockM), src0=sgpr(sgprTemp), src1="0x000000ff"))
                module.add(SAndB32(dst=sgpr(sgprBlockN), src0=sgpr(sgprTemp), src1="0x0000ff00"))
                module.add(SLShiftRightB32(dst=sgpr(sgprBlockN), src=sgpr(sgprBlockN), shiftHex=8, comment=""))
            else:
                # Compute grid dims from current level using dims from previous levels
                tmpVgpr = writer.vgprPool.checkOutAligned(6,2, tag="TransformNLevels_tmpVgpr")
                tmpVgprRes = ContinuousRegister(tmpVgpr, 6)
                # Fetch numTilesM for the particular level
                module.add(SAndB32(dst=sgpr(sgprBlockM), src0=sgpr(sgprWGM), src1="0x000000ff"))
                if numLevels == 3:
                    module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0x00ff0000"))
                    module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
                    module.add(SMulI32(dst=sgpr(sgprBlockM), src0=sgpr(sgprTemp), src1=sgpr(sgprBlockM)))
                # Fetch numTilesN for the particular level
                module.add(SAndB32(dst=sgpr(sgprBlockN), src0=sgpr(sgprWGM), src1="0x0000ff00"))
                module.add(SLShiftRightB32(dst=sgpr(sgprBlockN), src=sgpr(sgprBlockN), shiftHex=8, comment=""))
                if numLevels == 3:
                    module.add(SAndB32(dst=sgpr(sgprTemp), src0=sgpr(sgprWGM), src1="0xff000000"))
                    module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=24, comment=""))
                    module.add(SMulI32(dst=sgpr(sgprBlockN), src0=sgpr(sgprTemp), src1=sgpr(sgprBlockN)))

                module.add(scalarUInt24DivideAndRemainderPair(qReg=[sgprBlockM,sgprBlockN], dReg=[sgprNumTilesM,sgprNumTilesN], \
                                                              divReg=[sgprBlockM,sgprBlockN], rReg=[-1,-1], tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))
                writer.vgprPool.checkIn(tmpVgpr)

            ##############################################
            # Generate ordering requested. This is build-time generated. No runtime dispatch
            if SFCO[lvl] == 0: # ColMajorOrder
                module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, True))
            elif SFCO[lvl] == 1: # RowMajorOrder
                module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, False))
            elif SFCO[lvl] in range(2,6): # HilbertOrderSimple
                orderID = SFCO[lvl]
                module.add(SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID))

            # Update global indices with contributions from local indices
            module.add(SMulI32(dst=sgpr(sgprLocalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprCumulativeX)))
            module.add(SMulI32(dst=sgpr(sgprLocalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprCumulativeY)))
            module.addComment0("Updating global offsets with local offsets")
            module.add(SAddU32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprGlobalX)))
            module.add(SAddU32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprGlobalY)))

            if lvl != numLevels - 1:
                module.add(SMulI32(dst=sgpr(sgprCumulativeX), src0=sgpr(sgprBlockN), src1=sgpr(sgprCumulativeX)))
                module.add(SMulI32(dst=sgpr(sgprCumulativeY), src0=sgpr(sgprBlockM), src1=sgpr(sgprCumulativeY)))
                module.add(SLShiftRightB32(dst=sgpr(sgprTemp), src=sgpr(sgprTemp), shiftHex=16, comment=""))
    else:
        # Single-level code-path
        lvl = 0
        sgprBlockM = sgprNumTilesM
        sgprBlockN = sgprNumTilesN
        if SFCO[lvl] == 0: # ColMajorOrder
            module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, True))
        elif SFCO[lvl] == 1: # RowMajorOrder
            module.add(ColRowMajor(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, False))
        elif SFCO[lvl] in range(2,6): # HilbertOrderSimple
            orderID = SFCO[0]
            module.add(SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprBlockM, sgprBlockN, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID))
        module.addComment0("Updating global offsets with local offsets")
        module.add(SAddU32(dst=sgpr(sgprGlobalX), src0=sgpr(sgprLocalX), src1=sgpr(sgprGlobalX)))
        module.add(SAddU32(dst=sgpr(sgprGlobalY), src0=sgpr(sgprLocalY), src1=sgpr(sgprGlobalY)))

    # Global offset computation done. Store values
    module.addComment0("Done with tile transforms. Storing globalY/X offsets to WG Ids")
    module.add(SMovB32(dst=sgpr("WorkGroup0"), src=sgpr(sgprGlobalY), comment="Store globalOffsetY"))
    module.add(SMovB32(dst=sgpr("WorkGroup1"), src=sgpr(sgprGlobalX), comment="Store globalOffsetX"))

    writer.sgprPool.checkIn(sgprCumulativeDenominator)
    if numLevels > 1:
        writer.sgprPool.checkIn(sgprCumulativeX)
        writer.sgprPool.checkIn(sgprCumulativeY)
        writer.sgprPool.checkIn(sgprBlockM)
        writer.sgprPool.checkIn(sgprBlockN)
    writer.sgprPool.checkIn(sgprLocalXY)
    writer.sgprPool.checkIn(sgprTemp)

    return module

###############################################################################
###############################################################################
#
# Implementations of various orderings
#
###############################################################################
###############################################################################


###################################################################################################
# OrderingPreamble:
# Shared logic common across all ordering impls which computes local indices and tile offsets
# given grid sizes and cumulative denominator and current level
#
###################################################################################################
def OrderingPreamble(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprCumulativeDenominator, sgprLocalIndex, lvl):
    module = Module()

    sgprTemp = writer.sgprPool.checkOut(1, tag="OrderingPreamble_sgprTemp")
    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="OrderingPreamble_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 4)
    module.addComment0("Computing local indices for level-%u"%lvl)
    # index // cumulativeDenom
    if lvl == 0:
        # For lowest level, cumulativeDenom will always be 1, so skip the division
        module.add(SMovB32(dst=sgpr(sgprLocalIndex), src=sgpr(sgprIndex)))
    else:
        # For higher levels, we compute "global index" for this level. sgprIndex = sgprIndex // sgprCumulativeDenominator
        module.add(scalarUInt24DivideAndRemainder(qReg=sgprLocalIndex, dReg=sgprIndex, divReg=sgprCumulativeDenominator, rReg=-1, \
                                                  tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False))

    module.add(SMulI32(dst=sgpr(sgprTemp), src0=sgpr(sgprGridX), src1=sgpr(sgprGridY)))
    # Computes final local index from "global index" of this level,
    # sgprLocalIndex = (sgprIndex // sgprCumulativeDenominator) % (gridX * gridY), qReg not used
    module.add(scalarUInt24DivideAndRemainder(qReg=-1, dReg=sgprLocalIndex, divReg=sgprTemp, rReg=sgprLocalIndex, \
                                              tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, doQuotient=False))

    module.add(SMulI32(dst=sgpr(sgprCumulativeDenominator), src0=sgpr(sgprCumulativeDenominator), src1=sgpr(sgprTemp)))
    module.addComment0("Done computing local indices for level-%u. Index store in s%u"%(lvl, sgprLocalIndex))

    writer.sgprPool.checkIn(sgprTemp)
    writer.vgprPool.checkIn(tmpVgpr)

    return module


###################################################################################################
# ColRowMajor:
# Computes column or row major ordering for a subparition of C
#
###################################################################################################
def ColRowMajor(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, isCol):
    module = Module("RowMajor")

    sgprLocalIndex   = writer.sgprPool.checkOut(1, tag="ColRowMajor_sgprLocalIndex")

    module.addComment0("Start of Col/Row Major ordering transform")
    # Calculate local index for this order, and update cumulativedenom
    module.add(OrderingPreamble(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprCumulativeDenominator, sgprLocalIndex, lvl))

    # Temp vpgr for div, rem calcs
    tmpVgpr = writer.vgprPool.checkOutAligned(4,2, tag="ColRowMajor_tmpVgpr")
    tmpVgprRes = ContinuousRegister(tmpVgpr, 4)

    qReg   = sgprLocalX if isCol else sgprLocalY
    divReg = sgprGridY  if isCol else sgprGridX
    rReg   = sgprLocalY if isCol else sgprLocalX

    module.add(scalarUInt24DivideAndRemainder(qReg=sgprLocalX, dReg=sgprLocalIndex, divReg=sgprGridY, rReg=sgprLocalY, \
                                              tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))

    module.addComment0("End of Col/Row Major ordering transform")

    writer.vgprPool.checkIn(tmpVgpr)
    writer.sgprPool.checkIn(sgprLocalIndex)

    return module

###################################################################################################
# SpaceFillCurvesSimpleImpl:
# Computes Hilbert/Morton ordering for a sub partition of C
#
###################################################################################################
def SpaceFillCurveSimpleImpl(writer, kernel, sgprIndex, sgprGridY, sgprGridX, sgprLocalY, sgprLocalX, sgprCumulativeDenominator, lvl, orderID):

    module = Module()

    sgprLocalIndex   = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprLocalIndex")

    # Stores GridY/GridX values, since tmp vgprs, since these will need to be updated.
    sgprNumTilesMN    = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillCurveSimpleImpl_sgprNumTilesMN")
    sgprNumTilesM     = sgprNumTilesMN
    sgprNumTilesN     = sgprNumTilesMN + 1
    module.add(SMovB64(dst=sgpr(sgprNumTilesM,2), src=sgpr(sgprGridY,2)))

    # Calculate local index for this order, and update cumulativedenom
    module.add(OrderingPreamble(writer, kernel, sgprIndex, sgprNumTilesM, sgprNumTilesN, sgprCumulativeDenominator, sgprLocalIndex, lvl))
    # Init local XY offsets to 0
    module.add(SMovB64(dst=sgpr(sgprLocalY,2), src=0))

    tmpSgprCurDir        = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_tmpSgprCurDir")
    sgprNumTilesMN1      = writer.sgprPool.checkOutAligned(2,2, tag="SpaceFillCurveSimpleImpl_sgprNumTilesMN1")
    sgprNumTilesM1      = sgprNumTilesMN1
    sgprNumTilesN1      = sgprNumTilesMN1 + 1
    sgprNumTilesM2       = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprNumTilesM2")
    sgprNumTilesN2       = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_sgprNumTilesN2")

    tmpSgpr = writer.sgprPool.checkOut(1, tag="SpaceFillCurveSimpleImpl_tmpSgpr")

    block0 = [sgprNumTilesM1, sgprNumTilesN1]
    block1 = [sgprNumTilesM2, sgprNumTilesN1]
    block2 = [sgprNumTilesM1, sgprNumTilesN2]
    block3 = [sgprNumTilesM2, sgprNumTilesN2]

    def blockXYOffset(block):
      if block == block0:
        return [0,0]
      elif block == block1:
        return [sgprNumTilesM1, 0]
      elif block == block2:
        return [0, sgprNumTilesN1]
      elif block == block3:
        return [sgprNumTilesM1, sgprNumTilesN1]

    directions = []
    directionBlocks = []
    directionNewDir = []
    directionLabels = []

    if orderID == 2:
      directions = [
        "HilbertWalkNCC",
        "HilbertWalkN",
        "HilbertWalkSCC",
        "HilbertWalkS",
        "HilbertWalkECC",
        "HilbertWalkE",
        "HilbertWalkWCC",
        "HilbertWalkW",
      ]
      directionBlocks = [
        [block0, block1, block3, block2], # NCC
        [block2, block3, block1, block0], # N
        [block3, block2, block0, block1], # SCC
        [block1, block0, block2, block3], # S
        [block2, block0, block1, block3], # ECC
        [block3, block1, block0, block2], # E
        [block0, block1, block3, block2], # WCC
        [block1, block3, block2, block0], # W
      ]
      directionNewDir = [
        [directions[7], directions[0], directions[0], directions[5]], #NCC
        [directions[4], directions[1], directions[1], directions[6]], #N
        [directions[6], directions[2], directions[2], directions[4]], #SCC
        [directions[5], directions[3], directions[3], directions[7]], #S
        [directions[1], directions[4], directions[4], directions[3]], #ECC
        [directions[2], directions[5], directions[5], directions[0]], #E
        [directions[3], directions[6], directions[6], directions[1]], #WCC
        [directions[0], directions[7], directions[7], directions[2]], #W
      ]
    elif orderID == 3:
      # Z-Walk
      directions = ["MortonZ"]
      directionBlocks = [
        [block0, block2, block1, block3],
      ]
    elif orderID == 4:
      # ReverseN-Walk
      directions = ["MortonRN"]
      directionBlocks = [
        [block0, block1, block2, block3],
      ]
    elif orderID == 5:
      # U-Walk
      directions = ["MortonU"]
      directionBlocks = [
        [block0, block1, block3, block2],
      ]

    # Generate labels for each direction
    for i in range(0, len(directions)):
      directionLabels.append(Label((writer.labels.getUniqueNamePrefix(directions[i])), comment=""))

    # assign numeric values for each directions
    for i in range(0, len(directions)):
      module.add(ValueSet(directions[i], i, format=1))

    if len(directions) > 1:
      module.add(SMovB32(dst=sgpr(tmpSgprCurDir), src=directions[0]))

    # Begin SFC

    labelStartWhile = Label(writer.labels.getUniqueNamePrefix("SpaceFillingCurveWalkStartWhile"), comment="")
    labelEndWhile = Label(writer.labels.getUniqueNamePrefix("SpaceFillingCurveWalkEndWhile"), comment="")

    module.add(labelStartWhile)
    module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(sgprNumTilesM), src1=sgpr(sgprNumTilesN)))
    module.add(SCmpGtU32(src0=sgpr(tmpSgpr), src1=1, comment="M * N > bkM * bkN"))
    module.add(SCBranchSCC0(labelName=labelEndWhile.getLabelName(), comment=""))

    ###########################################
    # Body of loop
    ###########################################

    # Compute M = M1 + M2, N = N1 + N2, the dims of the four subparitions
    sgprNumTilesL  = [sgprNumTilesM, sgprNumTilesN]
    sgprNumTilesL1 = [sgprNumTilesM1, sgprNumTilesN1]
    sgprNumTilesL2 = [sgprNumTilesM2, sgprNumTilesN2]
    for i in range(2):
        # For each dim compute:
        #   L1 = L == bit_floor(L) ? L / 2 : bit_floor(L)
        #   L2 = L - L1
        dc = 'M' if i == 0 else 'N'
        module.addComment0("Computing %s1, %s2: %s1 + %s2 = %s"%(dc,dc,dc,dc,dc))
        module.add(SFlbitI32B32(dst=sgpr(tmpSgpr), src=sgpr(sgprNumTilesL[i]), comment="bit_floor(%s)"%dc))
        module.add(SSubU32(dst=sgpr(tmpSgpr), src0=31, src1=sgpr(tmpSgpr), comment="bit_floor(%s)"%dc))
        module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=1, shiftHex=sgpr(tmpSgpr), comment="bit_floor(%s)"%dc))

        module.add(SLShiftRightB32(dst=sgpr(sgprNumTilesL1[i]), src=sgpr(sgprNumTilesL[i]), shiftHex=1, comment="%s1 = %s / 2"%(dc,dc)))

        module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=sgpr(sgprNumTilesL[i]), comment="%s == bit_floor(%s) ?"%(dc, dc)))
        module.add(SCSelectB32(dst=sgpr(sgprNumTilesL1[i]), src0=sgpr(sgprNumTilesL1[i]), src1=sgpr(tmpSgpr), comment="%s == bit_floor(%s) ? %s / 2 : bit_floor(%s)"%(dc,dc,dc,dc)))
        module.add(SSubU32(dst=sgpr(sgprNumTilesL2[i]), src0=sgpr(sgprNumTilesL[i]), src1=sgpr(sgprNumTilesL1[i]), comment="%s2 = %s - %s1"%(dc,dc,dc)))

    if len(directions) > 1:
        for i in range(0, len(directions)):
            module.add(SCmpEQU32(src0=sgpr(tmpSgprCurDir), src1=directions[i], comment=""))
            module.add(SCBranchSCC1(labelName=directionLabels[i].getLabelName()))

    for i in range(0, len(directions)):
        if len(directions) > 1:
            module.addComment0("Code-branch for %s"%directions[i])
            module.add(directionLabels[i])
        block = directionBlocks[i]
        # check which subpartition sgprLocalIndex belongs to and dispatch to that block.
        for j in range(0, 4):
            # Label to next block partition
            label = Label((writer.labels.getUniqueNamePrefix(directions[i]+"_block%u"%(j+1))), comment="")
            # Update sgprLocalIndex, by subtracting tile partition sizes
            if j > 0:
                module.add(SSubU32(dst=sgpr(sgprLocalIndex), src0=sgpr(sgprLocalIndex), src1=sgpr(tmpSgpr), comment="Update serial idx: subtract block-%u"%j))
            module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(block[j][0]), src1=sgpr(block[j][1])))
            if j < 3:
                module.add(SCmpGeU32(sgpr(sgprLocalIndex), sgpr(tmpSgpr), comment=""))
                module.add(SCBranchSCC1(labelName=label.getLabelName(), comment=""))
            if block[j][1] == block[j][0] + 1 and block[j][0] % 2 == 0:
                module.add(SMovB64(dst=sgpr(sgprNumTilesM,2), src=sgpr(block[j][0],2), comment="Update M/N"))
            else:
                module.add(SMovB32(dst=sgpr(sgprNumTilesM), src=sgpr(block[j][0]), comment="Update M"))
                module.add(SMovB32(dst=sgpr(sgprNumTilesN), src=sgpr(block[j][1]), comment="Update N"))
            curBlockOffset = blockXYOffset(directionBlocks[i][j])
            if curBlockOffset[0] != 0:
                module.add(SAddU32(dst=sgpr(sgprLocalY), src0=sgpr(sgprLocalY), src1=sgpr(curBlockOffset[0]), comment="Update idX"))
            if curBlockOffset[1] != 0:
                module.add(SAddU32(dst=sgpr(sgprLocalX), src0=sgpr(sgprLocalX), src1=sgpr(curBlockOffset[1]), comment="Update idY"))
            if len(directions) > 1:
                module.add(SMovB32(dst=sgpr(tmpSgprCurDir), src=directionNewDir[i][j], comment="Update direction"))
            module.add(SBranch(labelName=labelStartWhile.getLabelName()))
            if j < 3:
                module.add(label)

    module.add(labelEndWhile)


    writer.sgprPool.checkIn(tmpSgpr)
    writer.sgprPool.checkIn(tmpSgprCurDir)
    writer.sgprPool.checkIn(sgprNumTilesMN)
    writer.sgprPool.checkIn(sgprNumTilesMN1)
    writer.sgprPool.checkIn(sgprNumTilesM2)
    writer.sgprPool.checkIn(sgprNumTilesN2)
    writer.sgprPool.checkIn(sgprLocalIndex)

    return module

def FusedA2AWgRemap(writer, kernel):
    """Emit the segment-first workgroup remap: (wg0, wg1) -> (m, j).

        A = AM_tiles,  t = wg0 + wg1*N0,  S = A*N1,  u = t-S,  L = N0-A
        t <  S:  m, j = t % A,      t // A          (PUSH segment)
        t >= S:  m, j = A + u % L,  u // L          (local segment)

    Lifts the PUSH segment (M-tiles [0, A)) out of its per-token-tile bands into
    one run at the front of the dispatch order.  Within each segment m stays the
    fast axis, which preserves the band-internal locality the identity mapping
    had and keeps the in-flight work-groups spread across all dst_ranks, so every
    SDMA queue stays busy.

    Bijective on [0,N0) x [0,N1), which is what leaves the counter grain and
    FusedTotalWGs untouched.  Correctness therefore does not depend on the
    hardware dispatching in t order -- only the benefit does.

    Precondition: A <= N0, enforced by the AM <= M check in the GemmA2AShape
    predicate (with AM % MT0 == 0 and M % MT0 == 0 making
    both quotients exact).

    Placed in graWorkGroup after DefaultWGM, ahead of every consumer of
    WorkGroup0/1.  The three s_cselect_b32 must stay glued to the compare: a
    stray SCC write in between selects from a dead condition, which is still a
    bijection, so the numerics stay correct and only the dispatch order -- the
    entire point -- is wrong.
    """
    module = Module("FusedA2AWgRemap")

    from .Signature import fusedA2AKernArgLayout
    layout = fusedA2AKernArgLayout()
    fusedBase = writer.states.fusedA2AKernArgBase
    log2mt0 = int(log2(kernel["MacroTile0"]))

    module.addComment1("fused-A2A: lift the PUSH segment to the front of the dispatch order")

    sA = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_A", preventOverflow=False)
    sT = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_t", preventOverflow=False)
    sS = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_S", preventOverflow=False)
    sL = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_L", preventOverflow=False)
    sU = writer.sgprPool.checkOut(1, tag="fusedA2AWgRemap_u", preventOverflow=False)

    # A = FusedAM >> log2(MT0) -- the same expression as the epilogue's PUSH gate
    # (emitFusedA2AGate). Deriving it differently would split the grid at one
    # boundary and classify PUSH/local at another.
    module.add(writer.argLoader.loadKernArg(sA, "KernArgAddress",
        sgprOffset=hex(fusedBase + layout["FusedAM"]), dword=1))
    module.add(SMulI32(dst=sgpr(sT), src0=sgpr("NumWorkGroups0"), src1=sgpr("WorkGroup1"),
                       comment="t = wg1*N0 ..."))
    module.add(SAddU32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr("WorkGroup0"),
                       comment="... + wg0 (linear dispatch index)"))
    module.add(SWaitCnt(kmcnt=0, comment="wait FusedAM for the WG remap"))
    module.add(SLShiftRightB32(dst=sgpr(sA), shiftHex=log2mt0, src=sgpr(sA),
                               comment="A = AM_tiles = FusedAM >> log2(MT0=%u)" % kernel["MacroTile0"]))
    module.add(SMulI32(dst=sgpr(sS), src0=sgpr(sA), src1=sgpr("NumWorkGroups1"),
                       comment="S = A*N1 (size of the PUSH segment)"))
    module.add(SSubU32(dst=sgpr(sL), src0=sgpr("NumWorkGroups0"), src1=sgpr(sA),
                       comment="L = N0-A (M-tiles in the local segment)"))
    module.add(SSubU32(dst=sgpr(sU), src0=sgpr(sT), src1=sgpr(sS),
                       comment="u = t-S (wraps when t<S; that value is discarded)"))

    # The one SCC write the selects consume. Nothing may come between.
    module.add(SCmpLtU32(src0=sgpr(sT), src1=sgpr(sS), comment="t < S? (PUSH segment)"))
    module.add(SCSelectB32(dst=sgpr(sT), src0=sgpr(sT), src1=sgpr(sU),
                           comment="dividend = t if PUSH else u"))
    module.add(SCSelectB32(dst=sgpr(sL), src0=sgpr(sA), src1=sgpr(sL),
                           comment="divisor = A if PUSH else L"))
    module.add(SCSelectB32(dst=sgpr(sS), src0=0, src1=sgpr(sA),
                           comment="base = 0 if PUSH else A"))

    # j = dividend / divisor, m = dividend % divisor. One instance, shared.
    tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, "fusedA2AWgRemap_div")
    module.add(scalarUInt24DivideAndRemainder(
        qReg="WorkGroup1", dReg=sT, divReg=sL, rReg="WorkGroup0",
        tmpVgprRes=ContinuousRegister(idx=tmpVgpr, size=4),
        wavewidth=kernel["WavefrontSize"], doRemainder=True))
    writer.vgprPool.checkIn(tmpVgpr)

    module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sS),
                       comment="m += base (local segment starts at A)"))

    writer.sgprPool.checkIn(sU)
    writer.sgprPool.checkIn(sL)
    writer.sgprPool.checkIn(sS)
    writer.sgprPool.checkIn(sT)
    writer.sgprPool.checkIn(sA)
    return module
