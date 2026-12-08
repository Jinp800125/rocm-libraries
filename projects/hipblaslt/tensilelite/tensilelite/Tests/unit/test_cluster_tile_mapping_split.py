# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Execute the emitted StreamK cluster block -> tile mapping on the CPU.

With ClusterAIDMapping -2 each AID owns a contiguous half of the block range, so the block order
picks the split dim; it must duplicate the smaller operand, as ClusterAIDRemap does for DP."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import tensilelite.Components.ClusterTileMapping as ctm
from rocisa.code import Module, TextBlock
from rocisa.container import sgpr
from rocisa.instruction import (
    SAddU32, SAndB32, SCMovB32, SCSelectB32, SCmpEQU32, SCmpGeU32, SCmpGtU32, SLShiftLeftB32,
    SLShiftRightB32, SMinU32, SMovB32, SMulI32, SSubU32,
)

pytestmark = pytest.mark.unit
_MASK32 = (1 << 32) - 1
_IDX, _TMP = 90, 100


class _Writer:
    vgprPool = SimpleNamespace(checkOut=lambda *a, **k: 0, checkIn=lambda *a, **k: None)

    @contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=None):
        yield SimpleNamespace(idx=_TMP)


def _kernel(aid=-2, strategy="StreamK", cluster=(2, 2), mt=(256, 256)):
    return {"TileProcessingStrategy": strategy, "WorkAssignment": "StaticGrid",
            "ClusterDim": list(cluster), "ClusterAIDMapping": aid,
            "MacroTile0": mt[0], "MacroTile1": mt[1], "WavefrontSize": 32}


@pytest.fixture
def emit(monkeypatch):
    """materialize() with each scalar division replaced by a DIV marker the CPU model executes."""
    def build(kernel):
        divs = []

        def div(qReg, dReg, divReg, rReg, **_):
            divs.append(tuple(str(sgpr(r)) for r in (qReg, dReg, divReg, rReg)))
            m = Module("div")
            m.add(TextBlock("DIV%u\n" % (len(divs) - 1)))
            return m

        monkeypatch.setattr(ctm, "scalarUInt32DivideAndRemainder", div)
        module = ctm.ClusterTileMapping.materialize(_Writer(), kernel, _IDX, peer="StreamKClusterPeer")
        return module, divs
    return build


def _run(module, divs, block, peer, tilesM, tilesN):
    regs = {str(sgpr(_IDX)): block, str(sgpr("StreamKClusterPeer")): peer,
            str(sgpr("NumWorkGroups0")): tilesM, str(sgpr("NumWorkGroups1")): tilesN}
    value = lambda op: regs[str(op)] if str(op) in regs else int(str(op), 0)
    scc = 0
    for inst in module.flatitems():
        if isinstance(inst, TextBlock):
            text = str(inst).strip()
            if text.startswith("DIV"):
                q, d, dv, r = divs[int(text[3:])]
                regs[q], regs[r] = divmod(regs[d], regs[dv])
            continue
        if not hasattr(inst, "getParams"):
            continue
        p = inst.getParams()
        dst = str(p[0])
        if isinstance(inst, (SCmpEQU32, SCmpGeU32, SCmpGtU32)):
            a, b = value(p[0]), value(p[1])
            scc = int({SCmpEQU32: a == b, SCmpGeU32: a >= b, SCmpGtU32: a > b}[type(inst)])
        elif isinstance(inst, SCSelectB32):
            regs[dst] = value(p[1]) if scc else value(p[2])
        elif isinstance(inst, SCMovB32):
            regs[dst] = value(p[1]) if scc else regs.get(dst, 0)
        elif isinstance(inst, SMovB32):
            regs[dst] = value(p[1])
        elif isinstance(inst, SAndB32):
            regs[dst] = value(p[1]) & value(p[2])
        elif isinstance(inst, SLShiftRightB32):
            regs[dst] = value(p[1]) >> value(p[2])
        elif isinstance(inst, SLShiftLeftB32):
            regs[dst] = (value(p[1]) << value(p[2])) & _MASK32
        elif isinstance(inst, SMulI32):
            regs[dst] = (value(p[1]) * value(p[2])) & _MASK32
        elif isinstance(inst, SAddU32):
            regs[dst] = (value(p[1]) + value(p[2])) & _MASK32
        elif isinstance(inst, SSubU32):
            regs[dst] = (value(p[1]) - value(p[2])) & _MASK32
        elif isinstance(inst, SMinU32):
            regs[dst] = min(value(p[1]), value(p[2]))
        else:
            pytest.fail(f"Unsupported instruction in mapping test: {inst}")
    return tuple(regs[str(sgpr(r))] for r in ("WorkGroup0", "WorkGroup1", "WorkGroup2"))


def _blocks(emit, kernel, tilesM, tilesN, batch=1):
    """(blockM, blockN, batch) of every block index, from the peer-0 tile coordinates."""
    module, divs = emit(kernel)
    cs, ck = kernel["ClusterDim"]
    bm, bn = -(-tilesM // cs), -(-tilesN // ck)
    out = []
    for block in range(bm * bn * batch):
        wg0, wg1, wg2 = _run(module, divs, block, 0, tilesM, tilesN)
        out.append((wg0 // cs, wg1 // ck, wg2))
    return out, bm, bn


@pytest.mark.parametrize("tilesM,tilesN,mt", [
    (4, 16, (256, 256)), (16, 4, (256, 256)), (7, 13, (256, 256)), (13, 7, (256, 256)),
    (8, 8, (256, 256)), (8, 4, (128, 256)), (5, 9, (256, 128)),
])
@pytest.mark.parametrize("batch", [1, 3])
def test_order_is_a_bijection_that_splits_the_larger_dim(emit, tilesM, tilesN, mt, batch):
    kernel = _kernel(mt=mt)
    blocks, bm, bn = _blocks(emit, kernel, tilesM, tilesN, batch)
    assert sorted(blocks) == sorted((m, n, b) for b in range(batch) for m in range(bm) for n in range(bn))
    splitM = tilesM * mt[0] > tilesN * mt[1]
    perBatch = bm * bn
    for i, (m, n, b) in enumerate(blocks):
        assert b == i // perBatch, "batch stays the slowest dim"
        j = i % perBatch
        # The fastest dim is the one that is not split: one AID's contiguous half then spans it.
        assert (n, m) == ((j % bn, j // bn) if splitM else (j // bm, j % bm))


def test_peer_offsets_and_edge_clamp_survive_the_swap(emit):
    kernel = _kernel(cluster=(2, 4))
    module, divs = emit(kernel)
    tilesM, tilesN = 9, 3  # M > N: blockN fastest; boundary blocks along both dims
    for block in range(5):
        for peer in range(8):
            wg0, wg1, _ = _run(module, divs, block, peer, tilesM, tilesN)
            bm, bn = block // 1, block % 1
            assert wg0 == min(bm * 2 + peer % 2, tilesM - 1)
            assert wg1 == min(bn * 4 + peer // 2, tilesN - 1)


@pytest.mark.parametrize("kernel,peer,swaps", [
    (_kernel(), "StreamKClusterPeer", True),
    (_kernel(aid=-1), "StreamKClusterPeer", False),
    (_kernel(strategy="DataParallel"), None, False),
])
def test_split_choice_only_for_streamk_hardware_aid(kernel, peer, swaps):
    module = ctm.ClusterTileMapping.materialize(_Writer(), kernel, _IDX, peer=peer)
    assert any(isinstance(i, SCmpGtU32) for i in module.flatitems()) is swaps
