# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Execute the emitted persistent cluster AID worker remap on the CPU."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tensilelite.Components.WorkGroupMappingAlgos import PersistentClusterAIDRemap, persistentClusterAIDRemapEnabled
from rocisa.code import Label
from rocisa.container import sgpr
from rocisa.instruction import (
    SAddU32, SAndB32, SCBranchSCC1, SCmpGeU32, SLShiftLeftB32, SLShiftRightB32, SMulI32,
    SSendMsgRtnB32, SWaitCnt,
)

pytestmark = pytest.mark.unit
_MASK32 = (1 << 32) - 1
_NUM_XCC = 8


class _Writer:
    def __init__(self):
        self.labels = SimpleNamespace(getNameInc=lambda name: name)

    @contextmanager
    def allocTmpSgpr(self, num, alignment=None, tag=None):
        yield SimpleNamespace(idx=100)


def _kernel(aid=-2, strategy="StreamK", assignment="StaticGrid", cluster=(4, 4)):
    return {"TileProcessingStrategy": strategy, "WorkAssignment": assignment,
            "ClusterDim": list(cluster), "ClusterAIDMapping": aid}


def _run(module, worker, grid, xcc):
    """Return the remapped WorkGroup0 of one worker that runs on `xcc`."""
    items = [i for i in module.flatitems() if isinstance(i, Label) or hasattr(i, "getParams")]
    labels = {item.getLabelName(): n for n, item in enumerate(items) if isinstance(item, Label)}
    regs = {str(sgpr("WorkGroup0")): worker, str(sgpr("skGrid")): grid}
    value = lambda op: regs[str(op)] if str(op) in regs else int(str(op), 0)
    scc, pc = 0, 0
    while pc < len(items):
        inst = items[pc]
        pc += 1
        if isinstance(inst, (Label, SWaitCnt)):
            continue
        p = inst.getParams()
        if isinstance(inst, SCBranchSCC1):
            pc = labels[inst.labelName] if scc else pc
        elif isinstance(inst, SCmpGeU32):
            scc = int(value(p[0]) >= value(p[1]))
        elif isinstance(inst, SSendMsgRtnB32):
            regs[str(p[0])] = (xcc << 16) | 0x1234
        elif isinstance(inst, SAndB32):
            regs[str(p[0])] = value(p[1]) & value(p[2])
        elif isinstance(inst, SLShiftRightB32):
            regs[str(p[0])] = value(p[1]) >> value(p[2])
        elif isinstance(inst, SLShiftLeftB32):
            regs[str(p[0])] = (value(p[1]) << value(p[2])) & _MASK32
        elif isinstance(inst, SMulI32):
            regs[str(p[0])] = (value(p[1]) * value(p[2])) & _MASK32
        elif isinstance(inst, SAddU32):
            regs[str(p[0])] = (value(p[1]) + value(p[2])) & _MASK32
        else:
            pytest.fail(f"Unsupported instruction in remap test: {inst}")
    return regs[str(sgpr("WorkGroup0"))]


def _remap(grid, xccOf):
    module = PersistentClusterAIDRemap(_Writer(), _kernel(), "skGrid")
    return [_run(module, w, grid, xccOf(w)) for w in range(grid)]


@pytest.mark.parametrize("grid", [1, 7, 8, 9, 15, 16, 17, 24, 31, 64, 100])
@pytest.mark.parametrize("start", range(_NUM_XCC))
def test_round_robin_dispatch_is_a_bijection_with_contiguous_aid_halves(grid, start):
    xccOf = lambda w: (w + start) % _NUM_XCC
    mapped = _remap(grid, xccOf)
    assert sorted(mapped) == list(range(grid))
    full = grid - grid % _NUM_XCC
    for w, m in enumerate(mapped):
        if w >= full:
            assert m == w, "the last W % 8 workers keep their id"
        else:
            assert m // (full // 2) == xccOf(w) // 4, "each AID owns one contiguous half of [0, Wf)"


def test_non_round_robin_dispatch_collides():
    # Documents the hazard: two workers on one XCC within a group of 8 share a worker id.
    mapped = _remap(16, lambda w: 4 if w == 5 else w % _NUM_XCC)
    assert len(set(mapped)) < len(mapped)


@pytest.mark.parametrize("kernel,expected", [
    (_kernel(), True),
    (_kernel(aid=-1), False),
    (_kernel(cluster=(1, 1)), False),
    (_kernel(strategy="DataParallel"), True),
    (_kernel(strategy="DataParallel", cluster=(1, 1)), False),
    (_kernel(assignment="DynamicWorkQueue"), False),
    (_kernel(strategy="None"), False),
])
def test_enabled_only_for_persistent_static_clusters_with_hardware_aid(kernel, expected):
    assert persistentClusterAIDRemapEnabled(kernel) is expected
    assert bool(list(PersistentClusterAIDRemap(_Writer(), kernel, "skGrid").flatitems())) is expected
