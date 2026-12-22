# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Muse Spark QKVG and gate stages on gfx1250: the fused q | k | v | gate
projection of one TP4 rank, in four K quarters."""

from __future__ import annotations

import muse_spark_reference as ref
import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from monokernel_testing import fill, payloads  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    dims,
    qkvg,
)

WORLD = 4
HIDDEN = int(dims.HIDDEN)
QKVG, GATE_ROW = dims.qkvg_of(WORLD), dims.gate_row_of(WORLD)
KSPLIT = int(qkvg.KSPLIT)


@gluon.jit
def qkvg_kernel(scratch, step, w, a, a_stride, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    task, active = schedule.stage_task(PLAN, "qkvg")
    if active:
        qkvg.qkvg_stage(mb, task, w, a, a_stride, "qkvg")
    task, active = schedule.stage_task(PLAN, "gate")
    if active:
        qkvg.gate_stage(mb, task, w, a, a_stride, "gate")


def _plan(rows: int) -> Plan:
    return Plan(
        grid=256,
        world=WORLD,
        stages=qkvg.stages({"qkvg": 0, "gate": 80}, True, False, WORLD),
        regions=qkvg.regions(WORLD),
        rows=rows,
        chain=1,
    )


def _run(w, a_full, rows: int, step: int):
    plan = _plan(rows)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    qkvg_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        w.cuda(),
        a_full.cuda(),
        a_full.stride(0),
        plan.key,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    return plan, scratch


def _inputs(rows: int):
    g = torch.Generator().manual_seed(rows)
    w = (torch.randn(QKVG, HIDDEN, generator=g) / HIDDEN**0.5).to(torch.bfloat16)
    # A row stride wider than the row checks the row addressing.
    a_full = torch.randn(rows, HIDDEN + 64, generator=g).to(torch.bfloat16)
    return w, a_full


@pytest.mark.parametrize("rows", [1, 2, 3, 8, 16])
def test_qkvg_quarters_sum_to_the_bf16_rounded_fp32_projection(rows):
    w, a_full = _inputs(rows)
    a = a_full[:, :HIDDEN]
    step = 3
    plan, scratch = _run(w, a_full, rows, step)
    want, bound = ref.bf16_gemm(a, w)
    tag = launch_tag(step, 0)
    # Every pair the tasks put, in each row's copy of both regions; payloads
    # checks the values' tags. No other pair may be written.
    written = torch.zeros(plan.scratch_pairs, dtype=torch.bool)
    for r in range(rows):
        for region, n in (("qkvg", GATE_ROW), ("gate", QKVG - GATE_ROW)):
            start = plan.offset(region) + r * plan.row_pairs
            written[start : start + KSPLIT * n] = True
    assert not torch.any(scratch.cpu()[~written])
    for r in range(rows):
        parts = []
        for region, n in (("qkvg", GATE_ROW), ("gate", QKVG - GATE_ROW)):
            got = payloads(scratch, plan, region, KSPLIT * n, tag, row=r)
            parts.append(got.view(torch.float32).cpu().view(KSPLIT, n))
        # The consumers' value: the FP32 sum of the quarters in order,
        # rounded to BF16.
        quarters = torch.cat(parts, dim=1)
        total = quarters[0]
        for q in range(1, KSPLIT):
            total = total + quarters[q]
        got = total.to(torch.bfloat16)
        err = (got.double() - want[r]).abs()
        assert torch.all(err <= bound[r]), float((err / bound[r]).max())


@gluon.jit
def gate_split_kernel(scratch, step, w, a, a_stride, proj, PLAN: gl.constexpr):
    """gnext (a launch's tail) when the plan has it, else the next launch's
    gate continuation."""
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    if schedule.has_stage(PLAN, "gnext"):
        task, active = schedule.stage_task(PLAN, "gnext")
        if active:
            desc, ring = qkvg.qnext_ring(w, schedule.world(PLAN))
            qkvg.gnext_prefetch(mb, task, desc, ring, "gnext")
            qkvg.gnext_finish(mb, task, desc, ring, proj, "gnext")
    else:
        task, active = schedule.stage_task(PLAN, "gatec")
        if active:
            qkvg.gate_cont_stage(mb, task, w, a, a_stride, proj, "gatec")


@pytest.mark.parametrize("rows", [2, 3, 8, 16])
def test_gate_split_across_launches_matches_the_whole_gate_bit_for_bit(rows):
    """gnext's first half of each gate task, continued by the next launch's
    gate task, puts the same quarter sums as one whole gate task."""
    w, a_full = _inputs(rows)
    a = a_full[:, :HIDDEN].contiguous()
    step = 5
    tag = launch_tag(step, 0)
    whole_plan, whole = _run(w, a_full, rows, step)
    gnext_plan = Plan(
        grid=256,
        world=WORLD,
        stages=qkvg.next_stages({"qnext": 96, "gnext": 0}, True, WORLD)[1:],
        regions=qkvg.regions(WORLD) + (("anx", HIDDEN // 2),),
        rows=rows,
        chain=1,
        external=("anx",),
    )
    scratch = torch.zeros(gnext_plan.scratch_pairs, dtype=torch.int64, device="cuda")
    for r in range(rows):
        fill(scratch, gnext_plan, "anx", a[r].view(torch.int32).cuda(), tag, row=r)
    proj = torch.full(
        (rows, qkvg.proj_words_of(WORLD)), -1, dtype=torch.int32, device="cuda"
    )
    w_dev = w.cuda()
    step_t = torch.full((1,), step, dtype=torch.int32, device="cuda")
    gate_split_kernel[(256,)](
        scratch,
        step_t,
        w_dev,
        a.cuda(),
        HIDDEN,
        proj,
        gnext_plan.key,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    cont_plan = Plan(
        grid=256,
        world=WORLD,
        stages=qkvg.stages({"qkvg": 0, "gate": 192}, False, True, WORLD),
        regions=qkvg.regions(WORLD),
        rows=rows,
        chain=1,
    )
    scratch = torch.zeros(cont_plan.scratch_pairs, dtype=torch.int64, device="cuda")
    gate_split_kernel[(256,)](
        scratch,
        step_t,
        w_dev,
        a.cuda(),
        HIDDEN,
        proj,
        cont_plan.key,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    n = KSPLIT * (QKVG - GATE_ROW)
    for r in range(rows):
        want = payloads(whole, whole_plan, "gate", n, tag, row=r)
        got = payloads(scratch, cont_plan, "gate", n, tag, row=r)
        assert torch.equal(got, want), int((got != want).sum())


def test_gate_split_runs_only_into_a_full_attention_layer():
    """gnext ends a launch (of up to 8 rows) whose next layer is a
    full-attention one, whose proj_in launch then runs gatec in place of
    gate; sliding layers keep the whole gate."""
    from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import layer

    def names(rows=8, **kw):
        return [
            s.name
            for s in layer.layer_plan(world=WORLD, rows=rows, chain=8, **kw).stages
        ]

    out = names(full=False, proj_in=False, proj_out=True, next_full=True)
    assert out[-2:] == ["qnext", "gnext"]
    assert "gnext" not in names(
        full=False, proj_in=False, proj_out=True, next_full=False
    )
    got = names(full=True, proj_in=True, proj_out=False, next_full=False)
    assert "gatec" in got and "gate" not in got
    for full, proj_in in ((False, True), (True, False), (False, False)):
        got = names(full=full, proj_in=proj_in, proj_out=False, next_full=False)
        assert "gate" in got and "gatec" not in got
    # Past GATE_SPLIT_ROWS the launch keeps the whole gate (measured slower).
    got = names(16, full=True, proj_in=True, proj_out=True, next_full=True)
    assert "gate" in got and "gatec" not in got and "gnext" not in got


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 12, 16])
def test_head_tasks_share_no_cta_with_an_earlier_stage(rows):
    """Attention polls head_stage's q, k and v, so a head task queued behind
    another stage's task on its CTA (a gate task streams ~9 us of weights)
    holds the attention of its KV head: no stage before head runs on a head
    CTA, in any launch kind."""
    from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import layer

    G = layer.GRID
    for full in (False, True):
        for proj_in, proj_out, next_full in (
            (False, False, False),
            (False, True, False),
            (False, True, True),
            (True, False, False),
            (True, True, False),
            (True, True, True),
        ):
            if rows == 1 and (proj_in or proj_out):
                continue
            plan = layer.layer_plan(
                world=WORLD,
                full=full,
                rows=rows,
                chain=rows,
                proj_in=proj_in,
                proj_out=proj_out,
                next_full=next_full,
            )
            names = [s.name for s in plan.stages]
            head = plan.stage("head")
            ctas = {(head.base + t) % G for t in range(head.tasks)}
            for s in plan.stages[: names.index("head")]:
                shared = ctas & {(s.base + t) % G for t in range(s.tasks)}
                assert not shared, (full, proj_in, proj_out, s.name, sorted(shared))
