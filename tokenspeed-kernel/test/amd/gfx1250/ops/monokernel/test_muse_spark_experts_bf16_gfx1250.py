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
"""Muse Spark BF16 experts (layers 0 and 61) across the 4 ranks of a gfx1250
TP4 group, bit for bit against the regular BF16 expert stages on the rows
the launch's xq stage normed."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from monokernel_testing import fill, payloads, words  # noqa: E402
from test_bfgemv_gfx1250 import _regular  # noqa: E402
from test_muse_spark_experts_gfx1250 import _picks, _slot_table  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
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
    moe_experts,
    moe_experts_bf16,
)

# The checkpoint's 256 BF16 experts at TP4 (a rank's intermediate: 1024).
WORLD, POOLED, INTER, EXPERTS, TOP_K = 4, 4096, 1024, 256, 8


@gluon.jit
def experts_bf16_kernel(
    scratch, step, bases, w13, w2, w13_we, w2_we, pre_gain,
    PLAN: gl.constexpr, RANK: gl.constexpr,
):  # fmt: skip
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "slt")
    if active:
        moe_experts_bf16.slot_table_stage(mb, "slt")
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_experts_bf16.xq_stage(mb, task, pre_gain, "xq")
    task, active = schedule.stage_task(PLAN, "ex1")
    if active:
        # No icache.pad in this kernel: no prefetch.
        moe_experts_bf16.ex1_stage(mb, task, w13, w13_we, False, "ex1")
    task, active = schedule.stage_task(PLAN, "ex2")
    if active:
        moe_experts_bf16.ex2_stage(mb, task, w2, w2_we, RANK, "ex2")


def _experts(rank: int, device: torch.device):
    """Random BF16 expert shards of ``rank`` on ``device``: w13 ``[E, 2
    inter, 4096]`` (gate rows, then up rows), w2 ``[E, 4096, inter]``."""
    g = torch.Generator(device).manual_seed(900 + rank)
    w13 = torch.randn(EXPERTS, 2 * INTER, POOLED, generator=g, device=device) / 32
    w2 = torch.randn(EXPERTS, POOLED, INTER, generator=g, device=device) / 16
    return w13.to(torch.bfloat16), w2.to(torch.bfloat16)


def _plan(rows: int) -> Plan:
    return Plan(
        grid=256,
        stages=moe_experts_bf16.stages(
            {"slt": 255, "xq": 224, "ex1": 0, "ex2": 0}, rows, WORLD
        ),
        regions=(("route", 2 * TOP_K), ("cg", POOLED // 2))
        + moe_experts.regions(WORLD),
        rows=rows,
        chain=rows,
        external=("route", "cg"),
        world=WORLD,
        peers=("cg",) + moe_experts.PEERS,
    )


def _worker(me: int, port: int, rows: int, distinct: int | None) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = _plan(rows)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        w13, w2 = _experts(me, device)
        group.finish_prepare()
        for launch in range(2):
            step = 10 + launch
            tag = launch_tag(step, 0)
            g = torch.Generator().manual_seed(77 + launch)
            pooled = torch.randn(rows, POOLED, generator=g).to(torch.bfloat16)
            gain = 1.0 + 0.1 * torch.randn(POOLED, generator=g)
            gain = gain.to(torch.bfloat16).float()
            ids = _picks(g, rows, distinct)
            for row in range(rows):
                route = torch.cat(
                    [ids[row], torch.full((TOP_K,), 0.125).view(torch.int32)]
                )
                fill(scratch, plan, "route", route.to(device), tag, row=row)
                fill(
                    scratch, plan, "cg", pooled[row].view(torch.int32).to(device),
                    tag, copy=step & 1, row=row,
                )  # fmt: skip
            experts_bf16_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                group.bases,
                w13,
                w2,
                w13.stride(0),
                w2.stride(0),
                gain.to(device),
                plan.key,
                me,
                num_warps=dims.NUM_WARPS,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            dist.barrier()
            head, picks = _slot_table(ids)
            slots, rp = picks.shape
            table = words(scratch, plan, "slt", moe_experts.SLT_WORDS).cpu()
            assert torch.equal(table[:slots], head)
            # xq: the rows' normed BF16 values, within a BF16 rounding of an
            # FP64 norm (the sums of squares run in another order).
            normed = torch.stack(
                [
                    words(scratch, plan, "p1", POOLED // 2, row=row)
                    .view(torch.bfloat16)
                    .cpu()
                    for row in range(rows)
                ]
            )
            x = pooled.double()
            eps = dims.PRE_EPS.value
            want = x * torch.rsqrt((x * x).mean(1, keepdim=True) + eps) * gain
            assert torch.all((normed.double() - want).abs() <= want.abs() / 128 + 1e-30)
            # Each source rank's partials: the regular BF16 stages' outputs
            # on the same normed rows, bit for bit.
            for src in range(WORLD):
                sw13, sw2 = _experts(src, device)
                _, outputs = _regular(normed.to(device), sw13, sw2, ids.to(device))
                outputs = outputs.view(rows, TOP_K, POOLED).cpu()
                del sw13, sw2
                for row in range(rows):
                    got = payloads(
                        scratch, plan, "rr", WORLD * TOP_K * POOLED // 2, tag,
                        row=row, copy=step & 1,
                    )  # fmt: skip
                    got = got.view(torch.bfloat16).view(WORLD, TOP_K, POOLED).cpu()
                    assert torch.equal(got[src], outputs[row]), (src, row)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


# Rows 1, 8 and 16 with random picks; 16 rows of 128 distinct experts give
# a lane of 32 at TP4 four slots.
@pytest.mark.parametrize(
    ("rows", "distinct"), [(1, None), (8, None), (16, None), (16, 128)]
)
def test_bf16_experts_match_the_regular_stages_bitwise(rows: int, distinct: int | None):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} GPUs are required")
    mp.spawn(_worker, args=(_free_port(), rows, distinct), nprocs=WORLD)
