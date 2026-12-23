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
"""Muse Spark MXFP4 experts across the 4 ranks of a gfx1250 TP4 group, on
the regular path's preprocessed expert weights."""

from __future__ import annotations

import socket
from datetime import timedelta

import muse_spark_reference as ref
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from monokernel_testing import fill, payloads, words  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    Stage,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.weight_preprocess import (  # noqa: E402
    _swizzle_mxfp4,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    dims,
    moe_experts,
)

# 64 experts; random picks come from the first 24, so the rows share many
# and the slot lanes run several slots. Picks of a set number of distinct
# experts (_picks) cover up to 16 slots a lane.
WORLD, POOLED, INTER, EXPERTS, TOP_K = 4, 4096, 1024, 128, 8
RANDOM_EXPERTS = 24


@gluon.jit
def experts_kernel(
    scratch,
    step,
    bases,
    w13,
    s13,
    w2,
    s2,
    s13_we,
    s13_wn,
    s13_se,
    s13_sn,
    s2_we,
    s2_wn,
    s2_se,
    s2_sn,
    pre_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    ROWS_IN_THREAD: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "slt")
    if active:
        moe_experts.slot_table_stage(mb, "slt")
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_experts.xq_stage(mb, task, pre_gain, "xq")
    task, active = schedule.stage_task(PLAN, "ex1")
    if active:
        # No icache.pad in this kernel: no prefetch.
        moe_experts.ex1_stage(
            mb,
            task,
            w13,
            s13,
            s13_we,
            s13_wn,
            s13_se,
            s13_sn,
            False,
            ROWS_IN_THREAD,
            "ex1",
        )
    task, active = schedule.stage_task(PLAN, "ex2")
    if active:
        moe_experts.ex2_stage(
            mb, task, w2, s2, s2_we, s2_wn, s2_se, s2_sn, RANK, ROWS_IN_THREAD, "ex2"
        )


def _raw_experts(rank: int, device: torch.device):
    """Random MXFP4 expert shards of ``rank``, made on ``device``: w13 rows
    interleave gate / up."""
    g = torch.Generator(device).manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g, device=device)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, POOLED // 2), **kw)
    s13 = torch.randint(122, 127, (EXPERTS, 2 * INTER, POOLED // 32), **kw)
    w2 = torch.randint(0, 256, (EXPERTS, POOLED, INTER // 2), **kw)
    s2 = torch.randint(118, 123, (EXPERTS, POOLED, INTER // 32), **kw)
    return w13, s13, w2, s2


def _picks(g: torch.Generator, rows: int, distinct: int | None) -> torch.Tensor:
    """Each row's 8 picks, ``int32 [rows, 8]``: random among the first
    ``RANDOM_EXPERTS`` experts, or exactly ``distinct`` experts dealt to the
    rows' picks in turn (each row's 8 differ)."""
    if distinct is None:
        return torch.stack(
            [torch.randperm(RANDOM_EXPERTS, generator=g)[:TOP_K] for _ in range(rows)]
        ).to(torch.int32)
    chosen = torch.randperm(EXPERTS, generator=g)[:distinct]
    deal = torch.arange(rows * TOP_K).view(rows, TOP_K) % distinct
    order = torch.argsort(torch.rand(rows, TOP_K, generator=g), dim=1)
    return chosen[deal.gather(1, order)].to(torch.int32)


def _slot_table(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The slot table's words for picks ``ids`` ``[rows, TOP_K]``: each slot's
    word (its expert, the slot count above bit 16), slots in order of each
    expert's first pick in row-major pick order; and each slot's row picks
    ``[slots, next_power_of_2(rows)]`` (the row's pick of the expert, -1 if
    none or past the rows)."""
    rows = ids.shape[0]
    experts = list(dict.fromkeys(ids.flatten().tolist()))
    picks = torch.full(
        (len(experts), 1 << (rows - 1).bit_length()), -1, dtype=torch.int32
    )
    for s, e in enumerate(experts):
        for r in range(rows):
            hit = (ids[r] == e).nonzero()
            if hit.numel():
                picks[s, r] = int(hit[0, 0])
    head = torch.tensor(experts, dtype=torch.int32) | (len(experts) << 16)
    return head, picks


def _worker(me: int, port: int, rows: int, distinct: int | None) -> None:
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=600),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = Plan(
            grid=256,
            stages=moe_experts.stages(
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
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        w13, s13 = _swizzle_mxfp4(*_raw_experts(me, device)[:2])
        w2, s2 = _swizzle_mxfp4(*_raw_experts(me, device)[2:])
        group.finish_prepare()
        # Two inputs, each launched with both row bookkeepings
        # (moe_experts._picked_rows's ROWS_IN_THREAD) on its own step: both
        # must match the reference and give the same bits.
        first = {}
        for launch in range(4):
            in_thread = launch % 2 == 1
            step = 10 + launch
            tag = launch_tag(step, 0)
            g = torch.Generator().manual_seed(77 + launch // 2)
            pooled = torch.randn(rows, POOLED, generator=g).to(torch.bfloat16)
            gain = 1.0 + 0.1 * torch.randn(POOLED, generator=g)
            gain = gain.to(torch.bfloat16).float()
            ids = _picks(g, rows, distinct)
            if distinct is not None:
                assert ids.unique().numel() == distinct
            for row in range(rows):
                route = torch.cat(
                    [ids[row], torch.full((TOP_K,), 0.125).view(torch.int32)]
                )
                fill(scratch, plan, "route", route.to(device), tag, row=row)
                fill(
                    scratch,
                    plan,
                    "cg",
                    pooled[row].view(torch.int32).to(device),
                    tag,
                    copy=step & 1,
                    row=row,
                )
            experts_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                group.bases,
                w13,
                s13,
                w2,
                s2,
                w13.stride(0),
                w13.stride(2),
                s13.stride(0),
                s13.stride(2),
                w2.stride(0),
                w2.stride(2),
                s2.stride(0),
                s2.stride(2),
                gain.to(device),
                plan.key,
                me,
                in_thread,
                num_warps=dims.NUM_WARPS,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            dist.barrier()
            # The slot table, exactly.
            head, picks = _slot_table(ids)
            slots, rp = picks.shape
            table = words(scratch, plan, "slt", moe_experts.SLT_WORDS).cpu()
            assert torch.equal(table[:slots], head)
            at = int(moe_experts.SLT_PICKS) + torch.arange(slots)[:, None] * int(
                moe_experts.MAX_ROWS
            )
            assert torch.equal(table[at + torch.arange(rp)[None, :]], picks)
            # Each source rank's partials in FP64 and a bound on the
            # kernel's (ref.expert_partials_bounded).
            want = [
                tuple(
                    t.cpu()
                    for t in ref.expert_partials_bounded(
                        _raw_experts(src, device),
                        pooled.to(device),
                        gain.to(device),
                        ids.long().to(device),
                        slice(0, POOLED),
                    )
                )
                for src in range(WORLD)
            ]
            for row in range(rows):
                got = payloads(
                    scratch,
                    plan,
                    "rr",
                    WORLD * TOP_K * POOLED // 2,
                    tag,
                    row=row,
                    copy=step & 1,
                )
                got = got.view(torch.bfloat16).view(WORLD, TOP_K, POOLED).cpu()
                if in_thread:
                    assert torch.equal(got.view(torch.int16), first[row]), row
                else:
                    first[row] = got.view(torch.int16).clone()
                for src in range(WORLD):
                    exact, bound = want[src]
                    err = (got[src].double() - exact[row]).abs()
                    assert torch.all(err <= bound[row]), (
                        src,
                        float((err / bound[row]).max()),
                    )
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "rows, distinct",
    # (16, 8): every row picks the same experts; (16, 128): all distinct.
    [(1, None), (3, None), (8, None), (16, None), (8, 64), (16, 128), (16, 8)],
)
def test_experts_match_reference(rows: int, distinct: int | None):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, rows, distinct), nprocs=WORLD, join=True)


@gluon.jit
def _xq_only_kernel(
    scratch,
    step,
    bases,
    pre_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_experts.xq_stage(mb, task, pre_gain, "xq")


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_xq_single_poll_preserves_norm_and_codes(rows: int):
    """Non-replicated cg poll in xq_stage preserves exact MXFP4 codes and
    scales across both K halves on a single GPU."""
    world = 8
    plan = Plan(
        grid=256,
        world=world,
        stages=(Stage("xq", rows * 2, 0, reads=("cg",), writes=("xqf",)),),
        regions=(("cg", POOLED // 2),) + moe_experts.regions(world),
        rows=rows,
        chain=rows,
        peers=("cg",),
        external=("cg",),
    )
    gen = torch.Generator().manual_seed(700 + rows)
    cg_bf16 = torch.randn(rows, POOLED, generator=gen, dtype=torch.bfloat16)
    pre_gain = (1.0 + 0.1 * torch.randn(POOLED, generator=gen)).float().cuda()
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    bases = torch.full((world,), scratch.data_ptr(), dtype=torch.int64, device="cuda")
    step = 3
    tag = launch_tag(step, 0)
    for r in range(rows):
        fill(
            scratch,
            plan,
            "cg",
            cg_bf16[r].view(torch.int32).cuda(),
            tag,
            row=r,
            copy=step & 1,
        )
    _xq_only_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        bases,
        pre_gain,
        plan.key,
        0,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    half_words = int(moe_experts.XQ_HALF_WORDS)
    for r in range(rows):
        flags = payloads(scratch, plan, "xqf", 2, tag, row=r)
        assert flags.numel() == 2
        raw = words(scratch, plan, "xq", 2 * half_words, row=r).cpu()
        # Check non-zero quantized codes and finite non-zero E8M0 scales in both K halves.
        for h in range(2):
            half = raw[h * half_words : (h + 1) * half_words]
            codes = half[: POOLED // 16]
            scales = half[POOLED // 16 :].view(torch.uint8)
            assert codes.any()
            assert (scales > 0).all() and (scales < 255).all()
