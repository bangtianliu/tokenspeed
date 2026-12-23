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

from monokernel_testing import fill, fill_words, payloads, words  # noqa: E402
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
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import (  # noqa: E402
    gemv,
    mailbox,
    mxgemv,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    dims,
    layer,
    moe_experts,
    moe_experts_bf16,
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


@gluon.jit
def _dump_xq_step(tile, output, step, WIDTH: gl.constexpr):
    lay: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [8, 1], [1, 0])
    row = gl.arange(0, 16, gl.SliceLayout(1, lay))[:, None]
    col = gl.arange(0, WIDTH, gl.SliceLayout(0, lay))[None, :]
    gl.store(output + (row * 4 + step) * WIDTH + col, tile.index(step).load(lay))


@gluon.jit
def _read_xq_tiles(scratch, output, scales, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, gl.full((), 1, gl.int32), PLAN, None)
    x, xs = mxgemv.row_buffers(1024, 4)
    # Require the loader to initialize padding even on reused LDS.
    poison: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [8, 1], [1, 0])
    for step in gl.static_range(4):
        x.index(step).store(gl.full([16, 512], 255, gl.uint8, poison))
        xs.index(step).store(gl.full([16, 32], 255, gl.uint8, poison))
    gemv.lds_barrier()
    moe_experts._load_xq(mb, x, xs)
    gemv.lds_barrier()
    for step in gl.static_range(4):
        _dump_xq_step(x, output, step, 512)
        _dump_xq_step(xs, scales, step, 32)


def _xq_tiles(rows: int):
    plan = layer.layer_plan(
        world=8,
        full=False,
        experts_bf16=False,
        rows=rows,
        chain=rows,
        proj_in=False,
        proj_out=False,
    )
    g = torch.Generator().manual_seed(82)
    values = torch.zeros(16, 4, 512, dtype=torch.uint8)
    scales = torch.zeros(16, 4, 32, dtype=torch.uint8)
    values[:rows].random_(1, 256, generator=g)
    scales[:rows].random_(1, 256, generator=g)
    # Each half stores two steps of packed activations followed by their scales.
    scratch = torch.full((plan.scratch_pairs,), -1, dtype=torch.int64)
    for row in range(rows):
        source = torch.cat(
            (values[row].reshape(2, -1), scales[row].reshape(2, -1)), dim=1
        )
        fill_words(scratch, plan, "xq", source, row=row)
    return plan, scratch, values, scales


@pytest.mark.parametrize("rows", [1, 2, 4, 6, 7, 8, 9, 16])
def test_xq_tile_bytes_and_padding(rows: int):
    plan, scratch, values, scales = _xq_tiles(rows)
    output = torch.full_like(values, 255, device="cuda")
    out_scales = torch.full_like(scales, 255, device="cuda")
    _read_xq_tiles[(1,)](
        scratch.cuda(),
        output,
        out_scales,
        plan.key,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    assert torch.equal(output.cpu(), values)
    assert torch.equal(out_scales.cpu(), scales)


@gluon.jit
def _read_slots(
    scratch,
    tag,
    result,
    needed,
    PLAN: gl.constexpr,
    LANES: gl.constexpr,
    SPLIT: gl.constexpr,
):
    """One CTA per lane, including the lanes with no picks."""
    mb = mailbox.Mailbox(scratch, gl.load(tag), PLAN, None)
    lane = gl.program_id(0)
    if lane == 0:
        moe_experts.slot_table_stage(mb, "slt")
    moe_experts._poll_slots(mb)
    picks = moe_experts._picks_buffer()
    table, count, raw = moe_experts._lane_table_load(mb, lane, LANES)
    experts, count = moe_experts._lane_table_store(table, count, raw, picks, LANES)
    whole = moe_experts._lane_slots(count, lane, LANES)
    units = 0
    R: gl.constexpr = schedule.rows(PLAN)
    WORLD_SIZE: gl.constexpr = schedule.world(PLAN)
    REM: gl.constexpr = moe_experts.rem_at(WORLD_SIZE)
    if SPLIT:
        rl: gl.constexpr = gl.SliceLayout(
            0, moe_experts._picks_layout(1, gl.num_warps())
        )
        rem = gl.full([16], -1, gl.int32, rl)
        if moe_experts._splits_remainder(count, WORLD_SIZE):
            experts, whole, units, rem = moe_experts._remainder_table(
                mb, lane, count, experts, picks
            )
    gemv.lds_barrier()
    if SPLIT and R <= 8:
        hit = moe_experts._needed_rows(
            picks, whole, units, R, REM, moe_experts._lane_max_slots(R, LANES)
        )
        gl.store(needed + lane, hit)
        if R > 1:
            regs = moe_experts._needed_rows_regs(raw, rem, whole, units, R)
            gl.store(needed + LANES + lane, regs)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    r = gl.arange(0, 16, layout)
    for j in range(whole + units):
        entry = gl.where(j < whole, j, REM)
        expert = moe_experts._expert_of(experts, entry)
        out = result + (lane * 9 + j) * 17
        gl.store(out, expert)
        gl.store(out + 1 + r, picks.index(entry).load(layout), mask=r < R)


@pytest.mark.parametrize("rows", [1, 8, 9, 16])
@pytest.mark.parametrize("bf16", [False, True], ids=["mx", "bf16"])
def test_expert_slot_lanes(rows: int, bf16: bool):
    """Check both consumers against first-pick order, including split K halves."""
    _check_slot_lanes(8, rows, bf16)


@pytest.mark.parametrize("rows", [2, 4, 6, 8])
def test_mx_slot_lanes_tp4(rows: int):
    _check_slot_lanes(4, rows, False)


def _check_slot_lanes(world: int, rows: int, bf16: bool):
    plan = layer.layer_plan(
        world=world,
        full=bf16,
        experts_bf16=bf16,
        rows=rows,
        chain=1,
        proj_in=False,
        proj_out=False,
    )
    stages = moe_experts_bf16 if bf16 else moe_experts
    scratch = torch.empty(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    tag = torch.tensor([196], dtype=torch.int32, device="cuda")
    g = torch.Generator().manual_seed(42)
    limit = rows * TOP_K
    # Exercise an exact number of lanes and the boundaries of the split
    # remainder rule, then fill every available slot.
    ex1_lanes = stages.ex1_lanes_of(world)
    counts = {8, 32, 33, 48, 49, 64, 65, limit}
    for boundary in (ex1_lanes, ex1_lanes + ex1_lanes // 2, 2 * ex1_lanes):
        counts.update((boundary, boundary + 1))
    for distinct in sorted(counts):
        if distinct > limit:
            continue
        ids = _picks(g, rows, distinct)
        head, picks = _slot_table(ids)
        assert len(head) == distinct
        for lanes, split in (
            (ex1_lanes, not bf16),
            (int(moe_experts.EX2_LANES), False),
        ):
            scratch.fill_(-2)
            for row in range(rows):
                fill(scratch, plan, "route", ids[row].cuda(), 196, row=row)
            # At most eight whole slots per lane and one remainder entry.
            expected = torch.full((lanes, 9, 17), -2, dtype=torch.int32)
            whole, rem = divmod(distinct, lanes)
            for lane in range(lanes):
                slots = range(lane, distinct, lanes)
                if split and 0 < rem <= lanes // 2:
                    slots = list(range(lane, whole * lanes, lanes))
                    if lane < 2 * rem:
                        slots.append(whole * lanes + lane // 2)
                for j, slot in enumerate(slots):
                    expected[lane, j, 0] = head[slot] & 0xFFFF
                    expected[lane, j, 1 : 1 + rows] = picks[slot, :rows]
            got = torch.full_like(expected, -2, device="cuda")
            needed = torch.full((2, lanes), -1, dtype=torch.int32, device="cuda")
            _read_slots[(lanes,)](
                scratch,
                tag,
                got,
                needed,
                plan.key,
                lanes,
                split,
                num_warps=dims.NUM_WARPS,
                **extern_compile_options(),
            )
            assert torch.equal(got.cpu(), expected)
            if split and rows <= 8:
                hit = (expected[:, :, 1:] >= 0).any(dim=1).int()
                bits = (hit << torch.arange(16)).sum(dim=1).int()
                assert torch.equal(needed[0].cpu(), bits)
                if rows > 1:
                    assert torch.equal(needed[1].cpu(), bits)


@gluon.jit
def _dump_h1(tile, dst, WIDTH: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [8, 1], [1, 0])
    row = gl.arange(0, 16, gl.SliceLayout(1, layout))[:, None]
    col = gl.arange(0, WIDTH, gl.SliceLayout(0, layout))[None, :]
    gl.store(dst + row * WIDTH + col, tile.index(0).load(layout))


@gluon.jit
def _retry_h1(
    before,
    after,
    picks,
    output,
    scales,
    tag_ptr,
    PLAN: gl.constexpr,
    LOCAL: gl.constexpr,
):
    # Two snapshots of one mailbox. All preloads in the late case have
    # old tags. The only way to get the new bytes is the real stale-lane loop.
    tag = gl.load(tag_ptr)
    old = mailbox.Mailbox(before, tag, PLAN, None)
    new = mailbox.Mailbox(after, tag, PLAN, None)
    slots = moe_experts._picks_buffer()
    width: gl.constexpr = dims.inter(schedule.world(PLAN))
    x, xs = mxgemv.row_buffers(width, 1)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    r = gl.arange(0, 16, layout)
    for i in gl.static_range(4):
        slots.index(i).store(gl.load(picks + 16 * i + r))
    gemv.lds_barrier()
    poison: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [8, 1], [1, 0])
    for j in range(4):
        # Reused LDS may hold nonzero activations and scales from ex1.
        x.index(0).store(gl.full([16, width // 2], 255, gl.uint8, poison))
        xs.index(0).store(gl.full([16, width // 32], 255, gl.uint8, poison))
        gemv.lds_barrier()
        pending = moe_experts._load_h1(old, slots, j, LOCAL)
        moe_experts._gather_h1(new, pending, x, xs)
        gemv.lds_barrier()
        _dump_h1(x, output + j * 16 * (width // 2), width // 2)
        _dump_h1(xs, scales + j * 16 * (width // 32), width // 32)
        gemv.lds_barrier()


def _h1_operands(plan):
    rows = plan.rows
    n = moe_experts.h1_pairs_of(plan.world)
    word_count = dims.inter_of(plan.world) // 8
    # A stale pick in a padded row must never contribute to either tile.
    picks = torch.full((4, 16), 7, dtype=torch.int32)
    picks[:, :rows] = -1
    picks[0, :rows] = torch.arange(rows) % TOP_K
    picks[1, 1:rows:3] = 2
    picks[2, rows - 1] = 3
    picks[3, :rows:2] = 5
    if rows == 8:
        picks[1, :8] = torch.tensor([-1, -1, 7, -1, 0, -1, 5, -1])
        picks[3, :8] = torch.tensor([5, -1, -1, 1, -1, 3, -1, 4])
    payload = torch.randint(
        1, 1 << 31, (rows, TOP_K, n), generator=torch.Generator().manual_seed(56)
    )
    now = torch.zeros(plan.scratch_pairs, dtype=torch.int64)
    view = now[plan.offset("h1") :].as_strided((rows, TOP_K, n), (plan.row_pairs, n, 1))
    view.copy_((196 << 32) | payload)
    expected = torch.zeros((4, 16, n), dtype=torch.int32)
    for i, row in (picks[:, :rows] >= 0).nonzero().tolist():
        expected[i, row] = payload[row, int(picks[i, row])].int()
    words = expected[:, :, :word_count].contiguous().view(torch.uint8)
    scales = (
        expected[:, :, word_count:]
        .contiguous()
        .view(torch.uint8)
        .reshape(4, 16, -1, 4)[..., :2]
    )
    return picks, now, words, scales.contiguous().reshape(4, 16, -1)


@pytest.mark.parametrize("local", [False, True], ids=["full", "sliding"])
@pytest.mark.parametrize("case", ["ready", "late", "mixed"])
def test_h1_preload_retry(local: bool, case: str):
    _check_h1(8, 8, local, case)


@pytest.mark.parametrize("world,rows", [(4, 8), (8, 2), (8, 7), (8, 9)])
def test_h1_padding_with_stale_picks(world: int, rows: int):
    _check_h1(world, rows, False, "mixed")


def _check_h1(world: int, rows: int, local: bool, case: str):
    plan = layer.layer_plan(
        world=world,
        full=not local,
        experts_bf16=False,
        rows=rows,
        chain=rows,
        proj_in=True,
        proj_out=True,
    )
    n = moe_experts.h1_pairs_of(world)
    picks, now, words, scales = _h1_operands(plan)
    before = now.clone()
    tile = before[plan.offset("h1") :].as_strided(
        (rows, TOP_K, n), (plan.row_pairs, n, 1)
    )
    if case != "ready":
        tile[:, :, :: 1 if case == "late" else 2] = (195 << 32) | 0xDEADBEEF
    out = torch.full_like(words, 255, device="cuda")
    out_scales = torch.full_like(scales, 255, device="cuda")
    _retry_h1[(1,)](
        before.cuda(),
        now.cuda(),
        picks.cuda(),
        out,
        out_scales,
        torch.tensor([196], dtype=torch.int32, device="cuda"),
        plan.key,
        local,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    assert torch.equal(out.cpu(), words)
    assert torch.equal(out_scales.cpu(), scales)
