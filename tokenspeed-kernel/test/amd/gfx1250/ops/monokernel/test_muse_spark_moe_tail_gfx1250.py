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

"""Muse Spark combine, post-expert projection and boundary across the 4
ranks of a gfx1250 TP4 group."""

from __future__ import annotations

import math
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

from monokernel_testing import fill, payloads  # noqa: E402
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
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox, trace  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    dims,
    moe_tail,
)

WORLD, HIDDEN, POOLED, TOP_K, OWNED = 4, 8192, 4096, 8, 2048


@gluon.jit
def moe_tail_kernel(
    scratch,
    step,
    bases,
    pen_gain,
    w_post,
    post_gain,
    alpha,
    beta,
    in_gain,
    h_next,
    a_out,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    u_task, u_active = schedule.stage_task(PLAN, "unpool")
    up_desc, up_ring = moe_tail.unpool_ring(w_post, schedule.world(PLAN))
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        moe_tail.comb_stages(
            mb, task, pen_gain, up_desc, up_ring, u_task, u_active, RANK
        )
    if u_active:
        # No icache.pad here: the stage must not prefetch.
        moe_tail.unpool_stage(mb, u_task, up_desc, up_ring, active, False, "unpool")
    task, active = schedule.stage_task(PLAN, "unr")
    if active:
        moe_tail.unr_stage(mb, task, post_gain, alpha, beta, RANK, "unr")
    task, active = schedule.stage_task(PLAN, "out")
    if active:
        moe_tail.out_stage(mb, task, post_gain, beta, in_gain, a_out, h_next, "out")


def _inputs(launch: int, rows: int):
    """The route partials, route weights and ``h'`` of each row (leading
    dimension ``rows``), then the layer's weights."""
    g = torch.Generator().manual_seed(300 + launch)
    parts = (torch.randn(rows, WORLD, TOP_K, POOLED, generator=g) * 4).to(
        torch.bfloat16
    )
    w = torch.rand(rows, TOP_K, generator=g) + 0.1
    w = w / w.sum(-1, keepdim=True)
    hp = torch.randn(rows, HIDDEN, generator=g) * 2
    pen = (1.0 + 0.1 * torch.randn(POOLED, generator=g)).to(torch.bfloat16).float()
    w_post = (torch.randn(HIDDEN, POOLED, generator=g) / POOLED**0.5).to(torch.bfloat16)
    post = (1.0 + 0.1 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16).float()
    alpha = torch.rand(HIDDEN, generator=g) + 0.5
    beta = torch.rand(HIDDEN, generator=g) + 0.5
    ing = (1.0 + 0.1 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16).float()
    return parts, w, hp, pen, w_post, post, alpha, beta, ing


def _reference(parts, w, pen):
    """The combined row of one row's route partials in FP64, and a bound on
    the kernel's BF16 row's difference from it."""
    r = torch.zeros(TOP_K, POOLED)
    for s in range(WORLD):
        r = r + parts[s].float()
    # The combined row in FP64 from the same BF16 route sums (the kernel sums
    # the ranks in the same order), and a bound on the kernel's FP32 steps:
    # p's product, the norm's 4096-term sum of squares (6 standard deviations
    # of its roundings: ~2^-18.4 relative), rsqrt and the 8-term weighted sum
    # stay under 2^-17 of the terms' size; twice that, then one BF16 rounding.
    p64 = r.to(torch.bfloat16).double() * pen.double()
    terms = p64 * torch.rsqrt(p64.pow(2).mean(1, keepdim=True) + 1e-8)
    terms = terms * w[:, None].double()
    exact = terms.sum(0)
    sums = 2**-16 * terms.abs().sum(0)
    return exact, sums + 2**-8 * (exact.abs() + sums)


# Independent per-element errors move a norm's mean square by a sum of
# independent terms, each at most its bound (a standard deviation of at most
# bound / sqrt(3)): allow 6 standard deviations.
_SIGMAS = 6 / math.sqrt(3)


def _rms_error(x, dx):
    """The relative error of ``rms(x)`` from independent element errors of at
    most ``dx``, plus 2^-16 for the FP32 sum of squares (8192 terms: ~2^-17.6
    at 6 standard deviations) and rsqrt."""
    ms = x.pow(2).mean()
    return _SIGMAS * (x * dx).pow(2).sum().sqrt() / (x.numel() * ms) + 2**-16


def _downstream(cmb, hp, w_post, post, alpha, beta, ing):
    """From the kernel's BF16 combined row ``cmb``: ``h''`` (FP32 in the
    kernel) and ``a`` (BF16), each in FP64 with a bound on the kernel's
    difference.

    The post-expert projection is a BF16 GEMM (``ref.bf16_gemm``), whose
    errors are independent per element. Its norm's scale error is shared by
    every element of ``beta * y``, so it is carried as one signed term through
    the next norm. ``h''``'s two terms add a few FP32 roundings (2^-22 of
    their size); ``a`` rounds once to BF16.
    """
    y, dy = ref.bf16_gemm(cmb[None], w_post)
    x, dx = y[0] * post.double(), dy[0] * post.double().abs()
    inv = torch.rsqrt(x.pow(2).mean() + 1e-8)
    shared = _rms_error(x, dx)  # y's error: dx * inv, and +-shared * y
    y = x * inv
    h2 = beta.double() * y + alpha.double() * hp.double()
    v = beta.double() * y  # the shared error's direction in h''
    own = beta.double() * dx * inv + 2**-22 * (
        v.abs() + (alpha.double() * hp.double()).abs()
    )
    dh2 = own + shared * v.abs()
    # a = h'' / rms(h'') * ing: the independent part, then the shared one
    # (``v - a' * sum(h'' v) / (n rms)``, exact for a signed scale error).
    rms = torch.sqrt(h2.pow(2).mean() + 1e-5)
    a = h2 / rms
    common = (v - a * (h2 * v).sum() / (h2.numel() * rms)).abs() / rms
    da = own / rms + a.abs() * _rms_error(h2, own) + shared * common
    a, da = a * ing.double(), da * ing.double().abs()
    return h2, dh2, a, da + 2**-8 * (a.abs() + da)


def _worker(me: int, port: int, rows: int) -> None:
    """Run two launches of ``rows`` rows and check them against the
    reference."""
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=300),
    )
    try:
        device = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = Plan(
            grid=256,
            stages=moe_tail.stages(
                {"comb": 128, "unpool": 0, "unr": 0, "out": 0}, rows, False, WORLD
            ),
            regions=(
                ("route", 2 * TOP_K),
                ("hp", OWNED),
                ("rr", WORLD * TOP_K * POOLED // 2),
            )
            + moe_tail.regions(WORLD),
            rows=rows,
            chain=rows,
            external=("route", "hp", "rr"),
            world=WORLD,
            peers=("rr",) + moe_tail.PEERS,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        rank = me
        group.finish_prepare()
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        for launch in range(2):
            step = 20 + launch
            tag = launch_tag(step, 0)
            parts, w, hp, pen, w_post, post, alpha, beta, ing = _inputs(launch, rows)
            for row in range(rows):
                route = torch.cat(
                    [torch.zeros(TOP_K, dtype=torch.int32), w[row].view(torch.int32)]
                )
                fill(scratch, plan, "route", route.to(device), tag, row=row)
                hp_own = hp[row, own].contiguous().view(torch.int32)
                fill(scratch, plan, "hp", hp_own.to(device), tag, row=row)
                rr = parts[row].contiguous().view(torch.int32)
                fill(
                    scratch,
                    plan,
                    "rr",
                    rr.reshape(-1).to(device),
                    tag,
                    copy=step & 1,
                    row=row,
                )
            h_next = torch.empty(rows, HIDDEN, device=device)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
            moe_tail_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                group.bases,
                pen.to(device),
                w_post[own].contiguous().to(device),
                post.to(device),
                alpha[own].to(device),
                beta.to(device),
                ing.to(device),
                h_next,
                a_out,
                plan.key,
                rank,
                num_warps=dims.NUM_WARPS,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            dist.barrier()
            for row in range(rows):
                cmb_exact, cmb_bound = _reference(parts[row], w[row], pen)
                cmb = payloads(scratch, plan, "cmb", POOLED // 2, tag, row=row)
                cmb = cmb.view(torch.bfloat16).cpu()
                err = (cmb.double() - cmb_exact).abs()
                assert torch.all(err <= cmb_bound), float((err / cmb_bound).max())
                # h'' and a follow from the kernel's combined row, so that a
                # BF16 step there is not carried through the projection.
                h2, dh2, a, da = _downstream(
                    cmb, hp[row], w_post, post, alpha, beta, ing
                )
                # Every rank stores the whole residual row.
                err = (h_next[row].cpu().double() - h2).abs()
                assert torch.all(err <= dh2), float((err / dh2).max())
                err = (a_out[row].cpu().double() - a).abs()
                assert torch.all(err <= da), float((err / da).max())
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [1, 3, 8, 16])
def test_moe_tail_combines_projects_and_closes_the_layer(rows: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, rows), nprocs=WORLD, join=True)


@gluon.jit
def _unr_only_kernel(
    scratch,
    step,
    bases,
    post_gain,
    alpha,
    beta,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "unr")
    if active:
        moe_tail.unr_stage(mb, task, post_gain, alpha, beta, RANK, "unr")


@pytest.mark.parametrize("world", [4, 8])
def test_unr_publishes_all_four_ffn_sums_to_every_peer(world: int):
    """One-peer-per-wave sums put in unr_stage writes identical tagged p,
    ah, and all four block sums to every peer buffer across all rows at TP4 and TP8."""
    rows = 2
    owned = dims.owned_of(world)
    blocks = moe_tail.blocks_of(world)
    plan = Plan(
        grid=256,
        world=world,
        stages=(Stage("unr", blocks * rows, 0, reads=("up", "hp"), writes=("ffn",)),),
        regions=(("hp", owned),) + moe_tail.regions(world),
        rows=rows,
        chain=rows,
        peers=("ffn",),
        external=("up", "hp"),
    )
    scratches = [
        torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        for _ in range(world)
    ]
    bases = torch.tensor(
        [s.data_ptr() for s in scratches], dtype=torch.int64, device="cuda"
    )
    gen = torch.Generator().manual_seed(1100 + world)
    up = torch.randn(rows, int(moe_tail.UKS), owned, generator=gen).float().cuda()
    hp = torch.randn(rows, owned, generator=gen).float().cuda()
    post_gain = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    alpha = (0.5 + 0.1 * torch.randn(owned, generator=gen)).float().cuda()
    beta = (0.5 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    step = 3
    tag = launch_tag(step, 0)
    rank = 0
    for r in range(rows):
        fill(
            scratches[rank], plan, "up", up[r].reshape(-1).view(torch.int32), tag, row=r
        )
        fill(scratches[rank], plan, "hp", hp[r].view(torch.int32), tag, row=r)
    _unr_only_kernel[(plan.grid,)](
        scratches[rank],
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        bases,
        post_gain,
        alpha,
        beta,
        plan.key,
        rank,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    sums_at = int(moe_tail.SUMS_AT) + rank * blocks * int(moe_tail.SUMS)
    sums_n = blocks * int(moe_tail.SUMS)
    p_ref = up.cpu().sum(dim=1).to(torch.bfloat16).float()
    y_ref = p_ref * post_gain.cpu()[:owned]
    by_ref = beta.cpu()[:owned] * y_ref
    ah_ref = alpha.cpu() * hp.cpu()
    ffn_base = plan.offset("ffn") + (step & 1) * plan.peer_copy("ffn")

    def _tagged_slice(buf, r, offset, count):
        pairs = buf[
            ffn_base
            + r * plan.row_pairs
            + offset : ffn_base
            + r * plan.row_pairs
            + offset
            + count
        ].cpu()
        assert bool(((pairs >> 32) == tag).all())
        return pairs.to(torch.int32)

    ref_slices = {}
    for p in range(world):
        for r in range(rows):
            p_got = _tagged_slice(scratches[p], r, 0, owned // 2)
            ah_got = _tagged_slice(scratches[p], r, int(moe_tail.AH_AT), owned)
            s_got = _tagged_slice(scratches[p], r, sums_at, sums_n)
            if p == 0:
                ref_slices[r] = (p_got, ah_got, s_got)
                s_f32 = s_got.view(torch.float32).view(blocks, 4)
                for b in range(blocks):
                    sl = slice(b * 128, (b + 1) * 128)
                    want = torch.tensor(
                        [
                            (y_ref[r, sl] ** 2).sum(),
                            (by_ref[r, sl] ** 2).sum(),
                            (ah_ref[r, sl] * by_ref[r, sl]).sum(),
                            (ah_ref[r, sl] ** 2).sum(),
                        ],
                        dtype=torch.float32,
                    )
                    torch.testing.assert_close(s_f32[b], want, rtol=1e-5, atol=1e-5)
            else:
                assert torch.equal(p_got, ref_slices[r][0])
                assert torch.equal(ah_got, ref_slices[r][1])
                assert torch.equal(s_got, ref_slices[r][2])


@gluon.jit
def _unr_late_kernel(
    scratch,
    step,
    bases,
    post_gain,
    alpha,
    beta,
    up_src,
    hp_src,
    ticks,
    PLAN: gl.constexpr,
    UP_LATE: gl.constexpr,
):
    peers = mailbox.load_peers(bases, 0, gl.load(step) & 1, 8)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    pid = gl.program_id(0)
    task = pid % 8
    i = gl.arange(0, 256, gl.BlockedLayout([1], [32], [8], [0]))
    if pid < 8:
        mb.put("xin", task * 256 + i, i)
        moe_tail.unr_stage(mb, task, post_gain, alpha, beta, 0, "unr")
    else:
        mb.poll("xin", task * 256 + i)
        gl.barrier()
        start = trace.now()
        now = trace.now()
        while now - start < 2000:
            now = trace.now()
        if UP_LATE:
            j = gl.arange(0, 2048, gl.BlockedLayout([1], [32], [8], [0]))
            at = (j // 128) * 1024 + task * 128 + j % 128
            mb.put("up", at, gl.load(up_src + at).to(gl.int32, bitcast=True))
        else:
            h = task * 128 + i % 128
            mb.put(
                "hp", h, gl.load(hp_src + h).to(gl.int32, bitcast=True), mask=i < 128
            )
        gl.store(ticks + task * 256 + i, now - start + gl.zeros_like(i))


@pytest.mark.parametrize("late", ["up", "hp"])
def test_unr_handles_late_up_and_late_hp(late: str):
    """Publishing ah before polling up must stay exact whether up or hp arrives late."""
    world = 8
    owned = dims.owned_of(world)
    blocks = moe_tail.blocks_of(world)
    plan = Plan(
        grid=16,
        world=world,
        stages=(Stage("unr", blocks, 0, reads=("up", "hp"), writes=("ffn",)),),
        regions=(("xin", 2048), ("hp", owned)) + moe_tail.regions(world),
        rows=1,
        chain=1,
        peers=("ffn",),
        external=("xin", "up", "hp"),
    )
    gen = torch.Generator().manual_seed(17 if late == "up" else 19)
    scratches = [
        torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        for _ in range(world)
    ]
    bases = torch.tensor(
        [buf.data_ptr() for buf in scratches], dtype=torch.int64, device="cuda"
    )
    post_gain = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    alpha = (0.5 + 0.1 * torch.randn(owned, generator=gen)).float().cuda()
    beta = (0.5 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    up = torch.randn(int(moe_tail.UKS), owned, generator=gen).float().cuda()
    hp = torch.randn(owned, generator=gen).float().cuda()
    step = 3
    tag = launch_tag(step, 0)
    stale_tag = tag - 1
    # Seed the delayed input with a stale prior tag and corrupted payload;
    # seed the other input with the current tag and real payload.
    up_init = (up + 17.0) if late == "up" else up
    hp_init = (hp + 17.0) if late == "hp" else hp
    fill(
        scratches[0],
        plan,
        "up",
        up_init.reshape(-1).view(torch.int32),
        stale_tag if late == "up" else tag,
        row=0,
    )
    fill(
        scratches[0],
        plan,
        "hp",
        hp_init.view(torch.int32),
        stale_tag if late == "hp" else tag,
        row=0,
    )
    ticks = torch.zeros(2048, dtype=torch.int64, device="cuda")
    _unr_late_kernel[(plan.grid,)](
        scratches[0],
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        bases,
        post_gain,
        alpha,
        beta,
        up.reshape(-1),
        hp,
        ticks,
        plan.key,
        late == "up",
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    assert int(ticks.min().item()) >= 2000

    p_ref = up.cpu().sum(dim=0).to(torch.bfloat16).float()
    y_ref = p_ref * post_gain.cpu()[:owned]
    by_ref = beta.cpu()[:owned] * y_ref
    ah_ref = alpha.cpu() * hp.cpu()
    ffn_base = plan.offset("ffn") + (step & 1) * plan.peer_copy("ffn")
    sums_at = int(moe_tail.SUMS_AT)
    sums_n = blocks * int(moe_tail.SUMS)

    def _slice(buf, offset, count):
        pairs = buf[ffn_base + offset : ffn_base + offset + count].cpu()
        assert bool(((pairs >> 32) == tag).all())
        return pairs.to(torch.int32)

    p0 = _slice(scratches[0], 0, owned // 2)
    ah0 = _slice(scratches[0], int(moe_tail.AH_AT), owned)
    s0 = _slice(scratches[0], sums_at, sums_n)
    torch.testing.assert_close(
        p0.view(torch.bfloat16), p_ref.to(torch.bfloat16), rtol=0, atol=0
    )
    torch.testing.assert_close(ah0.view(torch.float32), ah_ref, rtol=0, atol=0)
    s_f32 = s0.view(torch.float32).view(blocks, 4)
    for b in range(blocks):
        sl = slice(b * 128, (b + 1) * 128)
        want = torch.tensor(
            [
                (y_ref[sl] ** 2).sum(),
                (by_ref[sl] ** 2).sum(),
                (ah_ref[sl] * by_ref[sl]).sum(),
                (ah_ref[sl] ** 2).sum(),
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(s_f32[b], want, rtol=1e-5, atol=1e-5)
    for peer in range(1, world):
        assert torch.equal(_slice(scratches[peer], 0, owned // 2), p0)
        assert torch.equal(_slice(scratches[peer], int(moe_tail.AH_AT), owned), ah0)
        assert torch.equal(_slice(scratches[peer], sums_at, sums_n), s0)


@gluon.jit
def _out_only_kernel(scratch, step, bases, gain, a, h, PLAN: gl.constexpr):
    peers = mailbox.load_peers(bases, 0, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    moe_tail.out_stage(mb, gl.program_id(0), gain, gain, gain, a, h, "out")


@pytest.mark.parametrize("world", [4, 8])
def test_out_keeps_block_order_across_waves(world: int):
    """Cancellation in the cross term distinguishes the two addition orders."""
    rows = 4
    tasks = int(moe_tail.OUT_TASKS) * rows
    plan = Plan(
        grid=tasks,
        world=world,
        stages=(Stage("out", tasks, 0, reads=("ffn",)),),
        regions=moe_tail.regions(world),
        rows=rows,
        chain=rows,
        peers=("ffn",),
        external=("ffn",),
    )
    step = 3
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    bases = torch.full((world,), scratch.data_ptr(), dtype=torch.int64, device="cuda")
    # Adding blocks 0 and 8 first preserves 128 + 128 in row 0. In row 1
    # each 128 rounds away. Rows 2 and 3 hold the corresponding exact totals.
    sums = torch.tensor([128.0, 64.0, 0.0, 32.0]).repeat(rows, 64, 1)
    sums[0, [0, 8, 1, 9], 2] = torch.tensor([2.0**34, -(2.0**34), 128.0, 128.0])
    sums[1, [0, 1, 8, 9], 2] = sums[0, [0, 8, 1, 9], 2]
    sums[2, 63, 2] = 256.0
    p = torch.ones(HIDDEN, dtype=torch.bfloat16).view(torch.int32)
    ah = torch.full((HIDDEN,), 0.5).view(torch.int32)
    for row in range(rows):
        payload = torch.cat((p, ah, sums[row].flatten().view(torch.int32)))
        fill(
            scratch,
            plan,
            "ffn",
            payload.cuda(),
            launch_tag(step, 0),
            row=row,
            copy=step & 1,
        )
    a = torch.full((rows, HIDDEN), torch.nan, device="cuda", dtype=torch.bfloat16)
    h = torch.full_like(a, torch.nan, dtype=torch.float32)
    _out_only_kernel[(tasks,)](
        scratch,
        torch.tensor([step], dtype=torch.int32, device="cuda"),
        bases,
        torch.ones(HIDDEN, device="cuda"),
        a,
        h,
        plan.key,
        num_warps=8,
        **extern_compile_options(),
    )
    assert torch.isfinite(a).all() and torch.isfinite(h).all()
    assert torch.equal(h, h[:1].expand_as(h))
    assert torch.equal(a[:2], a[2:])
    assert (a[0] < a[1]).all()
