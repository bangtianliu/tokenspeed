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

"""Muse Spark output projection and attention tail across the 4 ranks of a
gfx1250 TP4 group."""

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
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    attn_tail,
    dims,
)

WORLD, HIDDEN, Q, OWNED = 4, 8192, 2048, 2048
LAUNCHES = 2
ALL = tuple(range(WORLD))


@gluon.jit
def tail_kernel(
    scratch,
    step,
    bases,
    w,
    h,
    alpha,
    beta,
    pre_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        attn_tail.oproj_stage(mb, task, w, RANK, "oproj")
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        attn_tail.tail_stages(mb, task, h, alpha, beta, pre_gain, RANK)


def _plan(rows: int, ksplit: int) -> Plan:
    return Plan(
        grid=256,
        stages=attn_tail.stages({"oproj": 0, "tail": 64}, rows, ksplit),
        regions=(("z", Q // 2),) + attn_tail.regions(WORLD),
        rows=rows,
        chain=rows,
        external=("z",),
        world=WORLD,
        peers=attn_tail.PEERS,
    )


def _rank_inputs(rank: int, launch: int, rows: int, present):
    """``rank``'s attention output ``z`` and o_proj shard ``w``."""
    g = torch.Generator().manual_seed(100 * launch + rank)
    z = torch.randn(rows, Q, generator=g).to(torch.bfloat16)
    w = (torch.randn(HIDDEN, Q, generator=g) / Q**0.5).to(torch.bfloat16)
    return z, w


def _shared_inputs(launch: int, rows: int, present):
    """``h``, ``alpha``, ``beta`` and the pre-expert gain."""
    g = torch.Generator().manual_seed(9000 + launch)
    h = torch.randn(rows, HIDDEN, generator=g) * 3
    alpha = torch.rand(HIDDEN, generator=g) + 0.5
    beta = torch.rand(HIDDEN, generator=g) + 0.5
    pre_gain = (torch.randn(HIDDEN, generator=g) * 0.1 + 1.0).to(torch.bfloat16).float()
    return h, alpha, beta, pre_gain


def _reference_b(launch: int, rows: int, present):
    """The reduced, BF16-rounded ``o_proj`` output ``b``, and the sum of the
    ranks' partials' magnitudes, both ``[rows, 8192]``."""
    b = torch.zeros(rows, HIDDEN)
    spread = torch.zeros(rows, HIDDEN)
    for r in range(WORLD):
        z, w = _rank_inputs(r, launch, rows, present)
        part = (z.float() @ w.float().T).to(torch.bfloat16).float()
        b = b + part
        spread = spread + part.abs()
    return b.to(torch.bfloat16).float(), spread


def _rank_order_sum(red: torch.Tensor) -> torch.Tensor:
    """FP32 of the BF16-rounded sum, in rank order, of the 4 ranks' BF16
    partials of all columns (``red``'s int32 pairs, source-rank major)."""
    parts = red.view(torch.bfloat16).float().view(WORLD, HIDDEN)
    total = torch.zeros(HIDDEN)
    for p in range(WORLD):
        total = total + parts[p]
    return total.to(torch.bfloat16).float()


def _reference_tail(launch: int, b: torch.Tensor, present):
    """``(h', u)`` of ``b [rows, 8192]`` in FP64, and the size of each one's
    terms: ``|beta * b'| + |alpha * h|`` for h' (where the two cancel, FP32
    rounding is an absolute error at that size), carried through the norm
    for u."""
    h, alpha, beta, pre_gain = (
        x.double() for x in _shared_inputs(launch, b.shape[0], present)
    )
    b = b.double()
    inv = torch.rsqrt(b.pow(2).mean(-1, keepdim=True) + 1e-8)
    hp = beta * b * inv + alpha * h
    hp_size = (beta * b * inv).abs() + (alpha * h).abs()
    inv_hp = torch.rsqrt(hp.pow(2).mean(-1, keepdim=True) + 1e-5)
    return hp, hp * inv_hp * pre_gain, hp_size, hp_size * inv_hp * pre_gain.abs()


def _worker(me: int, port: int, rows: int, ksplit: int, present) -> None:
    """One process a rank of the TP4 group."""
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
        ctx = get_or_create_context(heap_size=256 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, device)
        plan = _plan(rows, ksplit)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        rank, model, bases = me, ALL, group.bases
        own = slice(rank * OWNED, (rank + 1) * OWNED)
        group.finish_prepare()
        # Each launch has new inputs and a new step (the peer regions'
        # copies alternate). z is this launch's input, filled by the host.
        for k in range(LAUNCHES):
            step = 7 + k
            z, w = _rank_inputs(rank, k, rows, model)
            h, alpha, beta, pre_gain = _shared_inputs(k, rows, model)
            for row in range(rows):
                fill(
                    scratch,
                    plan,
                    "z",
                    z[row].view(torch.int32).to(device),
                    launch_tag(step, 0),
                    row=row,
                )
            tail_kernel[(plan.grid,)](
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=device),
                bases,
                w.to(device),
                h.contiguous().to(device),
                alpha.to(device),
                beta.to(device),
                pre_gain.to(device),
                plan.key,
                rank,
                num_warps=dims.NUM_WARPS,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            tag = launch_tag(step, 0)
            # b, the reduced, BF16-rounded o_proj columns, all of them on
            # every rank: the 4 ranks' BF16 partials this rank received,
            # summed in rank order as tail1 (and the router) sum them. A rank's BF16 partial can be one step
            # (2^-7 of its size) off the reference's, as its FP32 sums run in
            # another order; the sum's own rounding adds one more step.
            b = torch.stack(
                [
                    _rank_order_sum(
                        payloads(
                            scratch,
                            plan,
                            "red",
                            WORLD * HIDDEN // 2,
                            tag,
                            row=row,
                            copy=step & 1,
                        ).cpu()
                    )
                    for row in range(rows)
                ]
            )
            want_b, spread = _reference_b(k, rows, model)
            err = (b - want_b).abs()
            bound = 2**-7 * (spread + want_b.abs())
            assert torch.all(err <= bound), float((err / bound).max())
            # h' and u follow from the kernel's b: the residual gate can
            # cancel, and would amplify b's rounding steps. h' is FP32: a few
            # FP32 roundings and the norm's reordered sum, well within 2^-16
            # of its terms' size.
            want_hp, want_u, hp_size, u_size = _reference_tail(k, b, model)
            for row in range(rows):
                hp = payloads(scratch, plan, "hp", OWNED, tag, row=row)
                err = (hp.view(torch.float32).cpu().double() - want_hp[row, own]).abs()
                assert torch.all(err <= 2**-16 * hp_size[row, own]), float(err.max())
                # Every rank holds the whole BF16 MoE input, as tagged pairs.
                xin = payloads(scratch, plan, "xin", HIDDEN // 2, tag, row=row)
                # u rounds once to BF16 from h''s FP32 error: one step.
                err = (xin.view(torch.bfloat16).cpu().double() - want_u[row]).abs()
                bound = 2**-7 * want_u[row].abs() + 2**-16 * u_size[row]
                assert torch.all(err <= bound), float((err / bound).max())
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ksplit", [1, 2, 4])
@pytest.mark.parametrize("rows", [1, 3, 8, 16])
def test_attention_tail_reduces_and_normalizes_on_every_rank(rows: int, ksplit: int):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, rows, ksplit, None), nprocs=WORLD, join=True)


@gluon.jit
def _tail_only_kernel(
    scratch,
    step,
    bases,
    h,
    alpha,
    beta,
    pre_gain,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
):
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None, peers)
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        attn_tail.tail_stages(mb, task, h, alpha, beta, pre_gain, RANK)


@pytest.mark.parametrize("rows", [8, 16])
def test_tail1_packed_ss1_matches_reference(rows: int):
    """Packing tail1's four scalar reductions into one cross-wave exchange
    matches the four partial sums per task and leaves unused R=16 ss1 slots zero."""
    world = 8
    tt = attn_tail.tail_tasks(rows)
    tc = HIDDEN // tt
    plan = Plan(
        grid=256,
        world=world,
        stages=(
            Stage("tail1", tt * rows, 0, reads=("red",), writes=("ss1",)),
            Stage("tail2", tt * rows, 0, reads=("ss1",), writes=("hp", "xin")),
        ),
        regions=attn_tail.regions(world),
        rows=rows,
        chain=rows,
        peers=("red",),
        external=("red",),
    )
    gen = torch.Generator().manual_seed(900 + rows)
    red = torch.randn(rows, world, HIDDEN, generator=gen, dtype=torch.bfloat16)
    h = torch.randn(rows, HIDDEN, generator=gen).float().cuda()
    alpha = (0.5 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    beta = (0.5 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    pre_gain = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen)).float().cuda()
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    bases = torch.full((world,), scratch.data_ptr(), dtype=torch.int64, device="cuda")
    step = 3
    tag = launch_tag(step, 0)
    for r in range(rows):
        fill(
            scratch,
            plan,
            "red",
            red[r].reshape(-1).view(torch.int32).cuda(),
            tag,
            row=r,
            copy=step & 1,
        )
    _tail_only_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        bases,
        h,
        alpha,
        beta,
        pre_gain,
        plan.key,
        0,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    written = tt * int(attn_tail.SUMS)
    b_ref = red.float().sum(dim=1).to(torch.bfloat16).float()
    ah_ref = alpha.cpu() * h.cpu()
    bb_ref = beta.cpu() * b_ref
    for r in range(rows):
        ss1 = (
            payloads(scratch, plan, "ss1", written, tag, row=r)
            .view(torch.float32)
            .cpu()
            .view(tt, 4)
        )
        for t in range(tt):
            sl = slice(t * tc, (t + 1) * tc)
            want = torch.tensor(
                [
                    (b_ref[r, sl] ** 2).sum(),
                    (bb_ref[r, sl] ** 2).sum(),
                    (ah_ref[r, sl] * bb_ref[r, sl]).sum(),
                    (ah_ref[r, sl] ** 2).sum(),
                ],
                dtype=torch.float32,
            )
            torch.testing.assert_close(ss1[t], want, rtol=1e-5, atol=1e-5)
        if written < dict(plan.regions)["ss1"]:
            tail_start = plan.offset("ss1") + r * plan.row_pairs + written
            tail_end = (
                plan.offset("ss1") + r * plan.row_pairs + dict(plan.regions)["ss1"]
            )
            assert not scratch[tail_start:tail_end].any()


@gluon.jit
def _publish_red(
    scratch, bases, tag_ptr, PLAN: gl.constexpr, RANK: gl.constexpr, PARTS: gl.constexpr
):
    tag = gl.load(tag_ptr)
    peers = mailbox.load_peers(bases, RANK, tag & 1, schedule.world(PLAN))
    mb = mailbox.Mailbox(scratch, tag, PLAN, None, peers)
    if PARTS == 1:
        layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [8, 1], [1, 0])
        r = gl.arange(0, 16, gl.SliceLayout(1, layout))[:, None]
        c = gl.arange(0, 128, gl.SliceLayout(0, layout))[None, :]
        at = mb.row_offset(gl.minimum(r, schedule.rows(PLAN) - 1)) + 128 + c
        out = mb.poll("op", at).to(gl.float32, bitcast=True)
        attn_tail._put_red(mb, out, 1, RANK)
    else:
        attn_tail._reduce_part(mb, 128, PARTS, RANK)


# TP8 puts in the striped remote-first order, TP4 in rank order.
@pytest.mark.parametrize("world, rank", [(8, 5), (4, 2)])
@pytest.mark.parametrize("rows", [2, 3, 7, 8, 9])
@pytest.mark.parametrize("parts", [1, 2, 4])
def test_projection_pairs_on_all_peers(rows: int, parts: int, world: int, rank: int):
    """Check round-to-nearest ties, both lanes of a pair and the entire peer buffers."""
    tag = 197
    plan = Plan(
        grid=256,
        world=world,
        stages=(Stage("publish", 1, 0, reads=("op",), writes=("red",)),),
        regions=attn_tail.regions(world),
        rows=rows,
        chain=rows,
        peers=("red",),
        external=("op",),
    )
    width = 128 // parts
    g = torch.Generator().manual_seed(154)
    partials = torch.randn(rows, parts, HIDDEN, generator=g)
    if parts > 1:
        # Adding 3/4 of an FP32 ulp lands on the BF16 midpoint after
        # rounding to FP32. A direct conversion of the exact sum differs.
        partials[:, :, 128:132] = 0
        edge = torch.tensor([0x3F817FFF, 0x3F807FFF], dtype=torch.int32).view(
            torch.float32
        )
        partials[:, 0, 128:132] = torch.cat((edge, -edge))
        partials[:, -1, 128:132] = torch.tensor([1, 1, -1, -1]) * (0.75 * 2**-23)
    total = partials[:, 0].clone()
    for part in range(1, parts):
        total += partials[:, part]
    pairs = (
        total[:, 128 : 128 + width].to(torch.bfloat16).contiguous().view(torch.int32)
    )
    buffers = torch.full((world, plan.scratch_pairs), -1, dtype=torch.int64)
    for row in range(rows):
        fill(buffers[rank], plan, "op", partials[row], tag, row=row)
    actual = buffers.cuda()
    bases = torch.tensor(
        [buf.data_ptr() for buf in actual], dtype=torch.int64, device="cuda"
    )
    _publish_red[(1,)](
        actual[rank],
        bases,
        torch.tensor([tag], dtype=torch.int32, device="cuda"),
        plan.key,
        rank,
        parts,
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    offset = plan.offset("red") + plan.peer_copy("red") + (rank * HIDDEN + 128) // 2
    for row in range(rows):
        start = offset + row * plan.row_pairs
        buffers[:, start : start + width // 2] = (tag << 32) | (
            pairs[row].long() & 0xFFFFFFFF
        )
    assert torch.equal(actual.cpu(), buffers)
