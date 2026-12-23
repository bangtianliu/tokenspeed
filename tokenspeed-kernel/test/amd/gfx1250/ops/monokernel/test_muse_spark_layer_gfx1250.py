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

"""A whole Muse Spark decode layer as one persistent launch per gfx1250 TP4
rank, against a torch reference of the layer; and one rank of a TP8 group
on one GPU, the other ranks' puts published from the host.

Each stage's own test bounds its numerics tightly; this test checks the
composition: every hand-off between stages, the placement and the peer
copies across two launches (both kinds of layer). Its tolerances are
therefore relative RMS errors of a few BF16 steps on the layer's outputs
(each compared with the reference computed from the kernel's own values
upstream of a discontinuous step: the MXFP4 quantization and the top-8
pick)."""

from __future__ import annotations

import socket
from datetime import timedelta

import muse_spark_reference as ref
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.numerics.torch.moe import torch_grouped_sigmoid_topk
from tokenspeed_kernel.numerics.torch.residual import torch_post_norm_residual_pre_norm
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from monokernel_testing import payloads  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import launch_tag  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.weight_preprocess import (  # noqa: E402
    _swizzle_mxfp4,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import icache  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import (  # noqa: E402
    attention,
    dims,
    layer,
    moe_tail,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.launch import (  # noqa: E402
    check_asm_registers,
    check_instruction_prefetch,
    check_no_spills,
    check_occupancy,
    check_wmma_results_settled,
    proj_words,
)
from tokenspeed_kernel_amd.ops.gfx1250.tdm_checks import (  # noqa: E402
    check_tdm_read_barriers,
)

# The TP4 group of the 4-GPU test; the one-GPU test emulates a rank of
# either group (dims gives each group's shards).
WORLD, HIDDEN, POOLED, OWNED = 4, 8192, 4096, 2048
HEAD, KV_HEADS, GROUP, PAGE = 64, 4, 8, 64
EXPERTS, TOP_K = 16, 8  # the bias routes to these 16 only


def _gain(g, n):
    return (1.0 + 0.1 * torch.randn(n, generator=g)).to(torch.bfloat16).float()


def _shared(launch: int, length: int, rows: int) -> dict:
    """Inputs every rank shares; row ``t`` at position ``length - 1 + t``."""
    g = torch.Generator().manual_seed(40 + launch)
    pages = (length + rows - 1 + PAGE - 1) // PAGE
    bias = torch.randn(256, generator=g) * 0.1
    bias[EXPERTS:] = -1e4
    return dict(
        a_in=torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16),
        h=torch.randn(rows, HIDDEN, generator=g) * 2,
        alpha1=torch.rand(HIDDEN, generator=g) + 0.5,
        beta1=torch.rand(HIDDEN, generator=g) + 0.5,
        alpha2=torch.rand(HIDDEN, generator=g) + 0.5,
        beta2=torch.rand(HIDDEN, generator=g) + 0.5,
        pre_gain=_gain(g, HIDDEN),
        pre_exp_gain=_gain(g, POOLED),
        pen_gain=_gain(g, POOLED),
        post_gain=_gain(g, HIDDEN),
        in_gain=_gain(g, HIDDEN),
        router=torch.randn(256, HIDDEN, generator=g) / HIDDEN**0.5,
        bias=bias,
        table=(torch.randperm(pages + 3, generator=g)[:pages] + 1).to(torch.int32),
        pages=pages + 4,
    )


def _rank_weights(rank: int, pages: int, kv_dtype: torch.dtype, world: int) -> dict:
    """Rank ``rank``'s shards of a group of ``world``."""
    g = torch.Generator().manual_seed(1000 + rank)
    q, kv = dims.q_of(world), dims.kv_heads_of(world)

    def bf(*shape, k):
        return (torch.randn(*shape, generator=g) / k**0.5).to(torch.bfloat16)

    return dict(
        w_qkvg=bf(dims.qkvg_of(world), HIDDEN, k=HIDDEN),
        w_o=bf(HIDDEN, q, k=q),
        w_pool=bf(dims.pool_rows_of(world), HIDDEN, k=HIDDEN),
        w_post=bf(dims.owned_of(world), POOLED, k=POOLED),
        k_cache=torch.randn(pages * PAGE, kv, HEAD, generator=g).to(kv_dtype),
        v_cache=torch.randn(pages * PAGE, kv, HEAD, generator=g).to(kv_dtype),
    )


def _raw_experts(rank: int, world: int):
    """Rank ``rank``'s raw MXFP4 expert shards of a group of ``world``."""
    g = torch.Generator().manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g)
    INTER = dims.inter_of(world)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, POOLED // 2), **kw)
    s13 = torch.randint(122, 127, (EXPERTS, 2 * INTER, POOLED // 32), **kw)
    w2 = torch.randint(0, 256, (EXPERTS, POOLED, INTER // 2), **kw)
    s2 = torch.randint(118, 123, (EXPERTS, POOLED, INTER // 32), **kw)
    return w13, s13, w2, s2


def _bf16_experts(rank: int, world: int):
    """Rank ``rank``'s BF16 expert shards of a group of ``world``, as the
    regular BF16 MoE holds them: w13 ``[E, 2 inter, 4096]`` (gate rows, then
    up rows) and w2 ``[E, 4096, inter]``."""
    g = torch.Generator().manual_seed(700 + rank)
    INTER = dims.inter_of(world)
    w13 = torch.randn(EXPERTS, 2 * INTER, POOLED, generator=g) / 32
    w2 = torch.randn(EXPERTS, POOLED, INTER, generator=g) / 16
    return w13.to(torch.bfloat16), w2.to(torch.bfloat16)


def _bf16_expert_partials(experts, pooled, gain, ids) -> torch.Tensor:
    """A rank's BF16 route partials ``[rows, 8, 4096]`` of BF16 ``experts``
    (:func:`_bf16_experts`), in FP32 from the pre-expert norm's BF16 rows:
    ``silu(gate) * up`` rounded to BF16, then its down projection."""
    x = pooled.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * gain.to(x.device)
    x = x.to(torch.bfloat16).float()
    w13, w2 = (t.to(x.device) for t in experts)
    inter = w2.shape[2]
    out = torch.empty(ids.shape[0], TOP_K, POOLED, device=x.device)
    for e in ids.unique().tolist():
        for row, k in (ids == e).nonzero().tolist():
            acc = w13[e].float() @ x[row]
            gate, up = acc[:inter], acc[inter:]
            h = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
            out[row, k] = w2[e].float() @ h
    return out.to(torch.bfloat16)


def _z(qkvg, k_cache, v_cache, table, length, window, cs, world):
    """One rank's BF16 attention output ``z [rows, q_of(world)]`` with the
    regular path's roundings (the attention output and z). The launch's own
    k and v round to the cache's dtype, as the kernel writes and reads them."""
    HEADS, KV_HEADS = dims.q_heads_of(world), dims.kv_heads_of(world)
    K_ROW, V_ROW = dims.k_row_of(world), dims.v_row_of(world)
    GATE_ROW = dims.gate_row_of(world)
    rope = window != 0
    rows = qkvg.shape[0]
    L0 = length - 1
    k = torch.stack(
        [
            ref.norm_rope(
                qkvg[t, K_ROW:V_ROW].view(KV_HEADS, HEAD),
                1.0,
                cs[t],
                rope,
                k_cache.dtype,
            )
            for t in range(rows)
        ]
    )
    v = qkvg[:, V_ROW:GATE_ROW].view(rows, KV_HEADS, HEAD).to(v_cache.dtype)
    first = max(0, L0 - window + 1) if window else 0
    cached = torch.arange(first, L0)
    slots = table[cached // PAGE].long() * PAGE + cached % PAGE
    keys, values = k_cache[slots].float(), v_cache[slots].float()
    z = torch.empty(rows, HEADS, HEAD)
    for t in range(rows):
        q = ref.norm_rope(
            qkvg[t, :K_ROW].view(HEADS, HEAD), 5.473006248474121, cs[t], rope,
            torch.bfloat16,
        )  # fmt: skip
        gate = torch.sigmoid(qkvg[t, GATE_ROW:].view(HEADS, HEAD).double())
        seen = max(0, L0 + t - window + 1 - first) if window else 0
        for kv in range(KV_HEADS):
            heads = slice(kv * GROUP, (kv + 1) * GROUP)
            a, _ = ref.verify_attention(
                q[heads], q[heads], keys[seen:, kv], values[seen:, kv],
                k[: t + 1, kv].float(), v[: t + 1, kv].float(), HEAD**-0.5,
            )  # fmt: skip
            a = a.to(torch.bfloat16).double()
            inv = torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5)
            z[t, heads] = (a * inv * gate[heads]).float()
    return z.reshape(rows, -1).to(torch.bfloat16)


def _boundary(sh, which, stream, branch, post_gain, pre_gain):
    """``alpha stream + beta norm(branch * post_gain)``, then its norm times
    ``pre_gain`` (the shared reference): (stream, pre FP64, pre BF16)."""
    return torch_post_norm_residual_pre_norm(
        stream=stream, branch=branch, post_weight=post_gain, post_eps=1e-8,
        post_weight_offset=0.0, alpha=sh["alpha" + which], beta=sh["beta" + which],
        pre_weight=pre_gain, pre_eps=1e-5, pre_weight_offset=0.0, enable_pdl=False,
        branch_sentinel=None, branch_ranks=1,
    )  # fmt: skip


# Columns whose residual output is planted on a BF16 halfway point (the
# tapped launches): spread over every rank's owned columns and out task.
PLANTED = torch.arange(0, HIDDEN, 16)


def _planted(sh: dict) -> dict:
    """``sh`` with the residual output ``h''`` of the :data:`PLANTED`
    columns stored on BF16 halfway points, the exact ``h''`` just past them.

    There ``alpha = 1`` and ``beta1 = 0`` keep ``h' = h`` exact, and ``h``
    gets low bits ``0x8000``. ``beta2 = 2^-40`` keeps ``beta2 y inv`` below
    half an FP32 step of ``h``, so the stored ``h'' = fma(beta2, y inv, h)``
    is ``h``, while the exact result lies past it on the side of ``y``'s
    sign. A BF16 conversion fused into that FMA rounds the exact result once
    and so goes the way of ``y``, the BF16 of the stored value goes to even:
    about half of the columns tell the two apart."""
    planted = dict(sh)
    for name, value in (("alpha1", 1.0), ("beta1", 0.0), ("alpha2", 1.0)):
        planted[name] = sh[name].clone()
        planted[name][PLANTED] = value
    planted["beta2"] = sh["beta2"].clone()
    planted["beta2"][PLANTED] = 2.0**-40
    # |h| >= 1: half an FP32 step of h (>= 2^-24) dwarfs |beta2 y inv|
    # (<= 2^-40 sqrt(8192)).
    h = sh["h"].clone()
    h[:, PLANTED] = torch.copysign(1 + h[:, PLANTED].abs(), h[:, PLANTED])
    bits = h.view(torch.int32)
    bits[:, PLANTED] = (bits[:, PLANTED] & ~0xFFFF) | 0x8000
    planted["h"] = h
    return planted


# Columns whose next-layer input a_out the tapped-and-untapped launches
# plant on BF16 halfway points: a pair's low and high value, in every out
# task and every rank's owned columns.
HALFWAY_LO, HALFWAY_HI = torch.arange(8, HIDDEN, 32), torch.arange(25, HIDDEN, 32)
HALFWAY = torch.cat([HALFWAY_LO, HALFWAY_HI]).sort().values


def _halfway_products(sh: dict, rows: int) -> tuple[dict, torch.Tensor]:
    """``sh`` with the FP32 product ``h'' inv2 in_gain`` of the
    :data:`HALFWAY` columns on BF16 halfway points, and the exact product
    of each (FP64, ``[rows, columns]``) on the side away from the even BF16.

    ``alpha = 1`` and ``beta = 0`` everywhere keep ``h'' = h' = h`` exact.
    The other columns of ``h`` are +-16, and 64 of them +-48, so the sum of
    squares is exactly ``2^21`` in any order, and the halfway columns are so
    small (``|h| < 2^-14``) that their squares vanish in it: ``inv2 =
    rsqrt(2^21 / 8192 + 1e-5) = 1/16`` (the epsilon is below half an FP32
    step of 256), so ``q = h'' inv2 = h / 16`` exactly. Each halfway column
    then gets a ``q`` and a BF16 ``in_gain`` whose FP32 product ``F`` has
    low bits ``0x8000`` and whose exact product (24 by 8 bits, exact in
    FP64) is not ``F``: rounding ``F`` goes to even, a conversion fused into
    the multiply rounds the exact product once and goes the other way."""
    g = torch.Generator().manual_seed(77)
    planted = dict(sh)
    for name in ("alpha1", "alpha2"):
        planted[name] = torch.ones(HIDDEN)
    for name in ("beta1", "beta2"):
        planted[name] = torch.zeros(HIDDEN)
    h = 16 * (torch.randint(0, 2, (rows, HIDDEN), generator=g) * 2 - 1).float()
    h[:, ::128] *= 3
    n = HALFWAY.numel()
    in_gain = sh["in_gain"].clone()
    in_gain[HALFWAY] = 1 + torch.randint(1, 128, (n,), generator=g) / 128
    gain = in_gain[HALFWAY].double()
    exact = torch.zeros(rows, n, dtype=torch.float64)
    for r in range(rows):
        q_row = torch.zeros(n, dtype=torch.float32)
        found = torch.zeros(n, dtype=torch.bool)
        while not bool(found.all()):
            # A target F in [2^-20, 2^-19), low bits 0x8000.
            mantissa = torch.randint(0, 1 << 7, (n,), generator=g) << 16
            f_bits = 0x35800000 | mantissa | 0x8000
            f = f_bits.to(torch.int32).view(torch.float32)
            q0 = (f.double() / gain).float().view(torch.int32)
            for off in range(-3, 4):
                q = (q0 + off).view(torch.float32)
                e = q.double() * gain
                odd = ((f_bits >> 16) & 1) == 1
                # Away from even: below F when F's BF16 truncation is odd.
                ok = (e.float() == f) & (e != f.double()) & ((e < f.double()) == odd)
                take = ok & ~found
                q_row[take] = q[take]
                exact[r, take] = e[take]
                found |= take
        sign = torch.randint(0, 2, (n,), generator=g) * 2 - 1
        h[r, HALFWAY] = 16 * q_row * sign
        exact[r] *= sign
    planted["h"] = h
    planted["in_gain"] = in_gain
    return planted, exact


# The router's input u carries the kernel's rounding: the test bounds the
# residual hp it is normed from at 2^-8 relative RMS; 2^-7 leaves room for
# the norm's per-column gains.
ROUTE_U_REL_ERR = 2.0**-7
# The router's logit scale (1 / sqrt(32)).
ROUTER_SCALE = 0.17677669529663687
# Picks of a launch (rows x top-k) that may differ from the reference on a
# near-tie: more points at a routing bug, not rounding.
ROUTE_MAX_SUBSTITUTIONS = 2


def _assert_routes_match(ids, route_w, u, router, logits, bias, logit_scale):
    """The kernel's expert picks ``ids`` and weights ``route_w`` against the
    reference router on ``u``, up to ties: an expert the kernel picked in
    place of a reference pick must score within the two experts' rounding
    bounds of it. A logit moves by at most ``ROUTE_U_REL_ERR |u| |router_e|
    logit_scale`` (Cauchy-Schwarz), a sigmoid score by a quarter of that. The
    weights are checked against the reference's for the kernel's picks.
    Rows without such a near-tie must pick exactly the reference's experts,
    and a launch may substitute at most ``ROUTE_MAX_SUBSTITUTIONS`` picks.
    Returns the (kernel pick, reference pick) pairs it accepted (row, kernel
    pick, reference pick, score gap, bound)."""
    want_ids, _ = torch_grouped_sigmoid_topk(logits, bias, 8, 1, 1, 1.0)
    want_ids = want_ids.long()
    scores = torch.sigmoid(logits.float())
    biased = scores + bias.float()
    bound = (
        ROUTE_U_REL_ERR
        * u.double().norm(dim=1, keepdim=True)
        * router.double().norm(dim=1)[None, :]
        * logit_scale
        / 4
    ).float()
    substitutions = []
    for t in range(ids.shape[0]):
        got, want = set(ids[t].tolist()), set(want_ids[t].tolist())
        assert len(got) == ids.shape[1], (t, ids[t])
        # Every kernel-only pick against every reference-only pick: each
        # pair must be a near-tie, whichever replaced which.
        for g in sorted(got - want):
            for w in sorted(want - got):
                gap = float(biased[t, w] - biased[t, g])
                limit = float(bound[t, w] + bound[t, g])
                assert gap <= limit, (t, g, w, gap, limit)
                substitutions.append((t, g, w, round(gap, 9), round(limit, 9)))
    picks = sum(
        len(set(ids[t].tolist()) - set(want_ids[t].tolist()))
        for t in range(ids.shape[0])
    )
    assert picks <= ROUTE_MAX_SUBSTITUTIONS, (picks, substitutions)
    if picks:
        print(f"routing: {picks} near-tie substitutions {substitutions}")
    weights = scores.gather(1, ids)
    want_w = weights / weights.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(route_w, want_w, rtol=2**-10, atol=0)
    return substitutions


def _rel_rms(got, want):
    got, want = got.double(), want.double()
    return float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())


def _launch_ops(sh, w, rank, world, length, rows, dev):
    """The launch's ``attn_ops`` and ``moe_ops`` (the kernel's order) from
    the shared inputs ``sh`` and the rank's weights ``w``, and the RoPE
    rows. ``moe_ops`` ends with the output
    rows ``h_next`` and ``a_out``."""
    width = dims.owned_of(world)
    own = slice(rank * width, (rank + 1) * width)
    pool = w["w_pool"]
    if world == 8:
        twin = _rank_weights(rank ^ 4, 0, torch.bfloat16, world)
        pool = torch.cat((pool, twin["w_pool"]))
    if pool.shape != (dims.pool_rows_local_of(world), HIDDEN):
        raise ValueError(f"wrong TP{world} pool shape {tuple(pool.shape)}")
    end = length + rows - 1
    cs = ref.rope_rows(0, end + 1)
    positions = torch.arange(length - 1, end)
    slots = sh["table"][positions // PAGE].long() * PAGE + positions % PAGE
    attn_ops = (
        w["w_qkvg"].to(dev),
        sh["a_in"].to(dev),
        (positions + 1).to(torch.int32).to(dev),
        slots.to(torch.int32).to(dev),
        sh["table"][None].to(dev),
        w["k_cache"].to(dev),
        w["v_cache"].to(dev),
        cs.to(dev),
        w["w_o"].to(dev),
        sh["h"].contiguous().to(dev),
        sh["alpha1"].to(dev),
        sh["beta1"].to(dev),
        sh["pre_gain"].to(dev),
    )
    moe_ops = (
        sh["router"][:, own].contiguous().to(dev),
        sh["bias"].to(dev),
        pool.to(dev),
        sh["pre_exp_gain"].to(dev),
        sh["pen_gain"].to(dev),
        w["w_post"].to(dev),
        sh["post_gain"].to(dev),
        sh["alpha2"][own].to(dev),
        sh["beta2"].to(dev),
        sh["in_gain"].to(dev),
        torch.empty(rows, HIDDEN, device=dev),
        torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev),
    )
    return attn_ops, moe_ops, cs


@pytest.mark.parametrize("world,rank", [(4, 3), (8, 0), (8, 7)])
def test_pool_operands(world, rank):
    sh = _shared(0, 1, 1)
    w = _rank_weights(rank, sh["pages"], torch.bfloat16, world)
    _, moe, _ = _launch_ops(sh, w, rank, world, 1, 1, "cpu")
    shards = [rank] if world == 4 else [rank, rank ^ 4]
    for part, src in zip(moe[2].chunk(len(shards)), shards, strict=True):
        assert torch.equal(part, _rank_weights(src, 0, torch.bfloat16, world)["w_pool"])
    assert torch.equal(moe[0], sh["router"].chunk(world, dim=1)[rank])
    assert torch.equal(moe[5], w["w_post"])
    assert torch.equal(moe[7], sh["alpha2"].chunk(world)[rank])
    with pytest.raises(ValueError, match="pool shape"):
        _launch_ops(sh, {**w, "w_pool": w["w_pool"][:-1]}, rank, world, 1, 1, "cpu")


def _worker(
    me: int,
    port: int,
    full: bool,
    rows: int,
    length: int,
    hand: bool,
    fp8: bool,
    tap: bool,
    experts_bf16: bool,
) -> None:
    """Two launches, or with ``hand`` three: each but the last ends with the
    next one's q | k | v projection (proj_out), and each but the first
    starts from it (proj_in), its input rows then the previous launch's
    output rows. ``fp8``: an FP8 e4m3 KV cache, else BF16. ``tap``: each
    launch also stores a draft's tap (slot 1 of 3), of residual outputs
    planted on BF16 halfway points (:func:`_planted`). ``experts_bf16``: the
    layers' routed experts are BF16 (the first and last layers'), else
    MXFP4."""
    kv = torch.float8_e4m3fn if fp8 else torch.bfloat16
    launches = 3 if hand else 2
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, dev)
        plans = [
            layer.layer_plan(
                world=WORLD,
                full=full,
                experts_bf16=experts_bf16,
                rows=rows,
                chain=rows,
                proj_in=hand and launch > 0,
                # Up to 8 rows the gate's first halves hand off too
                # (gnext/gatec), on either kind of layer.
                proj_out=hand and launch < launches - 1,
            )
            for launch in range(launches)
        ]
        scratch = ctx.zeros((max(p.scratch_pairs for p in plans),), dtype=torch.int64)
        projs = [
            torch.zeros(rows, proj_words(WORLD), dtype=torch.int32, device=dev)
            for _ in range(2)
        ]
        prev_a_out = None
        group.finish_prepare()
        owned = dims.owned_of(WORLD)
        window = 0 if full else layer.WINDOW
        if experts_bf16:
            w13, w2 = (t.to(dev) for t in _bf16_experts(me, WORLD))
            expert_ops = (w13, w2, w13.stride(0), w2.stride(0))
        else:
            w13, s13 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me, WORLD)[:2]))
            w2, s2 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me, WORLD)[2:]))
            expert_ops = (
                w13, s13, w2, s2,
                w13.stride(0), w13.stride(2), s13.stride(0), s13.stride(2),
                w2.stride(0), w2.stride(2), s2.stride(0), s2.stride(2),
            )  # fmt: skip
        for launch in range(launches):
            plan = plans[launch]
            sh = _shared(launch, length, rows)
            if tap:
                sh = _planted(sh)
            if hand and launch > 0:
                # The projection that launch 0 handed on is of its output.
                sh["a_in"] = prev_a_out.cpu()
            next_pages = _shared(launch + 1, length, rows)["pages"]
            w_next = (
                _rank_weights(me, next_pages, kv, WORLD)["w_qkvg"].to(dev)
                if hand and launch < launches - 1
                else None
            )
            w = _rank_weights(me, sh["pages"], kv, WORLD)
            attn_ops, moe_ops, cs = _launch_ops(sh, w, me, WORLD, length, rows, dev)
            h_next, a_out = moe_ops[-2:]
            # Not layer 1: Triton specializes an integer argument of 1 as a
            # constant, a build that serving launches for one layer only.
            step, layer_index = 3, 2 + launch
            args = (
                scratch,
                torch.full((1,), step, dtype=torch.int32, device=dev),
                layer_index,
                group.bases,
                attn_ops,
                sh["table"].numel(),
                moe_ops,
                expert_ops,
                projs[(launch - 1) % 2] if hand and launch > 0 else None,
                projs[launch % 2] if hand and launch < launches - 1 else None,
                w_next,
                plan.key,
                me,
                window,
                not full,
            )
            options = dict(num_warps=dims.NUM_WARPS, **extern_compile_options())
            # The taps of every row, with a sentinel the launch must not touch
            # outside its slot.
            taps = torch.full(
                (rows, 3, HIDDEN), 0x7F7F, dtype=torch.int16, device=dev
            ).view(torch.bfloat16)
            if tap:
                options |= dict(tap=taps[:, 1], tap_row=taps.stride(0))
            # The serving launcher refuses a build that spills or passes VGPRs
            # past v255 to inline asm (either miscompiles, and the launch
            # traps): check before launching, as it does.
            kernel = layer.gluon_muse_spark_layer_gfx1250.warmup(
                *args, grid=(plan.grid,), **options
            )
            try:
                check_no_spills(kernel.asm["amdgcn"])
                check_asm_registers(kernel.asm["amdgcn"])
                check_wmma_results_settled(kernel.asm["amdgcn"])
                check_tdm_read_barriers(
                    kernel.asm["amdgcn"],
                    num_warps=dims.NUM_WARPS,
                    private_gemv_weights=True,
                )
                check_instruction_prefetch(kernel.asm["amdgcn"])
                refused = ""
            except RuntimeError as e:
                refused = f"launch {launch} of {launches}: {e}"
            # Every rank refuses together: a lone launch would wait on its
            # peers until it traps.
            refusals = [None] * WORLD
            dist.all_gather_object(refusals, refused)
            assert not any(refusals), refusals
            layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](*args, **options)
            torch.cuda.synchronize()
            dist.barrier()
            tag = launch_tag(step, layer_index)
            copy = layer_index & 1

            # The kernel's pooled rows, h' and routes (every rank's copy is
            # the same: rank 0 checks).
            pooled = torch.stack(
                [
                    payloads(scratch, plan, "cg", POOLED // 2, tag, row=r, copy=copy)
                    .view(torch.bfloat16)
                    .cpu()
                    for r in range(rows)
                ]
            )
            if WORLD == 8:
                # Both nodes independently compute each shard. Compare BF16
                # pairs as words so the sign of zero also has to match.
                words = pooled.view(torch.int32)
                shard = words.chunk(WORLD, dim=1)[me].contiguous()
                shards = [torch.empty_like(shard) for _ in range(WORLD)]
                dist.all_gather(shards, shard)
                assert torch.equal(words, torch.cat(shards, dim=1))
            hp_own = torch.stack(
                [
                    payloads(scratch, plan, "hp", owned, tag, row=r)
                    .view(torch.float32)
                    .cpu()
                    for r in range(rows)
                ]
            )
            parts = [torch.empty_like(hp_own) for _ in range(WORLD)]
            dist.all_gather(parts, hp_own)
            kernel_hp = torch.cat(parts, dim=1)
            route = torch.stack(
                [
                    payloads(scratch, plan, "route", 2 * TOP_K, tag, row=r).cpu()
                    for r in range(rows)
                ]
            )
            ids = route[:, :TOP_K].long()
            route_w = route[:, TOP_K:].contiguous().view(torch.float32)
            # Whole rows: every rank holds the same rows.
            kernel_h2 = h_next.cpu()
            rows_of = [torch.empty_like(kernel_h2) for _ in range(WORLD)]
            dist.all_gather(rows_of, kernel_h2)
            assert all(torch.equal(rows_of[0], r) for r in rows_of)

            # The reference.
            b = torch.zeros(rows, HIDDEN)
            for r in range(WORLD):
                wr = w if r == me else _rank_weights(r, sh["pages"], kv, WORLD)
                qkvg = (sh["a_in"].float() @ wr["w_qkvg"].float().T).to(torch.bfloat16)
                z = _z(
                    qkvg, wr["k_cache"], wr["v_cache"], sh["table"], length, window,
                    cs[length - 1 :], WORLD,
                )  # fmt: skip
                b = b + (z.float() @ wr["w_o"].float().T).to(torch.bfloat16).float()
            hp, u, _ = _boundary(
                sh, "1", sh["h"], b.to(torch.bfloat16), None, sh["pre_gain"]
            )
            assert _rel_rms(kernel_hp, hp) < 2**-8, _rel_rms(kernel_hp, hp)
            u = u.float()
            w_pool = torch.cat(
                [
                    _rank_weights(r, sh["pages"], kv, WORLD)["w_pool"]
                    for r in range(WORLD)
                ]
            )
            want_pooled = u.to(torch.bfloat16).float() @ w_pool.float().T
            assert _rel_rms(pooled, want_pooled) < 2**-7, _rel_rms(pooled, want_pooled)
            logits = (u.double() @ sh["router"].double().T) * ROUTER_SCALE
            _assert_routes_match(
                ids, route_w, u, sh["router"], logits, sh["bias"], ROUTER_SCALE
            )

            # The experts from the kernel's pooled rows and picks.
            routes = torch.zeros(rows, TOP_K, POOLED)
            for r in range(WORLD):
                if experts_bf16:
                    part = _bf16_expert_partials(
                        _bf16_experts(r, WORLD), pooled.to(dev), sh["pre_exp_gain"],
                        ids.to(dev),
                    )  # fmt: skip
                else:
                    part = ref.expert_partials_of(
                        _raw_experts(r, WORLD), pooled.to(dev), sh["pre_exp_gain"],
                        ids.to(dev),
                    )  # fmt: skip
                routes += part.float().cpu()
            w_post = torch.cat(
                [
                    _rank_weights(r, sh["pages"], kv, WORLD)["w_post"]
                    for r in range(WORLD)
                ]
            )
            ys = []
            for t in range(rows):
                p = routes[t].to(torch.bfloat16).float() * sh["pen_gain"]
                p = p * torch.rsqrt(p.pow(2).mean(1, keepdim=True) + 1e-8)
                combined = (p * route_w[t][:, None]).sum(0).to(torch.bfloat16)
                y = (combined.float() @ w_post.float().T).to(torch.bfloat16)
                h2, _, a = _boundary(
                    sh, "2", kernel_hp[t : t + 1], y[None], sh["post_gain"],
                    sh["in_gain"],
                )  # fmt: skip
                ys.append(y.float())
                # MXFP4 expert outputs carry flips of the kernel's own
                # quantization: a few BF16 steps of RMS. BF16 experts carry
                # only BF16 roundings in another summation order.
                tol = 2**-8 if experts_bf16 else 2**-6
                err = _rel_rms(kernel_h2[t], h2[0])
                assert err < tol, (t, err)
                err = _rel_rms(a_out[t].cpu(), a[0])
                assert err < tol, (t, err)
            if tap:
                # The tap is the regular capture's BF16 of h_next as stored.
                got = taps.cpu().view(torch.int16)
                assert torch.equal(
                    got[:, 1], kernel_h2.to(torch.bfloat16).view(torch.int16)
                )
                assert bool((got[:, [0, 2]] == 0x7F7F).all())
                # The planted h'' are stored as planted, on halfway points.
                stored = kernel_h2[:, PLANTED].view(torch.int32)
                assert torch.equal(stored, sh["h"][:, PLANTED].view(torch.int32))
                assert bool(((stored & 0xFFFF) == 0x8000).all())
                # Where the exact h'' lies past the halfway point away from
                # the even BF16 (the side of y's sign; post_gain > 0), a
                # rounding of the exact h'' differs from the tap: enough of
                # those that the check above cannot pass by luck.
                y_planted = torch.stack(ys)[:, PLANTED]
                assert bool((sh["post_gain"][PLANTED] > 0).all())
                away = (y_planted > 0) == (stored > 0)
                odd = ((stored >> 16) & 1) == 1
                telling = int(((y_planted != 0) & (away != odd)).sum())
                assert telling >= 64 * rows, telling
            prev_a_out = a_out
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "full, rows, length, hand, fp8",
    [
        (False, 1, 3000, False, False),
        (True, 1, 3000, False, True),
        (False, 8, 3000, False, False),
        (True, 8, 3000, False, False),
        (False, 8, 3000, False, True),
        (True, 8, 3000, False, True),
        (False, 8, 3000, True, True),
        (True, 8, 3000, True, True),
        (True, 2, 3000, True, False),
        # 16 rows: the attention's two passes of 64 WMMA rows.
        (False, 16, 3000, True, True),
        (True, 16, 3000, False, False),
    ],
)
def test_layer_matches_the_reference(
    full: bool, rows: int, length: int, hand: bool, fp8: bool
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _worker,
        args=(port, full, rows, length, hand, fp8, False, False),
        nprocs=WORLD,
        join=True,
    )


# The first and last layers' BF16 experts (moe_experts_bf16) in the same
# launches: one and several rows, both kinds of layer, the hand-off.
@pytest.mark.parametrize(
    "full, rows, length, hand, fp8",
    [
        (False, 1, 3000, False, False),
        (True, 8, 3000, False, True),
        (False, 8, 3000, True, True),
        (True, 16, 3000, True, False),
    ],
)
def test_bf16_experts_layer_matches_the_reference(
    full: bool, rows: int, length: int, hand: bool, fp8: bool
):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _worker,
        args=(port, full, rows, length, hand, fp8, False, True),
        nprocs=WORLD,
        join=True,
    )


@pytest.mark.parametrize(
    "full, rows, hand",
    [(False, 1, False), (True, 8, False), (False, 8, True), (True, 16, True)],
)
def test_the_tap_is_bf16_of_the_stored_residual(full: bool, rows: int, hand: bool):
    """A tapped launch stores ``bf16(h_next)`` bitwise, also where ``h''``
    lies on a BF16 halfway point (:func:`_planted`), and the reference
    still holds."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _worker,
        args=(port, full, rows, 3000, hand, False, True, False),
        nprocs=WORLD,
        join=True,
    )


def _unfused_worker(me: int, port: int, full: bool, rows: int, hand: bool) -> None:
    """The same launch untapped, then tapped (slot 1 of 3), of the inputs of
    :func:`_halfway_products`: the next layer's input ``a_out``, the residual
    ``h_next`` and with ``hand`` the projection of ``a_out`` that the launch
    hands on (proj_out, from qnext's rows) are bitwise equal."""
    torch.cuda.set_device(me)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=me,
        world_size=WORLD,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{me}")
        ctx = get_or_create_context(heap_size=512 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, me, dev)
        length = 3000
        plan = layer.layer_plan(
            world=WORLD,
            full=full,
            experts_bf16=False,
            rows=rows,
            chain=rows,
            proj_in=False,
            proj_out=hand,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        group.finish_prepare()
        sh, exact = _halfway_products(_shared(0, length, rows), rows)
        w = _rank_weights(me, sh["pages"], torch.bfloat16, WORLD)
        w_next = w["w_qkvg"].to(dev)
        w13, s13 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me, WORLD)[:2]))
        w2, s2 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me, WORLD)[2:]))
        expert_ops = (
            w13, s13, w2, s2,
            w13.stride(0), w13.stride(2), s13.stride(0), s13.stride(2),
            w2.stride(0), w2.stride(2), s2.stride(0), s2.stride(2),
        )  # fmt: skip
        outs = []
        for tapped in (False, True):
            proj = torch.zeros(rows, proj_words(WORLD), dtype=torch.int32, device=dev)
            attn_ops, moe_ops, _ = _launch_ops(sh, w, me, WORLD, length, rows, dev)
            h_next, a_out = moe_ops[-2:]
            # Consecutive launches alternate the layer index's parity.
            layer_index = 2 + tapped
            args = (
                scratch,
                torch.full((1,), 3, dtype=torch.int32, device=dev),
                layer_index,
                group.bases,
                attn_ops,
                sh["table"].numel(),
                moe_ops,
                expert_ops,
                None,
                proj if hand else None,
                w_next if hand else None,
                plan.key,
                me,
                0 if full else layer.WINDOW,
                not full,
            )
            options = dict(num_warps=dims.NUM_WARPS, **extern_compile_options())
            taps = torch.zeros(rows, 3, HIDDEN, dtype=torch.bfloat16, device=dev)
            if tapped:
                options |= dict(tap=taps[:, 1], tap_row=taps.stride(0))
            kernel = layer.gluon_muse_spark_layer_gfx1250.warmup(
                *args, grid=(plan.grid,), **options
            )
            try:
                check_no_spills(kernel.asm["amdgcn"])
                check_asm_registers(kernel.asm["amdgcn"])
                check_wmma_results_settled(kernel.asm["amdgcn"])
                check_tdm_read_barriers(
                    kernel.asm["amdgcn"],
                    num_warps=dims.NUM_WARPS,
                    private_gemv_weights=True,
                )
                check_instruction_prefetch(kernel.asm["amdgcn"])
                refused = ""
            except RuntimeError as e:
                refused = f"tapped={tapped}: {e}"
            refusals = [None] * WORLD
            dist.all_gather_object(refusals, refused)
            assert not any(refusals), refusals
            layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](*args, **options)
            torch.cuda.synchronize()
            dist.barrier()
            outs.append((h_next.cpu(), a_out.cpu(), proj.cpu()))
        (h_off, a_off, proj_off), (h_tap, a_tap, proj_tap) = outs
        # The plant took: h'' as planted, and the untapped a_out of every
        # halfway column the BF16 of the FP32 product rounded to even, not
        # the exact product's rounding.
        assert torch.equal(h_off.view(torch.int32), sh["h"].view(torch.int32))
        # BF16 bits by hand: torch rounds FP64 to BF16 through FP32.
        top = exact.float().view(torch.int32) >> 16
        even = (top + (top & 1)) & 0xFFFF
        once = (top + (exact.abs() > exact.float().double().abs()).int()) & 0xFFFF
        assert bool((even != once).all())
        got = a_off[:, HALFWAY].view(torch.int16).int() & 0xFFFF
        hits = int((got == even).sum())
        assert hits == rows * HALFWAY.numel(), (hits, rows * HALFWAY.numel())
        # Tapped equals untapped, bit for bit, the halfway columns included.
        assert torch.equal(h_tap.view(torch.int32), h_off.view(torch.int32))
        assert torch.equal(a_tap.view(torch.int16), a_off.view(torch.int16))
        assert torch.equal(proj_tap, proj_off)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "full, rows, hand", [(False, 1, False), (True, 8, True), (False, 16, True)]
)
def test_the_tap_leaves_the_next_input_as_untapped(full: bool, rows: int, hand: bool):
    """A tapped launch's a_out, h_next and handed-on projection equal the
    untapped launch's bitwise, also where the next input's FP32 product lies
    on a BF16 halfway point (:func:`_halfway_products`): its rounding cannot
    fuse into the multiply only in the tapped build."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        _unfused_worker,
        args=(port, full, rows, hand),
        nprocs=WORLD,
        join=True,
    )


def _ghost_bases(scratch: torch.Tensor, rank: int, world: int):
    """Peer bases of a rank on one GPU: its scratch, and a ghost buffer for
    each other rank, which takes the rank's puts to it."""
    ghosts = [torch.zeros_like(scratch) for _ in range(world - 1)]
    ptrs = [g.data_ptr() for g in ghosts]
    ptrs.insert(rank, scratch.data_ptr())
    return torch.tensor(ptrs, dtype=torch.int64, device=scratch.device), ghosts


# What a peer's buffer holds before a launch: no launch tag, no empty word.
UNWRITTEN = 0x5A5A5A5A5A5A5A5A


def _peer_slots(plan, rank, peer):
    """The pairs ``{region: [(first, count)]}`` of a row that rank ``rank``
    puts into rank ``peer``'s copy of every tagged peer region of ``plan``."""
    world = plan.world
    owned, words = dims.owned_of(world), dims.pool_rows_of(world) // 2
    sums = moe_tail.blocks_of(world) * int(moe_tail.SUMS)
    # The pooled columns go to the rank's own node only, its twin's too.
    near = dims.node_base(peer) == dims.node_base(rank)
    shards = sorted({rank, dims.remote_twin(rank, world)}) if near else []
    slots = dict(
        red=[(rank * HIDDEN // 2, HIDDEN // 2)],
        lg2=[(rank * 256, 256)],
        cg=[(shard * words, words) for shard in shards],
        rr=[(rank * TOP_K * POOLED // 2, TOP_K * POOLED // 2)],
        ffn=[
            (rank * owned // 2, owned // 2),
            (int(moe_tail.AH_AT) + rank * owned, owned),
            (int(moe_tail.SUMS_AT) + rank * sums, sums),
        ],
    )
    # A region added to the plan must be added here.
    assert set(slots) == set(plan.peers), plan.peers
    assert [name for name, _ in plan.sentinels] == ["lg"], plan.sentinels
    return slots


def _lg_words(buffer, plan, rank, copy):
    """Rank ``rank``'s sentinel words of ``lg`` in ``buffer`` (a view):
    int32 ``[rows, 256]``."""
    width = plan.sentinel_row_words("lg")
    start = plan.sentinel_word("lg") + copy * plan.sentinel_copy_words("lg")
    area = buffer.view(torch.int32)[start : start + plan.rows * width]
    return area.view(plan.rows, width)[:, rank * 256 : (rank + 1) * 256]


def _check_peer_puts(plan, scratch, ghosts, rank, tag, copy):
    """Check every pair of the other ranks' buffers after a launch of rank
    ``rank``. ``ghosts`` ``{peer: buffer}`` were filled with ``UNWRITTEN``
    before it. The rank's slots must hold the tagged pairs of its own
    ``scratch``, and all else must still be ``UNWRITTEN``. The launch empties
    its own ``lg`` words as it reads them, so the peers' are compared with
    each other. Returns them (int32 ``[rows, 256]``)."""
    assert sorted(ghosts) == [r for r in range(plan.world) if r != rank]
    lg = _lg_words(next(iter(ghosts.values())), plan, rank, copy)
    unwritten = UNWRITTEN & 0xFFFFFFFF
    assert not ((lg == 0) | (lg == unwritten)).any(), "lg: a word is missing"
    for peer, ghost in ghosts.items():
        want = torch.full_like(ghost, UNWRITTEN)
        _lg_words(want, plan, rank, copy).copy_(lg)
        for region, slots in _peer_slots(plan, rank, peer).items():
            base = plan.offset(region) + copy * plan.peer_copy(region)
            for row in range(plan.rows):
                for first, count in slots:
                    at = base + row * plan.row_pairs + first
                    own = scratch[at : at + count]
                    assert (own >> 32 == tag).all(), (region, row, "own tag")
                    want[at : at + count] = own
        wrong = (ghost != want).nonzero()
        assert not len(wrong), (
            f"rank {rank}'s launch: {len(wrong)} wrong pairs at peer {peer}, "
            f"the first at {int(wrong[0])}"
        )
    return lg


def _publish(scratch, plan, region, at, words, tag, row, copy):
    """Tagged int32 ``words`` at pair ``at`` of row ``row`` of peer region
    ``region`` (launch copy ``copy``), as a peer's put would land."""
    start = plan.offset(region) + copy * plan.peer_copy(region) + row * plan.row_pairs
    w = words.reshape(-1).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scratch[start + at : start + at + w.numel()] = (tag << 32) | w.to(scratch.device)


def _publish_sentinels(scratch, plan, region, at, words, row, copy):
    """Sentinel ``words`` (int32) at word ``at`` of row ``row`` of sentinel
    region ``region``: a 0 goes as -0.0, the empty word is 0."""
    start = (
        plan.sentinel_word(region)
        + copy * plan.sentinel_copy_words(region)
        + row * plan.sentinel_row_words(region)
        + at
    )
    w = words.reshape(-1).contiguous().view(torch.int32)
    w = torch.where(w == 0, torch.full_like(w, -(2**31)), w)
    scratch.view(torch.int32)[start : start + w.numel()] = w.to(scratch.device)


def _peer_reds(own_partial, rank, world, launch):
    """The other ranks' BF16 o_proj partials ``{src: [rows, 8192]}``:
    random, at the scale of this rank's ``own_partial``."""
    g = torch.Generator().manual_seed(70 + launch)
    std = float(own_partial.float().std())
    return {
        src: (torch.randn(own_partial.shape, generator=g) * std).to(torch.bfloat16)
        for src in range(world)
        if src != rank
    }


def _peer_inputs(sh, reds, b, hp, rank, world, launch, rr_scale):
    """What the other ranks of a group of ``world`` put, for the rows of
    ``sh``: their o_proj partials ``reds`` (``red``); random BF16 pooled
    columns (``cg``), route partials (``rr``, at ``rr_scale``) and
    post-expert outputs (``ffn``'s ``p``); the router partials of their
    columns (``lg2``, ``lg``) and ``ffn``'s ``alpha h'`` and sums from the
    shared inputs, ``b`` and ``h'`` (``hp``), as their stages compute them.
    Returns ``{src: {name: tensor}}``."""
    g = torch.Generator().manual_seed(80 + launch)
    rows = b.shape[0]
    owned, pool_rows = dims.owned_of(world), dims.pool_rows_of(world)
    blocks = moe_tail.blocks_of(world)
    out = {}
    for src in range(world):
        if src == rank:
            continue
        cols = slice(src * owned, (src + 1) * owned)
        router = sh["router"][:, cols].double()
        gain = sh["pre_gain"][cols].double()
        ah1 = sh["alpha1"][cols].double() * sh["h"][:, cols].double() * gain
        bb1 = b[:, cols].double() * sh["beta1"][cols].double() * gain
        p = (torch.randn(rows, owned, generator=g)).to(torch.bfloat16)
        y = p.double() * sh["post_gain"][cols].double()
        by = sh["beta2"][cols].double() * y
        ah = (sh["alpha2"][cols] * hp[:, cols]).float()
        ahd = ah.double()

        def block_sums(v):
            return v.view(rows, blocks, -1).sum(-1)

        sums = torch.stack(
            [
                block_sums(y * y),
                block_sums(by * by),
                block_sums(ahd * by),
                block_sums(ahd * ahd),
            ],
            dim=-1,
        ).float()  # [rows, block, sum]
        # Draw even the twin's dummy values to keep the seeded rr inputs
        # unchanged. Its cg slice must be empty until this rank writes it.
        cg = torch.randn(rows, pool_rows, generator=g).to(torch.bfloat16)
        out[src] = dict(
            red=reds[src],
            lg2=(ah1 @ router.T).float(),
            lg=(bb1 @ router.T).float(),
            cg=None if world == 8 and src == (rank ^ 4) else cg,
            rr=(torch.randn(rows, TOP_K, POOLED, generator=g) * rr_scale).to(
                torch.bfloat16
            ),
            p=p,
            ah=ah,
            sums=sums,
        )
    return out


def _publish_peers(scratch, plan, peers, world, tag, copy):
    """Every other rank's puts of :func:`_peer_inputs` into this rank's
    copies of the peer regions."""
    owned, pool_rows = dims.owned_of(world), dims.pool_rows_of(world)
    blocks, sums = moe_tail.blocks_of(world), int(moe_tail.SUMS)
    for src, v in peers.items():
        for row in range(v["red"].shape[0]):
            put = lambda region, at, words: _publish(  # noqa: E731
                scratch, plan, region, at, words, tag, row, copy
            )
            put("red", src * HIDDEN // 2, v["red"][row])
            put("lg2", src * 256, v["lg2"][row])
            if v["cg"] is not None:
                put("cg", src * pool_rows // 2, v["cg"][row])
            put("rr", src * TOP_K * POOLED // 2, v["rr"][row])
            put("ffn", src * owned // 2, v["p"][row])
            put("ffn", int(moe_tail.AH_AT) + src * owned, v["ah"][row])
            put("ffn", int(moe_tail.SUMS_AT) + src * blocks * sums, v["sums"][row])
            _publish_sentinels(scratch, plan, "lg", src * 256, v["lg"][row], row, copy)


def _rank_launches(world, rank, full, rows, length, hand, fp8, experts_bf16):
    """Rank ``rank`` of a group of ``world`` on one GPU: two launches, or
    with ``hand`` three (as :func:`_worker`'s), the other ranks' puts
    published before each, each checked against the reference of its
    outputs from the published values and the rank's own, and its puts to
    every other rank against its own copies."""
    dev = torch.device("cuda")
    kv = torch.float8_e4m3fn if fp8 else torch.bfloat16
    launches = 3 if hand else 2
    owned = dims.owned_of(world)
    own = slice(rank * owned, (rank + 1) * owned)
    pool_rows = dims.pool_rows_of(world)
    pool_own = slice(rank * pool_rows, (rank + 1) * pool_rows)
    window = 0 if full else layer.WINDOW
    plans = [
        layer.layer_plan(
            world=world, full=full, experts_bf16=experts_bf16, rows=rows,
            chain=rows, proj_in=hand and launch > 0,
            proj_out=hand and launch < launches - 1,
        )
        for launch in range(launches)
    ]  # fmt: skip
    scratch = torch.zeros(
        (max(p.scratch_pairs for p in plans),), dtype=torch.int64, device=dev
    )
    bases, buffers = _ghost_bases(scratch, rank, world)
    others = [r for r in range(world) if r != rank]
    ghosts = dict(zip(others, buffers, strict=True))
    projs = [
        torch.zeros(rows, proj_words(world), dtype=torch.int32, device=dev)
        for _ in range(2)
    ]
    if experts_bf16:
        raw, partials_of = _bf16_experts(rank, world), _bf16_expert_partials
        w13, w2 = (t.to(dev) for t in raw)
        expert_ops = (w13, w2, w13.stride(0), w2.stride(0))
    else:
        raw, partials_of = _raw_experts(rank, world), ref.expert_partials_of
        w13, s13 = _swizzle_mxfp4(*(t.to(dev) for t in raw[:2]))
        w2, s2 = _swizzle_mxfp4(*(t.to(dev) for t in raw[2:]))
        expert_ops = (
            w13, s13, w2, s2,
            w13.stride(0), w13.stride(2), s13.stride(0), s13.stride(2),
            w2.stride(0), w2.stride(2), s2.stride(0), s2.stride(2),
        )  # fmt: skip
    prev_a_out = None
    for launch in range(launches):
        plan = plans[launch]
        sh = _shared(launch, length, rows)
        if hand and launch > 0:
            sh["a_in"] = prev_a_out.cpu()
        w = _rank_weights(rank, sh["pages"], kv, world)
        next_pages = _shared(launch + 1, length, rows)["pages"]
        w_next = (
            _rank_weights(rank, next_pages, kv, world)["w_qkvg"].to(dev)
            if hand and launch < launches - 1
            else None
        )
        attn_ops, moe_ops, cs = _launch_ops(sh, w, rank, world, length, rows, dev)
        h_next, a_out = moe_ops[-2:]

        # The reference up to the pooler, from this rank's o_proj partial
        # and the others' published ones (summed in rank order).
        qkvg = (sh["a_in"].float() @ w["w_qkvg"].float().T).to(torch.bfloat16)
        z = _z(
            qkvg, w["k_cache"], w["v_cache"], sh["table"], length, window,
            cs[length - 1 :], world,
        )  # fmt: skip
        own_partial = (z.float() @ w["w_o"].float().T).to(torch.bfloat16)
        reds = _peer_reds(own_partial, rank, world, launch)
        b = torch.zeros(rows, HIDDEN)
        for src in range(world):
            b = b + (own_partial if src == rank else reds[src]).float()
        b = b.to(torch.bfloat16)
        hp, u, _ = _boundary(sh, "1", sh["h"], b, None, sh["pre_gain"])
        u = u.float()
        logits = (u.double() @ sh["router"].double().T) * ROUTER_SCALE
        want_ids, _ = torch_grouped_sigmoid_topk(logits, sh["bias"], 8, 1, 1, 1.0)
        want_pooled = u.to(torch.bfloat16).float() @ w["w_pool"].float().T
        # The others' route partials at the scale of this rank's (of its
        # pooled columns repeated: a scale only).
        rr_scale = float(
            partials_of(
                raw, want_pooled.repeat(1, world).to(dev), sh["pre_exp_gain"],
                want_ids.long().to(dev),
            ).float().std()
        )  # fmt: skip
        peers = _peer_inputs(sh, reds, b.float(), hp, rank, world, launch, rr_scale)

        step, layer_index = 3, 2 + launch
        tag, copy = launch_tag(step, layer_index), layer_index & 1
        _publish_peers(scratch, plan, peers, world, tag, copy)
        for ghost in buffers:
            ghost.fill_(UNWRITTEN)
        args = (
            scratch,
            torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index,
            bases,
            attn_ops,
            sh["table"].numel(),
            moe_ops,
            expert_ops,
            projs[(launch - 1) % 2] if hand and launch > 0 else None,
            projs[launch % 2] if hand and launch < launches - 1 else None,
            w_next,
            plan.key,
            rank,
            window,
            not full,
        )
        options = dict(num_warps=dims.NUM_WARPS, **extern_compile_options())
        kernel = layer.gluon_muse_spark_layer_gfx1250.warmup(
            *args, grid=(plan.grid,), **options
        )
        check_no_spills(kernel.asm["amdgcn"])
        check_asm_registers(kernel.asm["amdgcn"])
        check_wmma_results_settled(kernel.asm["amdgcn"])
        check_tdm_read_barriers(
            kernel.asm["amdgcn"], num_warps=dims.NUM_WARPS, private_gemv_weights=True
        )
        check_instruction_prefetch(kernel.asm["amdgcn"])
        layer.gluon_muse_spark_layer_gfx1250[(plan.grid,)](*args, **options)
        torch.cuda.synchronize()

        lg = _check_peer_puts(plan, scratch, ghosts, rank, tag, copy)
        gated = b.float() * sh["beta1"] * sh["pre_gain"]
        want_lg = gated[:, own] @ sh["router"][:, own].T
        err = _rel_rms(lg.contiguous().view(torch.float32).cpu(), want_lg)
        assert err < 2**-7, err

        pooled = torch.stack(
            [
                payloads(scratch, plan, "cg", POOLED // 2, tag, row=r, copy=copy)
                .view(torch.bfloat16)
                .cpu()
                for r in range(rows)
            ]
        )
        kernel_hp = torch.stack(
            [
                payloads(scratch, plan, "hp", owned, tag, row=r)
                .view(torch.float32)
                .cpu()
                for r in range(rows)
            ]
        )
        route = torch.stack(
            [
                payloads(scratch, plan, "route", 2 * TOP_K, tag, row=r).cpu()
                for r in range(rows)
            ]
        )
        ids = route[:, :TOP_K].long()
        route_w = route[:, TOP_K:].contiguous().view(torch.float32)
        assert _rel_rms(kernel_hp, hp[:, own]) < 2**-8, _rel_rms(kernel_hp, hp[:, own])
        err = _rel_rms(pooled[:, pool_own], want_pooled)
        assert err < 2**-7, err
        if world == 8:
            twin = rank ^ 4
            twin_w = _rank_weights(twin, 0, kv, world)["w_pool"]
            want_twin = u.to(torch.bfloat16).float() @ twin_w.float().T
            err = _rel_rms(pooled.chunk(world, dim=1)[twin], want_twin)
            assert err < 2**-7, err
        _assert_routes_match(
            ids, route_w, u, sh["router"], logits, sh["bias"], ROUTER_SCALE
        )

        # The rest from the kernel's pooled rows and picks, this rank's
        # expert partials and the published ones (in rank order).
        mine = (
            partials_of(raw, pooled.to(dev), sh["pre_exp_gain"], ids.to(dev))
            .float()
            .cpu()
        )
        routes = torch.zeros(rows, TOP_K, POOLED)
        for src in range(world):
            routes += mine if src == rank else peers[src]["rr"].float()
        stream = hp.clone()
        stream[:, own] = kernel_hp
        for t in range(rows):
            p = routes[t].to(torch.bfloat16).float() * sh["pen_gain"]
            p = p * torch.rsqrt(p.pow(2).mean(1, keepdim=True) + 1e-8)
            combined = (p * route_w[t][:, None]).sum(0).to(torch.bfloat16)
            y = torch.empty(HIDDEN, dtype=torch.bfloat16)
            y[own] = (combined.float() @ w["w_post"].float().T).to(torch.bfloat16)
            for src, v in peers.items():
                y[src * owned : (src + 1) * owned] = v["p"][t]
            h2, _, a = _boundary(
                sh, "2", stream[t : t + 1], y[None], sh["post_gain"], sh["in_gain"]
            )
            # As in _worker: BF16 experts carry BF16 roundings only.
            tol = 2**-8 if experts_bf16 else 2**-6
            err = _rel_rms(h_next[t].cpu(), h2[0])
            assert err < tol, (launch, t, err)
            err = _rel_rms(a_out[t].cpu(), a[0])
            assert err < tol, (launch, t, err)
        prev_a_out = a_out


def _one_rank_launches(world, rank, full, rows, length, hand, fp8):
    """:func:`_rank_launches` with MXFP4 experts."""
    _rank_launches(world, rank, full, rows, length, hand, fp8, experts_bf16=False)


# 1, 2 and 8 rows of both layer kinds, with and without the hand-off (past
# one row), on the first and the last rank, and one 16-row launch.
@pytest.mark.parametrize(
    "rank, full, rows, hand, fp8",
    [
        (0, False, 1, False, False),
        (0, True, 1, False, True),
        (0, False, 2, True, False),
        (7, True, 2, False, True),
        (0, False, 8, False, True),
        (7, False, 8, True, True),
        (0, True, 8, True, False),
        (7, True, 8, False, False),
        (0, False, 16, True, True),
    ],
)
def test_tp8_rank_matches_the_reference_on_one_gpu(rank, full, rows, hand, fp8):
    _one_rank_launches(8, rank, full, rows, 3000, hand, fp8)


# The ranks between: a rank is a compile-time value and orders its puts by it.
# With the 8-row cases above, every rank runs both kinds of layer.
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rank", range(1, 7))
def test_every_tp8_rank_puts_its_slots_into_every_peer(rank, full):
    _one_rank_launches(8, rank, full, 8, 3000, False, True)


# BF16 experts have their own route puts (moe_experts_bf16).
def test_a_tp8_rank_with_bf16_experts_matches_the_reference_on_one_gpu():
    _rank_launches(8, 5, False, 8, 3000, False, True, experts_bf16=True)


@pytest.mark.parametrize("copy", [0, 1])
@pytest.mark.parametrize("rank, peer", [(0, 1), (2, 6), (5, 0), (7, 4)])
def test_the_peer_check_finds_a_fault_at_one_peer(rank, peer, copy):
    # On the CPU: buffers as a correct launch leaves them, then one fault.
    rows, tag = 2, 77
    plan = layer.layer_plan(
        world=8, full=False, experts_bf16=False, rows=rows, chain=rows,
        proj_in=False, proj_out=False,
    )  # fmt: skip
    g = torch.Generator().manual_seed(rank)
    words = torch.randint(1, 2**30, (plan.scratch_pairs,), generator=g)
    scratch = (tag << 32) | words
    lg = torch.randint(1, 2**30, (rows, 256), generator=g).to(torch.int32)
    ghosts = {r: torch.full_like(scratch, UNWRITTEN) for r in range(8) if r != rank}

    def pairs_of(region, r, row):
        start = plan.offset(region) + copy * plan.peer_copy(region)
        start += row * plan.row_pairs
        return [
            slice(start + first, start + first + count)
            for first, count in _peer_slots(plan, rank, r)[region]
        ]

    for r, ghost in ghosts.items():
        _lg_words(ghost, plan, rank, copy).copy_(lg)
        for region in plan.peers:
            for at in (at for row in range(rows) for at in pairs_of(region, r, row)):
                ghost[at] = scratch[at]

    def check():
        return _check_peer_puts(plan, scratch, ghosts, rank, tag, copy)

    def refuses(buffer, at, value, match):
        kept = buffer[at].clone()
        buffer[at] = value
        with pytest.raises(AssertionError, match=match):
            check()
        buffer[at] = kept

    assert torch.equal(check(), lg)
    ghost, at_peer = ghosts[peer], f"at peer {peer},"
    near = peer // 4 == rank // 4
    for region in plan.peers:
        slots = pairs_of(region, peer, rows - 1)
        assert bool(slots) == (near or region != "cg")
        for at in slots:
            last = at.stop - 1
            refuses(ghost, last, ghost[last] ^ 1, at_peer)  # a wrong word
            refuses(ghost, at.start, ghost[at.start] - (1 << 32), at_peer)  # old tag
            refuses(ghost, at, UNWRITTEN, at_peer)  # a slot never put
            # The rank's own pair without the tag: equal buffers do not pass.
            refuses(scratch, last, UNWRITTEN, "own tag")
        # Extra writes: the launch's other copy, and another rank's slot.
        start = plan.offset(region)
        refuses(ghost, start + (1 - copy) * plan.peer_copy(region), 0, at_peer)
        start += copy * plan.peer_copy(region)
        free = ghost[start : start + plan.peer_copy(region)] == UNWRITTEN
        other = start + int(free.nonzero()[0])
        refuses(ghost, other, scratch[other], at_peer)
    refuses(ghost, plan.offset("route"), tag << 32, at_peer)  # a local region
    peer_lg = _lg_words(ghost, plan, rank, copy)
    # The first peer's words are the ones the others are compared with.
    refuses(peer_lg, (rows - 1, 255), 0, "is missing|at peer")
    refuses(peer_lg, (0, 0), UNWRITTEN & 0xFFFFFFFF, "is missing|at peer")
    refuses(peer_lg, (0, 7), lg[0, 7] ^ 1, "at peer")
    refuses(_lg_words(ghost, plan, rank, 1 - copy), (0, 0), 0, at_peer)
    check()


def test_one_row_refuses_the_hand_off():
    with pytest.raises(ValueError, match="past one row"):
        layer.layer_plan(
            world=WORLD,
            full=False,
            experts_bf16=False,
            rows=1,
            chain=1,
            proj_in=True,
            proj_out=False,
        )


@pytest.mark.parametrize("rows, chain", [(4, 2), (8, 4), (8, 8), (16, 8), (16, 16)])
def test_sliding_attention_of_two_requests_stays_off_the_gate_ctas(rows, chain):
    # A hand-off launch places the gate's weight stream before attention on
    # its CTAs: up to two requests, a sliding layer's attention tasks keep
    # off them, so its merge does not wait on splits started late.
    plan = layer.layer_plan(
        world=WORLD,
        full=False,
        experts_bf16=False,
        rows=rows,
        chain=chain,
        proj_in=True,
        proj_out=True,
    )
    stages = {st.name: st for st in plan.stages}
    # Up to 8 rows the gate is its second halves (gatec), on the same CTAs.
    g = stages["gatec" if rows <= layer.GATE_SPLIT_ROWS else "gate"]
    gate = {(g.base + t) % plan.grid for t in range(g.tasks)}
    attn = stages["attn"]
    assert attn.tasks == rows // chain * KV_HEADS * attention.sliding_splits(
        rows, chain
    )
    assert not gate & {(attn.base + t) % plan.grid for t in range(attn.tasks)}


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows, chain", [(1, 1), (8, 4), (16, 8), (16, 16)])
def test_kernel_takes_its_split_count_from_the_plan(world, full, rows, chain):
    # The kernel has no split-count argument: a launcher cannot pass one the
    # plan's attn tasks were not laid out for (the merge would poll splits
    # no task writes).
    plan = layer.layer_plan(
        world=world,
        full=full,
        experts_bf16=False,
        rows=rows,
        chain=chain,
        proj_in=rows > 1,
        proj_out=rows > 1,
    )
    want = (
        attention.full_splits(world) if full else attention.sliding_splits(rows, chain)
    )
    assert attention.plan_splits(plan.key) == want


def _gatec_plan(world, rows, chain):
    return layer.layer_plan(
        world=world,
        full=True,
        experts_bf16=False,
        rows=rows,
        chain=chain,
        proj_in=True,
        proj_out=True,
    )


def _late_attn_splits(plan):
    """(KV head, split) of every attn task on a CTA that runs gatec first."""
    stages = {st.name: st for st in plan.stages}
    gate = {
        (stages["gatec"].base + t) % plan.grid for t in range(stages["gatec"].tasks)
    }
    attn = stages["attn"]
    splits = attention.plan_splits(plan.key)
    block = attention.split_block(plan.key, splits)
    late = set()
    for t in range(attn.tasks):
        if (attn.base + t) % plan.grid in gate:
            u = t % (dims.kv_heads_of(plan.world) * splits)
            head = u // block % dims.kv_heads_of(plan.world)
            late.add(
                (head, attention._split_of_py(u, block, dims.kv_heads_of(plan.world)))
            )
    return late


@pytest.mark.parametrize("rows", [2, 8])
def test_tp8_gatec_takes_the_last_ctas_so_its_late_splits_are_last_on_every_kv_head(
    rows,
):
    # A one-request TP8 full layer's gatec takes the grid's last 32 CTAs: the
    # attention tasks there hold the last 16 splits of both KV heads, the
    # splits _late_splits sheds pages from, and no other split sheds.
    plan = _gatec_plan(8, rows, rows)
    stages = {st.name: st for st in plan.stages}
    assert stages["gatec"].base == plan.grid - stages["gatec"].tasks
    splits = attention.plan_splits(plan.key)
    late = attention._late_splits(plan.key, splits)
    assert late == 16
    assert _late_attn_splits(plan) == {
        (h, s) for h in range(dims.kv_heads_of(8)) for s in range(splits - late, splits)
    }


@pytest.mark.parametrize("world, rows, chain", [(4, 8, 8), (4, 2, 2), (8, 8, 1)])
def test_tp4_and_several_requests_keep_gatec_at_192(world, rows, chain):
    # TP4's gatec (64 tasks) already ends the grid at 192; several requests'
    # attention takes more than one round of the grid, so nothing sheds and
    # their gatec stays where the hand-off places the gate.
    plan = _gatec_plan(world, rows, chain)
    stages = {st.name: st for st in plan.stages}
    assert stages["gatec"].base == layer.HAND_OFF_GATE
    splits = attention.plan_splits(plan.key)
    if rows == chain:
        # TP4: the last 16 splits of each of the 4 heads, as the block of
        # SPLITS / kv already made them.
        assert attention.split_block(plan.key, splits) == splits // dims.kv_heads_of(
            world
        )
        assert attention._late_splits(plan.key, splits) == 16
    else:
        assert attention._late_splits(plan.key, splits) == 0


def test_sliding_splits_refuses_a_partial_request():
    with pytest.raises(ValueError, match="whole requests"):
        attention.sliding_splits(12, 8)


def test_check_asm_registers_refuses_high_vgprs_in_asm():
    low = ";;#ASMSTART\nv_cmp_ne_u64 vcc_lo, v[20:21], v[6:7]\n;;#ASMEND\n"
    # Outside inline asm the compiler sets the VGPR-MSB mode itself.
    compiled = "v_add_nc_u64_e32 v[16:17] /*v[272:273]*/, s[10:11], v[20:21]\n"
    check_asm_registers(low + compiled)
    high = ";;#ASMSTART\nv_cmp_ne_u64 vcc_lo, v[84:85] /*v[340:341]*/, v[6:7]\n"
    with pytest.raises(RuntimeError, match="past v255"):
        check_asm_registers(high + ";;#ASMEND\n")


def test_check_wmma_results_settled_refuses_counted_waits():
    wmma = "v_wmma_f32_16x16x32_bf16 v[2:9], v[10:17], v[18:25], v[2:9]\n"
    # A later core VALU op can complete before the WMMA: a count of 1 does
    # not order the store after the WMMA, a count of 0 does.
    valu = "v_add_nc_u32_e32 v30, 4, v31\n"
    counted = "s_wait_alu depctr_va_vdst(1)\n"
    store = "ds_store_b32 v40, v5\n"
    with pytest.raises(RuntimeError, match="surely completed"):
        check_wmma_results_settled(wmma + valu + counted + store)
    check_wmma_results_settled(wmma + valu + "s_wait_alu depctr_va_vdst(0)\n" + store)
    # With no VALU op after the WMMA the count orders the WMMA itself.
    check_wmma_results_settled(wmma + counted + store)
    # A VALU reader is covered by the compiler's hazard recognizer.
    check_wmma_results_settled(wmma + valu + "v_cvt_pk_bf16_f32 v41, v2, v3\n")
    # The next WMMA of the chain writes the result: no reader yet.
    check_wmma_results_settled(wmma + valu + wmma)


def test_check_no_spills_refuses_scratch():
    clean = "; ScratchSize: 0\n; NumVgprs: 338\n"
    check_no_spills(clean)
    with pytest.raises(RuntimeError, match="spills"):
        check_no_spills(clean + "; ScratchSize: 20\n")
    with pytest.raises(RuntimeError, match="spills"):
        check_no_spills("; NumVgprs: 338\n")


def test_check_instruction_prefetch_refuses_a_build_without_it():
    enable = (
        "s_getreg_b32 s5, hwreg(HW_REG_WAVE_MODE)\ns_bitset1_b32 s5, 24\n"
        "s_setreg_b32 hwreg(HW_REG_WAVE_MODE), s5\n"
    )
    prefetch = "s_prefetch_inst_pc_rel 0x18, null, 31\n"
    # icache.pad as the compiler prints it: a fill in text subsection 1,
    # which the assembler lays out after the function's code.
    fill = (icache.SPAN.value + 1024) // 4
    pad = (
        f".subsection 1\n.fill {fill}, 4, 0xbf800000\n.subsection 0\ns_mov_b32 s7, 0\n"
    )
    check_instruction_prefetch(enable + prefetch + prefetch + pad)
    # The pad ends the code wherever the compiler places its block, so a
    # prefetch laid out after it is safe.
    check_instruction_prefetch(enable + prefetch + pad + prefetch)
    # Without the MODE bit the prefetches are NOPs.
    with pytest.raises(RuntimeError, match="does not prefetch"):
        check_instruction_prefetch(prefetch + pad)
    with pytest.raises(RuntimeError, match="does not prefetch"):
        check_instruction_prefetch(enable + pad)
    # A prefetch issued before the bit is set is dropped.
    with pytest.raises(RuntimeError, match="before the set"):
        check_instruction_prefetch(prefetch + enable + prefetch + pad)
    # Without the end padding a prefetch near the end can leave the code
    # object, and that faults the launch.
    with pytest.raises(RuntimeError, match="no end padding"):
        check_instruction_prefetch(enable + prefetch)
    # A write of bit 24 alone clears the live VGPR-MSB bits.
    with pytest.raises(RuntimeError, match="bit 24 alone"):
        check_instruction_prefetch(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1\n" + prefetch + pad
        )
    # A shorter fill, or s_nop in the function's own code, is not the
    # padding.
    short = ".subsection 1\n.fill 64, 4, 0xbf800000\n.subsection 0\n"
    with pytest.raises(RuntimeError, match="no end padding"):
        check_instruction_prefetch(enable + prefetch + short)
    with pytest.raises(RuntimeError, match="no end padding"):
        check_instruction_prefetch(enable + prefetch + "s_nop 0\n" * fill)


def test_check_occupancy_refuses_a_grid_that_is_not_resident():
    # 256 CTAs of 8 waves on 256 CUs of 4 SIMDs: 2 waves a SIMD.
    asm = "s_endpgm\n; Occupancy: {}\n"
    check_occupancy(asm.format(2), 8, 256, 256)
    check_occupancy(asm.format(4), 8, 256, 256)
    with pytest.raises(RuntimeError, match="needs 2"):
        check_occupancy(asm.format(1), 8, 256, 256)
    # On fewer CUs two CTAs share one, and need twice the waves.
    with pytest.raises(RuntimeError, match="needs 4"):
        check_occupancy(asm.format(2), 8, 256, 128)
    # Without the line, or with two kernels' lines, residency is unknown.
    with pytest.raises(RuntimeError, match="0 Occupancy lines"):
        check_occupancy("s_endpgm\n", 8, 256, 256)
    with pytest.raises(RuntimeError, match="2 Occupancy lines"):
        check_occupancy(asm.format(2) + asm.format(2), 8, 256, 256)
