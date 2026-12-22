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
rank, against a torch reference of the layer.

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
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.launch import (  # noqa: E402
    check_asm_registers,
    check_instruction_prefetch,
    check_no_spills,
    check_occupancy,
    check_wmma_results_settled,
    proj_words,
)

WORLD, HIDDEN, POOLED, OWNED, INTER = 4, 8192, 4096, 2048, 1024
HEAD, HEADS, KV_HEADS, GROUP, PAGE = 64, 32, 4, 8, 64
Q, K_ROW, V_ROW, GATE_ROW, QKVG = 2048, 2048, 2304, 2560, 4608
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


def _rank_weights(rank: int, pages: int, kv_dtype: torch.dtype) -> dict:
    g = torch.Generator().manual_seed(1000 + rank)

    def bf(*shape, k):
        return (torch.randn(*shape, generator=g) / k**0.5).to(torch.bfloat16)

    return dict(
        w_qkvg=bf(QKVG, HIDDEN, k=HIDDEN),
        w_o=bf(HIDDEN, Q, k=Q),
        w_pool=bf(POOLED // WORLD, HIDDEN, k=HIDDEN),
        w_post=bf(OWNED, POOLED, k=POOLED),
        k_cache=torch.randn(pages * PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype),
        v_cache=torch.randn(pages * PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype),
    )


def _raw_experts(rank: int):
    g = torch.Generator().manual_seed(500 + rank)
    kw = dict(dtype=torch.uint8, generator=g)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, POOLED // 2), **kw)
    s13 = torch.randint(122, 127, (EXPERTS, 2 * INTER, POOLED // 32), **kw)
    w2 = torch.randint(0, 256, (EXPERTS, POOLED, INTER // 2), **kw)
    s2 = torch.randint(118, 123, (EXPERTS, POOLED, INTER // 32), **kw)
    return w13, s13, w2, s2


def _z(qkvg, k_cache, v_cache, table, length, window, cs):
    """One rank's BF16 attention output ``z [rows, 2048]`` with the regular
    path's roundings (the attention output and z). The launch's own k and
    v round to the cache's dtype, as the kernel writes and reads them."""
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


def _rel_rms(got, want):
    got, want = got.double(), want.double()
    return float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())


def _worker(
    me: int,
    port: int,
    full: bool,
    rows: int,
    length: int,
    hand: bool,
    fp8: bool,
) -> None:
    """Two launches, or with ``hand`` three: each but the last ends with the
    next one's q | k | v projection (proj_out), and each but the first
    starts from it (proj_in), its input rows then the previous launch's
    output rows. ``fp8``: an FP8 e4m3 KV cache, else BF16."""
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
                rows=rows,
                chain=rows,
                proj_in=hand and launch > 0,
                proj_out=hand and launch < launches - 1,
                # Consecutive launches are layers of one kind: before a full
                # layer, the gate's first halves hand off too (gnext/gatec).
                next_full=full,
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
        own = slice(me * OWNED, (me + 1) * OWNED)
        window = 0 if full else layer.WINDOW
        w13, s13 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me)[:2]))
        w2, s2 = _swizzle_mxfp4(*(t.to(dev) for t in _raw_experts(me)[2:]))
        expert_ops = (
            w13, s13, w2, s2,
            w13.stride(0), w13.stride(2), s13.stride(0), s13.stride(2),
            w2.stride(0), w2.stride(2), s2.stride(0), s2.stride(2),
        )  # fmt: skip
        for launch in range(launches):
            plan = plans[launch]
            sh = _shared(launch, length, rows)
            if hand and launch > 0:
                # The projection that launch 0 handed on is of its output.
                sh["a_in"] = prev_a_out.cpu()
            w_next = (
                _rank_weights(me, _shared(launch + 1, length, rows)["pages"], kv)[
                    "w_qkvg"
                ].to(dev)
                if hand and launch < launches - 1
                else None
            )
            end = length + rows - 1
            cs = ref.rope_rows(0, end + 1)
            w = _rank_weights(me, sh["pages"], kv)
            k_cache, v_cache = w["k_cache"].to(dev), w["v_cache"].to(dev)
            positions = torch.arange(length - 1, end)
            slots = sh["table"][positions // PAGE].long() * PAGE + positions % PAGE
            h_next = torch.empty(rows, HIDDEN, device=dev)
            a_out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            attn_ops = (
                w["w_qkvg"].to(dev),
                sh["a_in"].to(dev),
                (positions + 1).to(torch.int32).to(dev),
                slots.to(torch.int32).to(dev),
                sh["table"][None].to(dev),
                k_cache,
                v_cache,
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
                w["w_pool"].to(dev),
                sh["pre_exp_gain"].to(dev),
                sh["pen_gain"].to(dev),
                w["w_post"].to(dev),
                sh["post_gain"].to(dev),
                sh["alpha2"][own].to(dev),
                sh["beta2"].to(dev),
                sh["in_gain"].to(dev),
                h_next,
                a_out,
            )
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
            hp_own = torch.stack(
                [
                    payloads(scratch, plan, "hp", OWNED, tag, row=r)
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
                wr = w if r == me else _rank_weights(r, sh["pages"], kv)
                qkvg = (sh["a_in"].float() @ wr["w_qkvg"].float().T).to(torch.bfloat16)
                z = _z(
                    qkvg, wr["k_cache"], wr["v_cache"], sh["table"], length, window,
                    cs[length - 1 :],
                )  # fmt: skip
                b = b + (z.float() @ wr["w_o"].float().T).to(torch.bfloat16).float()
            hp, u, _ = _boundary(
                sh, "1", sh["h"], b.to(torch.bfloat16), None, sh["pre_gain"]
            )
            assert _rel_rms(kernel_hp, hp) < 2**-8, _rel_rms(kernel_hp, hp)
            u = u.float()
            w_pool = torch.cat(
                [_rank_weights(r, sh["pages"], kv)["w_pool"] for r in range(WORLD)]
            )
            want_pooled = u.to(torch.bfloat16).float() @ w_pool.float().T
            assert _rel_rms(pooled, want_pooled) < 2**-7, _rel_rms(pooled, want_pooled)
            logits = (u.double() @ sh["router"].double().T) * 0.17677669529663687
            want_ids, want_w = torch_grouped_sigmoid_topk(
                logits, sh["bias"], 8, 1, 1, 1.0
            )
            assert torch.equal(ids.sort(1).values, want_ids.long().sort(1).values)
            order = torch.argsort(want_ids.long(), 1)
            got_w = route_w.gather(1, torch.argsort(ids, 1))
            torch.testing.assert_close(
                got_w, want_w.float().gather(1, order), rtol=2**-10, atol=0
            )

            # The experts from the kernel's pooled rows and picks.
            routes = torch.zeros(rows, TOP_K, POOLED)
            for r in range(WORLD):
                routes += (
                    ref.expert_partials_of(
                        _raw_experts(r), pooled.to(dev), sh["pre_exp_gain"],
                        ids.to(dev),
                    )
                    .float()
                    .cpu()
                )  # fmt: skip
            w_post = torch.cat(
                [_rank_weights(r, sh["pages"], kv)["w_post"] for r in range(WORLD)]
            )
            for t in range(rows):
                p = routes[t].to(torch.bfloat16).float() * sh["pen_gain"]
                p = p * torch.rsqrt(p.pow(2).mean(1, keepdim=True) + 1e-8)
                combined = (p * route_w[t][:, None]).sum(0).to(torch.bfloat16)
                y = (combined.float() @ w_post.float().T).to(torch.bfloat16)
                h2, _, a = _boundary(
                    sh, "2", kernel_hp[t : t + 1], y[None], sh["post_gain"],
                    sh["in_gain"],
                )  # fmt: skip
                # The expert outputs carry MXFP4 flips of the kernel's own
                # quantization: a few BF16 steps of RMS.
                err = _rel_rms(kernel_h2[t], h2[0])
                assert err < 2**-6, (t, err)
                err = _rel_rms(a_out[t].cpu(), a[0])
                assert err < 2**-6, (t, err)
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
        args=(port, full, rows, length, hand, fp8),
        nprocs=WORLD,
        join=True,
    )


def test_one_row_refuses_the_hand_off():
    with pytest.raises(ValueError, match="past one row"):
        layer.layer_plan(
            world=WORLD,
            full=False,
            rows=1,
            chain=1,
            proj_in=True,
            proj_out=False,
            next_full=False,
        )


@pytest.mark.parametrize("rows, chain", [(4, 2), (8, 4), (8, 8), (16, 8), (16, 16)])
def test_sliding_attention_of_two_requests_stays_off_the_gate_ctas(rows, chain):
    # A hand-off launch places the gate's weight stream before attention on
    # its CTAs: up to two requests, a sliding layer's attention tasks keep
    # off them, so its merge does not wait on splits started late.
    plan = layer.layer_plan(
        world=WORLD,
        full=False,
        rows=rows,
        chain=chain,
        proj_in=True,
        proj_out=True,
        next_full=False,
    )
    stages = {st.name: st for st in plan.stages}
    gate = {(stages["gate"].base + t) % plan.grid for t in range(stages["gate"].tasks)}
    attn = stages["attn"]
    assert attn.tasks == rows // chain * KV_HEADS * attention.sliding_splits(
        rows, chain
    )
    assert not gate & {(attn.base + t) % plan.grid for t in range(attn.tasks)}


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rows, chain", [(1, 1), (8, 4), (16, 8), (16, 16)])
def test_kernel_takes_its_split_count_from_the_plan(full, rows, chain):
    # The kernel has no split-count argument: a launcher cannot pass one the
    # plan's attn tasks were not laid out for (the merge would poll splits
    # no task writes).
    plan = layer.layer_plan(
        world=WORLD,
        full=full,
        rows=rows,
        chain=chain,
        proj_in=rows > 1,
        proj_out=rows > 1,
        next_full=False,
    )
    want = attention.FULL_SPLITS if full else attention.sliding_splits(rows, chain)
    assert attention.plan_splits(plan.key) == want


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
