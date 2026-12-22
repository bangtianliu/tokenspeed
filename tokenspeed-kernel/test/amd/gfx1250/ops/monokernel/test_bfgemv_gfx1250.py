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
"""The gfx1250 monokernel BF16 expert GEMV steps (``ops/gfx1250/monokernel/
bfgemv.py``) against the regular BF16 expert stages
(``tokenspeed_kernel/ops/moe/_triton/bf16.py``), bit for bit: an expert's
SwiGLU intermediate (stage 1) and its down projection (stage 2) of the rows
that picked it."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe._triton import bf16  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.common import _routing  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import bfgemv  # noqa: E402


@gluon.jit
def _chain(desc, w_ring, x_smem, n0, STEPS: gl.constexpr, BK: gl.constexpr):
    """Rows times weight rows ``n0 ..`` over all ``STEPS`` steps, issued and
    waited as a stage does (one load a step, ``BUFFERS - 1`` ahead)."""
    AHEAD: gl.constexpr = w_ring.shape[0] - 1
    for a in gl.static_range(AHEAD):
        bfgemv.issue_step(desc, w_ring, n0, a * BK, a)
    acc = bfgemv.zeros(w_ring)
    for t in range(STEPS):
        bfgemv.wait_step(gl.minimum(STEPS - 1 - t, AHEAD - 1), AHEAD, 1)
        if t + AHEAD < STEPS:
            bfgemv.issue_step(
                desc, w_ring, n0, (t + AHEAD) * BK, (t + AHEAD) % w_ring.shape[0]
            )
        acc = bfgemv.mma_step(acc, x_smem, w_ring, t, t % w_ring.shape[0])
    return acc


@gluon.jit
def _store_rows(x, x_smem, rows, K: gl.constexpr, BK: gl.constexpr):
    bl: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [gl.num_warps(), 1], [1, 0])
    r = gl.arange(0, 16, gl.SliceLayout(1, bl))[:, None]
    c = gl.arange(0, BK, gl.SliceLayout(0, bl))[None, :]
    for t in gl.static_range(K // BK):
        v = gl.load(x + r * K + t * BK + c, mask=(r < rows) & (c >= 0), other=0.0)
        x_smem.index(t).store(v)
    gl.barrier()


# The expert and row count are runtime values, as in a stage.
@gluon.jit(do_not_specialize=["expert", "rows"])
def stage1_kernel(
    x,
    w13,
    out,
    expert,
    rows,
    INTER: gl.constexpr,
    K: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    BUFFERS: gl.constexpr,
):
    """Columns ``BN`` at axis 0 of expert ``expert``'s intermediate: its
    gate rows and its up rows (``INTER`` apart) over all of K, then
    ``silu(gate) * up`` rounded to BF16."""
    n0 = gl.program_id(0) * BN
    e = expert.to(gl.int64)
    desc = bfgemv.weight_descriptor(w13 + e * (2 * INTER * K), 2 * INTER, K, K, BN, BK)
    w_ring = bfgemv.ring(BN, BK, BUFFERS)
    x_smem = bfgemv.row_buffer(BK, K // BK)
    _store_rows(x, x_smem, rows, K, BK)
    gate = _chain(desc, w_ring, x_smem, n0, K // BK, BK)
    up = _chain(desc, w_ring, x_smem, INTER + n0, K // BK, BK)
    h = bfgemv.silu_mul(gate, up).to(gl.bfloat16)
    ri, ci = bfgemv.result_indices(h)
    gl.store(out + ri[:, None] * INTER + n0 + ci[None, :], h, mask=(ri < rows)[:, None])


@gluon.jit(do_not_specialize=["expert", "rows"])
def stage2_kernel(
    h,
    w2,
    out,
    expert,
    rows,
    HIDDEN: gl.constexpr,
    K: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    BUFFERS: gl.constexpr,
):
    """Columns ``BN`` at axis 0 of expert ``expert``'s down projection of
    the rows' BF16 intermediates (``K`` of them), rounded to BF16."""
    n0 = gl.program_id(0) * BN
    e = expert.to(gl.int64)
    desc = bfgemv.weight_descriptor(w2 + e * (HIDDEN * K), HIDDEN, K, K, BN, BK)
    w_ring = bfgemv.ring(BN, BK, BUFFERS)
    x_smem = bfgemv.row_buffer(BK, K // BK)
    _store_rows(h, x_smem, rows, K, BK)
    acc = _chain(desc, w_ring, x_smem, n0, K // BK, BK).to(gl.bfloat16)
    ri, ci = bfgemv.result_indices(acc)
    gl.store(
        out + ri[:, None] * HIDDEN + n0 + ci[None, :], acc, mask=(ri < rows)[:, None]
    )


def _regular(x, w13, w2, topk_ids):
    """The regular BF16 expert stages, as a decode step runs them: each
    route's intermediate (stage 1) and output row (stage 2)."""
    tokens, hidden = x.shape
    experts, twice_inter, _ = w13.shape
    inter = twice_inter // 2
    top_k = topk_ids.shape[1]
    route_ids, counts = _routing(topk_ids, experts, 0)
    intermediate = torch.empty(tokens * top_k, inter, device="cuda", dtype=x.dtype)
    bf16._stage1_kernel[(2 * 256,)](
        x,
        w13,
        intermediate,
        route_ids,
        counts,
        tokens,
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=experts,
        top_k=top_k,
        situ_beta=1.0,
        situ_linear_beta=1.0,
        ACTIVATION="silu",
        HAS_LINEAR_BETA=False,
        ROUND_GEMM_OUTPUTS=False,
        BLOCK_M=16,
        BLOCK_N=128,
        BLOCK_K=64,
        EXPERT_BLOCK=256,
        num_warps=8,
        num_stages=4,
        enable_fp_fusion=True,
    )
    outputs = bf16._route_outputs(
        x, w13, w2, topk_ids, "silu", 1.0, None, 0, False
    ).view(tokens * top_k, hidden)
    return intermediate, outputs


# Muse Spark's BF16 expert layers per rank: 256 experts, hidden 4096, the
# intermediate 4096 split over the TP group (512 at TP8, 1024 at TP4).
@pytest.mark.parametrize("inter", [512, 1024])
@pytest.mark.parametrize("tokens", [1, 8, 16])
def test_bf16_expert_steps_match_the_regular_stages_bitwise(inter, tokens):
    hidden, experts, top_k = 4096, 256, 8
    g = torch.Generator().manual_seed(tokens * 131 + inter)
    x = (torch.randn(tokens, hidden, generator=g) * 2).to(torch.bfloat16).cuda()
    w13 = (
        (torch.randn(experts, 2 * inter, hidden, generator=g) / 32)
        .to(torch.bfloat16)
        .cuda()
    )
    w2 = (
        (torch.randn(experts, hidden, inter, generator=g) / 16)
        .to(torch.bfloat16)
        .cuda()
    )
    topk_ids = torch.stack(
        [torch.randperm(experts, generator=g)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    # Make one expert every row's pick, so a task's 16 WMMA rows hold real rows.
    topk_ids[:, 0] = 7
    topk_ids = topk_ids.cuda()
    intermediate, outputs = _regular(x, w13, w2, topk_ids)
    for expert in sorted({7, int(topk_ids[0, 1]), int(topk_ids[-1, -1])}):
        tok, pick = (topk_ids == expert).nonzero(as_tuple=True)
        routes = tok * top_k + pick
        # The task multiplies every row of the launch, as a slot does; only
        # the rows that picked the expert are compared.
        h = torch.empty(16, inter, device="cuda", dtype=torch.bfloat16)
        stage1_kernel[(inter // 128,)](
            x, w13, h, expert, tokens, inter, hidden, 128, 128, 4, num_warps=8
        )
        assert torch.equal(h[tok], intermediate[routes]), expert
        # Stage 2 of those rows' intermediates (as ex2 gathers them).
        rows_h = intermediate[routes].contiguous()
        y = torch.empty(16, hidden, device="cuda", dtype=torch.bfloat16)
        stage2_kernel[(hidden // 128,)](
            rows_h,
            w2,
            y,
            expert,
            rows_h.shape[0],
            hidden,
            inter,
            128,
            128,
            4,
            num_warps=8,
        )
        assert torch.equal(y[: rows_h.shape[0]], outputs[routes]), expert
