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

"""Deferred finalize of the gfx1250 MXFP4 MoE: unweighted route rows in token
order, as Muse Spark's routed RMSNorm sum consumes them."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.activation import deinterleave_gate_up, swiglu
from tokenspeed_kernel.numerics.torch.moe import DequantizedExperts, torch_moe_experts
from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_mxfp4,
    fake_quantize_mxfp4_even,
)
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.quantization import quantize_mxfp4
from utils import is_cdna5, make_mxfp4_moe_weights

if not is_cdna5():
    pytest.skip("gfx1250 is required for the CDNA5 MXFP4 MoE", allow_module_level=True)

# Muse Spark Open routed experts at MoE TP4 / EP1.
NUM_EXPERTS = 256
HIDDEN = 4096
ISPP = 1024
TOP_K = 8


def _plan() -> dict:
    return moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        requires_deferred_finalize=True,
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=ISPP,
        hidden=HIDDEN,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        internal_activation_dtype="mxfp4",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="gluon",
    )


def _module(raw: dict[str, torch.Tensor]) -> torch.nn.Module:
    module = torch.nn.Module()
    module.w13_input_layout = "interleaved"
    for name, key in (
        ("w13_weight", "w13_weight"),
        ("w13_weight_scale", "w13_scale"),
        ("w2_weight", "w2_weight"),
        ("w2_weight_scale", "w2_scale"),
    ):
        setattr(
            module, name, torch.nn.Parameter(raw[key].clone(), requires_grad=False)
        )
    return module


def _routes(num_tokens: int, generator: torch.Generator):
    """Distinct experts a token, with sigmoid-like positive weights."""
    scores = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=generator)
    weights, ids = torch.topk(scores, TOP_K, dim=-1)
    return weights.float().contiguous(), ids.to(torch.int32).contiguous()


def _reference_route(hidden_states, raw, topk_ids, slot: int) -> torch.Tensor:
    """Route ``slot`` of every token: SiLU experts on MXFP4 activations."""
    one_hot = torch.zeros(topk_ids.shape, device="cuda", dtype=torch.float32)
    one_hot[:, slot] = 1.0

    def dequantize_input(x: torch.Tensor) -> torch.Tensor:
        packed, scale = quantize_mxfp4(x, scale_layout="linear", solution="triton")
        return dequantize_mxfp4(packed, scale).to(torch.bfloat16)

    return torch_moe_experts(
        hidden_states,
        DequantizedExperts(dequantize_mxfp4, raw["w13_weight"], raw["w13_scale"]),
        DequantizedExperts(dequantize_mxfp4, raw["w2_weight"], raw["w2_scale"]),
        topk_ids,
        one_hot,
        activation=lambda gate_up: swiglu(
            deinterleave_gate_up(gate_up), alpha=1.0, limit=None, beta=0.0
        ),
        w13_bias=None,
        w2_bias=None,
        quantize_input=dequantize_input,
        quantize_intermediate=fake_quantize_mxfp4_even,
        round_expert_output=torch.Tensor.bfloat16,
        first_expert=0,
    ).to(torch.bfloat16)


# 1 and 8 rows take the decode kernels, 300 the prefill kernels.
@pytest.mark.parametrize("num_tokens", [1, 8, 300])
def test_gluon_mxfp4_deferred_routes_gfx1250(num_tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4096 + num_tokens)
    raw = make_mxfp4_moe_weights(NUM_EXPERTS, HIDDEN, ISPP, generator)
    plan = _plan()
    # A layer that finalizes its own routes selects this kernel under
    # --moe-backend gluon.
    assert plan["apply_kernel_name"] == "gluon_mxfp4_gfx1250_precomputed_moe_apply"
    assert plan["supports_deferred_finalize"]
    assert plan["deferred_output_is_token_order"]
    module = _module(raw)
    moe_process_weights(plan, module)

    hidden_states = torch.randn(
        num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    topk_weights, topk_ids = _routes(num_tokens, generator)

    routes, route_weights, route_map = moe_apply(
        plan,
        hidden_states,
        module,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        do_finalize=False,
    )
    finalized = moe_apply(
        plan,
        hidden_states,
        module,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        do_finalize=True,
    )
    torch.cuda.synchronize()

    assert route_map is None
    assert routes.shape == (num_tokens * TOP_K, HIDDEN)
    assert routes.dtype == torch.bfloat16
    torch.testing.assert_close(route_weights, topk_weights, atol=0, rtol=0)

    # The finalized output is the routes' weighted sum in slot order, in FP32
    # with one BF16 rounding, so the deferred rows are the same routes.
    rows = routes.view(num_tokens, TOP_K, HIDDEN).float()
    summed = torch.zeros(num_tokens, HIDDEN, device="cuda", dtype=torch.float32)
    for slot in range(TOP_K):
        summed += rows[:, slot] * topk_weights[:, slot, None]
    # One BF16 ulp: FMA contraction may move the FP32 sum across a rounding tie.
    torch.testing.assert_close(finalized, summed.bfloat16(), atol=1e-3, rtol=8e-3)

    # Row token * top_k + slot holds that route.
    for slot in (0, TOP_K - 1):
        expected = _reference_route(hidden_states, raw, topk_ids, slot)
        assert torch.count_nonzero(expected).item() > 0
        torch.testing.assert_close(
            routes.view(num_tokens, TOP_K, HIDDEN)[:, slot],
            expected,
            atol=2e-2,
            rtol=2e-2,
        )
