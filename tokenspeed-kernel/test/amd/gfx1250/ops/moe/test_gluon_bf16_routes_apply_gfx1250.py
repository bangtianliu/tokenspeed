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

"""BF16 experts that defer their finalize, under solution="gluon" on gfx1250."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.activation import torch_silu_and_mul
from tokenspeed_kernel.numerics.torch.moe import torch_moe_experts
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

# Muse Spark Open's BF16 first and last MoE layers at MoE TP4 / EP1.
NUM_EXPERTS = 256
HIDDEN = 4096
ISPP = 1024
TOP_K = 8


@pytest.mark.parametrize("num_tokens", [1, 8, 96])
def test_gluon_bf16_routes_apply_gfx1250(num_tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(num_tokens)
    plan = moe_plan(
        "bf16",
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
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="gluon",
    )
    assert plan["apply_kernel_name"] == "gluon_bf16_routes_moe_apply"
    assert plan["deferred_output_is_token_order"]

    w = torch.nn.Module()
    w.w13_weight = (
        torch.randn(
            NUM_EXPERTS, 2 * ISPP, HIDDEN, device="cuda", generator=generator
        ).bfloat16()
        * 0.03
    )
    w.w2_weight = (
        torch.randn(
            NUM_EXPERTS, HIDDEN, ISPP, device="cuda", generator=generator
        ).bfloat16()
        * 0.03
    )
    w.top_k = TOP_K
    w.ep_rank = 0
    w.num_local_experts = NUM_EXPERTS
    moe_process_weights(plan, w)

    x = torch.randn(num_tokens, HIDDEN, device="cuda", generator=generator).bfloat16()
    scores = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=generator)
    topk_weights, topk_ids = torch.topk(scores, TOP_K, dim=-1)
    topk_ids = topk_ids.to(torch.int32)

    routes, _, route_map = moe_apply(
        plan,
        x,
        w,
        None,
        topk_weights=topk_weights.float(),
        topk_ids=topk_ids,
        do_finalize=False,
    )
    torch.cuda.synchronize()
    assert route_map is None
    assert routes.shape == (num_tokens * TOP_K, HIDDEN)

    routes = routes.view(num_tokens, TOP_K, HIDDEN)
    for slot in (0, TOP_K - 1):
        one_hot = torch.zeros_like(topk_weights)
        one_hot[:, slot] = 1.0
        expected = torch_moe_experts(
            x,
            w.w13_weight,
            w.w2_weight,
            topk_ids,
            one_hot,
            activation=lambda gate_up: torch_silu_and_mul(gate_up, None),
            w13_bias=None,
            w2_bias=None,
            quantize_input=None,
            quantize_intermediate=None,
            round_expert_output=None,
            first_expert=0,
        )
        torch.testing.assert_close(
            routes[:, slot].float(), expected.float(), atol=2e-2, rtol=2e-2
        )
