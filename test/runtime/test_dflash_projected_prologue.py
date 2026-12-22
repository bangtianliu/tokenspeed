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

"""The drafter's attention projects and runs its prologue as one
``projected_gqa_prologue``: fused only where its projection is plain ``mm``,
and bit for bit the regular ``qkv_proj`` then prologue either way."""

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    gqa_prologue,
    projected_gqa_prologue,
    projected_gqa_prologue_kernel,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import kernel_override

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import dflash as dflash_model
from tokenspeed.runtime.utils.env import global_server_args_dict

_CDNA5 = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_cdna5),
    reason="requires AMD gfx1250 (CDNA5) GPU",
)

FUSED = "gluon_projected_gqa_prologue_gfx1250"
COMPOSITE = "composite_projected_gqa_prologue"


def _config():
    # The block drafter's attention: 64 query and 8 KV heads of 128 over 8192.
    return SimpleNamespace(
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        max_position_embeddings=4096,
    )


def _attention(tp_size: int, tp_rank: int, *, numerics: str | None = None):
    # The mapping only carries the attention shard; no collective runs here.
    mapping = SimpleNamespace(
        attn=SimpleNamespace(
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=None if tp_size == 1 else tuple(range(tp_size)),
        )
    )
    args = {} if numerics is None else {"numerics": numerics}
    # As the model loader builds the drafter: BF16 parameters, FP32 RoPE table.
    # A batch-invariant layer plans its GEMM at construction; the plan is not
    # what these tests read.
    with (
        mock.patch.dict(global_server_args_dict, args),
        mock.patch(
            "tokenspeed.runtime.layers.dense.unquant.plan_dense_gemm",
            return_value=object(),
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        return dflash_model.DFlashAttention(_config(), mapping, layer_id=0)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (4, 1), (8, 3)])
def test_the_projection_names_the_layers_shard(tp_size: int, tp_rank: int):
    layer = _attention(tp_size, tp_rank)
    x = torch.zeros(8, 8192, dtype=layer.qkv_proj.weight.dtype)
    projection = layer.qkv_projection(x)
    heads = 64 // tp_size + 2 * max(1, 8 // tp_size)
    assert projection.weight is layer.qkv_proj.weight
    assert tuple(projection.weight.shape) == (heads * 128, 8192)
    assert projection.hidden is x


def test_a_gemm_override_makes_the_projection_not_plain():
    layer = _attention(8, 3)
    x = torch.zeros(8, 8192, dtype=layer.qkv_proj.weight.dtype)
    assert layer.qkv_projection(x).plain_mm
    with kernel_override("gemm", "mm", "gluon_mm_a16w16_gfx1250"):
        assert not layer.qkv_projection(x).plain_mm


def test_batch_invariant_numerics_make_the_projection_not_plain():
    layer = _attention(8, 3, numerics=next(iter(BITWISE_ENVELOPES)))
    assert layer.qkv_proj.quant_method.batch_invariant
    x = torch.zeros(8, 8192, dtype=layer.qkv_proj.weight.dtype)
    assert not layer.qkv_projection(x).plain_mm


def _served(layer, m: int, *, seed: int):
    """Random weights in the real layer and a decode batch of ``m`` rows."""
    device = torch.device("cuda")
    layer = layer.to(device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        layer.qkv_proj.weight.copy_(
            torch.randn(layer.qkv_proj.weight.shape, device=device, generator=g) * 0.02
        )
        layer.q_norm.weight.copy_(
            1 + 0.1 * torch.randn(128, device=device, generator=g)
        )
        layer.k_norm.weight.copy_(
            1 + 0.1 * torch.randn(128, device=device, generator=g)
        )
    hidden = torch.randn(m, 8192, device=device, generator=g).to(
        layer.qkv_proj.weight.dtype
    )
    positions = torch.randint(0, 4096, (m,), device=device, generator=g)
    slots = torch.randperm(1024, device=device, generator=g)[:m]
    return layer, hidden, positions, slots


def _cache(layer, slots):
    k = torch.zeros(
        64, 16, layer.num_kv_heads, 128, dtype=torch.bfloat16, device=slots.device
    )
    return HeadKVCache(k_cache=k, v_cache=torch.zeros_like(k), scales=None, slots=slots)


def _projected(layer, hidden, positions, cache):
    norm, rotary = layer.attn._steps(positions)
    projection = layer.qkv_projection(hidden)
    kwargs = dict(
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=hidden.dtype,
        return_kv=False,
        solution=None,
        override=None,
    )
    name = projected_gqa_prologue_kernel(projection, **kwargs)
    return name, projected_gqa_prologue(projection, **kwargs)


def _regular(layer, hidden, positions, cache):
    """The served path before the projected prologue: qkv_proj, split, prologue."""
    norm, rotary = layer.attn._steps(positions)
    qkv, _ = layer.qkv_proj(hidden)
    q, k, v = qkv.split([layer.q_size, layer.kv_size, layer.kv_size], dim=-1)
    return gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=hidden.dtype,
        return_kv=False,
        solution=None,
        override=None,
    )


def _same_bytes(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@_CDNA5
@pytest.mark.parametrize("tp_size,tp_rank", [(8, 3), (4, 1)])
@pytest.mark.parametrize("m", [8, 16, 32, 64, 128])
def test_the_drafter_prologue_is_the_served_path_bit_for_bit(tp_size, tp_rank, m):
    layer, hidden, positions, slots = _served(_attention(tp_size, tp_rank), m, seed=m)
    fused_cache, regular_cache = _cache(layer, slots), _cache(layer, slots)
    name, fused = _projected(layer, hidden, positions, fused_cache)
    regular = _regular(layer, hidden, positions, regular_cache)
    # The registry takes the one launch where it measured faster.
    assert name == (FUSED if m <= 16 else COMPOSITE)
    assert _same_bytes(fused.q, regular.q)
    assert _same_bytes(fused_cache.k_cache, regular_cache.k_cache)
    assert _same_bytes(fused_cache.v_cache, regular_cache.v_cache)


@_CDNA5
def test_a_gemm_override_keeps_the_regular_projection():
    layer, hidden, positions, slots = _served(_attention(8, 3), 8, seed=5)
    with kernel_override("gemm", "mm", "gluon_mm_a16w16_gfx1250"):
        overridden_cache, regular_cache = _cache(layer, slots), _cache(layer, slots)
        name, overridden = _projected(layer, hidden, positions, overridden_cache)
        regular = _regular(layer, hidden, positions, regular_cache)
    assert name == COMPOSITE
    assert _same_bytes(overridden.q, regular.q)
    assert _same_bytes(overridden_cache.k_cache, regular_cache.k_cache)
