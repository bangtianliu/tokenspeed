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

"""gfx1250 projected GQA prologue: the qkv GEMM with the head steps in its
epilogue gives the composite's bytes (``gemm.mm``, then the GQA prologue)."""

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    HeadNorm,
    ProjectedQKV,
    RopeStyle,
    Rotary,
    gqa_prologue,
    projected_gqa_prologue,
    projected_gqa_prologue_kernel,
)
from tokenspeed_kernel.ops.gemm import mm, mm_kernel_name
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as dense_mm
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import DENSE_HEAD_PROLOGUE_GEMMS

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_cdna5),
    reason="requires AMD gfx1250 (CDNA5) GPU",
)

FUSED = "gluon_projected_gqa_prologue_gfx1250"
COMPOSITE = "composite_projected_gqa_prologue"
HEAD_DIM = 128
HIDDEN = 8192
POSITIONS = 4096


def _rope_table(device: torch.device) -> torch.Tensor:
    inv = 1.0 / (
        500000
        ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM)
    )
    freqs = torch.outer(
        torch.arange(POSITIONS, device=device, dtype=torch.float32), inv
    )
    return torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()


def _request(
    m,
    num_q_heads,
    num_kv_heads,
    page_size,
    *,
    seed,
    plain_mm=True,
    round_before_rope=False,
):
    """A projected prologue request and the composite's inputs for it."""
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(seed)
    n = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM
    hidden = torch.randn(m, HIDDEN, device=device, generator=g).to(torch.bfloat16)
    weight = (torch.randn(n, HIDDEN, device=device, generator=g) * 0.02).to(
        torch.bfloat16
    )
    norm = HeadNorm(
        q_weight=(1 + 0.1 * torch.randn(HEAD_DIM, device=device, generator=g)).to(
            torch.bfloat16
        ),
        k_weight=(1 + 0.1 * torch.randn(HEAD_DIM, device=device, generator=g)).to(
            torch.bfloat16
        ),
        weight_offset=0.0,
        eps=1e-5,
        round_before_rope=round_before_rope,
    )
    rotary = Rotary(
        cos_sin_cache=_rope_table(device),
        positions=torch.randint(0, POSITIONS, (m,), device=device, generator=g),
        style=RopeStyle.NEOX,
        mrope=None,
    )
    slots = torch.randperm(64 * 16, device=device, generator=g)[:m]
    projection = ProjectedQKV(
        hidden=hidden, weight=weight, project=lambda x: mm(x, weight), plain_mm=plain_mm
    )
    return projection, norm, rotary, slots


def _cache(num_kv_heads, page_size, slots):
    shape = (64 * 16 // page_size, page_size, num_kv_heads, HEAD_DIM)
    if page_size == 1:
        shape = (64 * 16, num_kv_heads, HEAD_DIM)
    k = torch.zeros(shape, dtype=torch.bfloat16, device=slots.device)
    return HeadKVCache(k_cache=k, v_cache=torch.zeros_like(k), scales=None, slots=slots)


def _fused(projection, norm, rotary, cache):
    """The fused kernel on its own, past the rows the registry selects it for:
    the kernel's bytes hold at every row count."""
    from tokenspeed_kernel.registry import KernelRegistry

    return KernelRegistry.get().get_impl(FUSED)(
        projection=projection,
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=torch.bfloat16,
        return_kv=False,
        enable_pdl=False,
    )


def _run(projection, norm, rotary, cache, override):
    return projected_gqa_prologue(
        projection,
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=torch.bfloat16,
        return_kv=False,
        solution=None,
        override=override,
    )


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 1), (16, 2)])
# Up to 64 rows mm takes the decode GEMV (one row may take the row-CTA GEMV),
# past that gluon_mm_a16w16_gfx1250's decode tiles.
@pytest.mark.parametrize("m", [1, 3, 8, 16, 17, 32, 40, 64, 65, 128, 256])
@pytest.mark.parametrize("page_size", [1, 16])
def test_the_fused_prologue_gives_the_composites_bytes(
    m, num_q_heads, num_kv_heads, page_size
):
    projection, norm, rotary, slots = _request(
        m, num_q_heads, num_kv_heads, page_size, seed=m * 131 + num_q_heads
    )
    composite_cache = _cache(num_kv_heads, page_size, slots)
    fused_cache = _cache(num_kv_heads, page_size, slots)
    selected = projected_gqa_prologue_kernel(
        projection,
        norm=norm,
        rotary=rotary,
        cache=fused_cache,
        query_dtype=torch.bfloat16,
        return_kv=False,
        solution=None,
        override=None,
    )
    # Selected up to 16 rows (measured), where mm runs a GEMM whose bytes the
    # epilogue repeats.
    gemm = mm_kernel_name(projection.hidden, projection.weight)
    served = m <= 16 and gemm in DENSE_HEAD_PROLOGUE_GEMMS
    assert selected == (FUSED if served else COMPOSITE)
    if m in (8, 16):
        assert selected == FUSED
    if gemm not in DENSE_HEAD_PROLOGUE_GEMMS:
        pytest.skip(f"mm runs {gemm}, whose bytes the epilogue does not repeat")
    reference = _run(projection, norm, rotary, composite_cache, COMPOSITE)
    fused = _fused(projection, norm, rotary, fused_cache)
    assert fused.k is None and fused.v is None
    assert torch.equal(_bits(fused.q), _bits(reference.q))
    assert torch.equal(_bits(fused_cache.k_cache), _bits(composite_cache.k_cache))
    assert torch.equal(_bits(fused_cache.v_cache), _bits(composite_cache.v_cache))


def test_the_composite_is_the_projection_then_the_gqa_prologue():
    """The reference the fused bytes are held to is the regular path's steps."""
    projection, norm, rotary, slots = _request(8, 8, 1, 16, seed=7)
    composite_cache = _cache(1, 16, slots)
    regular_cache = _cache(1, 16, slots)
    reference = _run(projection, norm, rotary, composite_cache, COMPOSITE)
    q, k, v = projection.project(projection.hidden).split([1024, 128, 128], dim=-1)
    regular = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=regular_cache,
        query_dtype=torch.bfloat16,
        return_kv=False,
        solution=None,
        override=None,
    )
    assert torch.equal(_bits(reference.q), _bits(regular.q))
    assert torch.equal(_bits(composite_cache.k_cache), _bits(regular_cache.k_cache))
    assert torch.equal(_bits(composite_cache.v_cache), _bits(regular_cache.v_cache))


@pytest.mark.parametrize(
    "change",
    ["not_plain_mm", "return_kv", "round_before_rope", "fp8_query", "large_m"],
)
def test_requests_the_fused_epilogue_cannot_serve_take_the_composite(change):
    m = 600 if change == "large_m" else 8
    projection, norm, rotary, slots = _request(
        m,
        8,
        1,
        16,
        seed=3,
        plain_mm=change != "not_plain_mm",
        round_before_rope=change == "round_before_rope",
    )
    selected = projected_gqa_prologue_kernel(
        projection,
        norm=norm,
        rotary=rotary,
        cache=_cache(1, 16, slots),
        query_dtype=torch.float8_e4m3fn if change == "fp8_query" else torch.bfloat16,
        return_kv=change == "return_kv",
        solution=None,
        override=None,
    )
    assert selected == COMPOSITE


def test_batch_sizes_do_not_recompile_the_fused_kernel():
    def launch(m, seed):
        projection, norm, rotary, slots = _request(m, 8, 1, 16, seed=seed)
        _fused(projection, norm, rotary, _cache(1, 16, slots))

    # One launch per tile class warms its specialization; within a class the
    # row and slot counts and the cache pointers are runtime arguments.
    for m in (8, 32, 64, 128):
        launch(m, 0)
    with assert_no_triton_compile(dense_mm._wmma_tdm_dense_kernel):
        for m in (2, 5, 9, 16, 17, 24, 31, 40, 63, 80, 127):
            launch(m, m)


@pytest.mark.parametrize("m", [1, 8, 16, 32, 64, 65, 128, 512])
def test_mm_kernel_name_names_the_kernel_mm_runs(m):
    from tokenspeed_kernel.registry import KernelRegistry

    g = torch.Generator(device="cuda").manual_seed(m)
    a = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    b = (torch.randn(1280, HIDDEN, device="cuda", generator=g) * 0.02).to(
        torch.bfloat16
    )
    name = mm_kernel_name(a, b)
    impl = KernelRegistry.get().get_impl(name)
    by_name = (
        impl(a, b)
        if KernelRegistry.get().get_by_name(name).mode == "mv"
        else impl(a, b, None, None, torch.bfloat16, alpha=None, block_size=None)
    )
    assert torch.equal(_bits(mm(a, b)), _bits(by_name))


def test_mm_kernel_name_answers_for_batched_activations():
    """mm takes [B, S, K] activations (vision-tower linears) past the WMMA
    GEMMs; the name names that kernel, and the fused prologue never sees it."""
    from tokenspeed_kernel.registry import KernelRegistry

    g = torch.Generator(device="cuda").manual_seed(5)
    a = torch.randn(2, 40, 4096, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.randn(1024, 4096, device="cuda", generator=g).to(torch.bfloat16)
    name = mm_kernel_name(a, b)
    assert name not in DENSE_HEAD_PROLOGUE_GEMMS
    impl = KernelRegistry.get().get_impl(name)
    by_name = impl(a, b, None, None, torch.bfloat16, alpha=None, block_size=None)
    assert torch.equal(_bits(mm(a, b)), _bits(by_name))
