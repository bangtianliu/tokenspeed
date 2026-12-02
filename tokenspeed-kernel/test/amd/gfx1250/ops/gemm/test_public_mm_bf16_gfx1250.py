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

"""Public BF16 ``gemm.mm`` on gfx1250: decode-sized projections run the WMMA GEMM."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _gemm_format_signature,
    _mm_traits,
    mm,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_gfx1250,
)


def _selected(A: torch.Tensor, B: torch.Tensor) -> str:
    m, k = A.shape
    n = B.shape[0]
    traits = _mm_traits(
        A,
        B,
        None,
        None,
        M=m,
        N=n,
        K=k,
        b_layout="NK",
        out=None,
        out_dtype=torch.bfloat16,
        alpha=None,
        quant=None,
        block_size=None,
        enable_pdl=False,
    )
    signature = _gemm_format_signature(A, B, None, None, torch.bfloat16, None, None)
    return select_kernel("gemm", "mm", signature, traits=traits).name


def _operands(m: int, n: int, k: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    A = torch.randn(m, k, device="cuda", generator=generator).to(torch.bfloat16)
    B = torch.randn(n, k, device="cuda", generator=generator).to(torch.bfloat16)
    return A, B


# Muse Spark TP4/TP8 decode projections (qkv+gate, pre/post expert, o_proj).
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 4608, 8192),
        (104, 1024, 8192),
        (128, 8192, 4096),
        (160, 4608, 8192),
        (320, 2304, 8192),
        (37, 8192, 1024),
        (200, 8192, 2048),
        (320, 8192, 4096),
        (129, 256, 4096),
    ],
)
def test_decode_projection_runs_wmma_gemm_and_matches_reference(m, n, k) -> None:
    A, B = _operands(m, n, k, seed=m + n + k)
    assert _selected(A, B) == "gluon_mm_a16w16_gfx1250"
    # Single rows may take a registered mv kernel first; the rest run the
    # selected GEMM itself.
    out = mm(A, B)
    if m > 1:
        assert torch.equal(out, gluon_mm_a16w16_gfx1250(A, B, torch.bfloat16))
    expected = A.float() @ B.float().T
    # FP32 accumulation rounded once to BF16.
    torch.testing.assert_close(
        out.float(), expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item()
    )


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        # LM-head shards, where hipBLASLt was as fast or faster; large
        # batches; K off the 128-value tiles.
        (104, 50512, 8192),
        (64, 16384, 8192),
        (1024, 4608, 8192),
        (8, 4608, 8000),
    ],
)
def test_projections_outside_the_measured_envelope_keep_torch(m, n, k) -> None:
    A, B = _operands(m, n, k, seed=1)
    assert _selected(A, B) != "gluon_mm_a16w16_gfx1250"


def test_batched_activations_keep_torch() -> None:
    """A [B, S, K] activation (vision-tower linears) is not routed to the
    [M, K]-only WMMA GEMM; mm keeps its leading dimensions."""
    generator = torch.Generator(device="cuda").manual_seed(5)
    A = torch.randn(2, 40, 4096, device="cuda", generator=generator).to(torch.bfloat16)
    B = torch.randn(1024, 4096, device="cuda", generator=generator).to(torch.bfloat16)
    out = mm(A, B)
    assert out.shape == (2, 40, 1024)
    expected = A.float() @ B.float().T
    torch.testing.assert_close(
        out.float(), expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item()
    )


def test_alpha_and_strided_weights_are_not_selected() -> None:
    A, B = _operands(16, 1024, 8192, seed=3)
    with_alpha = mm(A, B, alpha=torch.tensor(0.5, device="cuda"))
    torch.testing.assert_close(
        with_alpha.float(), 0.5 * mm(A, B).float(), rtol=1e-2, atol=1e-2
    )
    # A KN weight view: the WMMA GEMM needs contiguous [N, K].
    out = mm(A, B.T.contiguous().T)
    torch.testing.assert_close(out.float(), mm(A, B).float(), rtol=1e-2, atol=1e-1)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        # Split 128 x 64 tiles (65 to 128 rows), 64-row tiles widening to 128
        # columns and 128 rows (129 to 320), ragged last row tiles.
        (65, 1024, 8192),
        (127, 4608, 8192),
        (129, 2304, 8192),
        (200, 4608, 8192),
        (320, 8192, 2048),
        (250, 256, 4096),
    ],
)
def test_decode_tiles_match_reference(m, n, k, out_dtype) -> None:
    A, B = _operands(m, n, k, seed=7 * m + n)
    out = gluon_mm_a16w16_gfx1250(A, B, out_dtype)
    expected = A.float() @ B.float().T
    if out_dtype == torch.float32:
        # FP32 accumulation without a BF16 rounding of the result.
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)
    else:
        torch.testing.assert_close(
            out.float(), expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item()
        )


def test_decode_tiles_leave_short_k_and_wide_outputs_to_the_general_tiles() -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        _mm_a16w16_decode_tiles,
    )

    # Up to 128 rows a K below 4096 is not split; past 128 rows, outputs wider
    # than 8192 and grids past the CUs are not tiled here.
    assert _mm_a16w16_decode_tiles(104, 8192, 2048) is None
    assert _mm_a16w16_decode_tiles(160, 16384, 8192) is None
    assert _mm_a16w16_decode_tiles(64, 1024, 8192) is None
    assert _mm_a16w16_decode_tiles(321, 1024, 8192) is None
    block_m, block_n, _, _, _, split_k = _mm_a16w16_decode_tiles(104, 1024, 8192)
    # One wave: 16 column tiles split K 16 ways.
    assert (block_m, block_n, split_k) == (128, 64, 16)
