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


from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_amd, is_cdna4

if not is_amd():
    pytest.skip("an AMD GPU is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mv_fp8_weight  # noqa: E402
from tokenspeed_kernel.ops.gemm import select_kernel  # noqa: E402
from tokenspeed_kernel.ops.gemm._triton.gemv_a16w8 import (  # noqa: E402
    _gemv_a16w8_kernel,
    triton_gemv_a16w8,
)
from tokenspeed_kernel.ops.gemm.native import (  # noqa: E402
    mv_fp8_weight_signature,
)

_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10}
_ATOL = 1e-3


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.float().abs().amax(dim=1) / 448.0
    return (w.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _reference(x, q, scale):
    exact = x.double() @ (q.double() * scale.double()[:, None]).T
    return exact.to(x.dtype)


@pytest.mark.parametrize(
    "n,k",
    [
        (8192, 8192),  # four K splits
        (8192, 2048),  # two
        (28672, 8192),  # wide enough for one
        (1000, 1040),  # ragged column tile and K step
        (300, 8208),
        (8, 64),
    ],
)
@pytest.mark.parametrize("m", [1, 8, 17, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemv_a16w8_matches_reference(n, k, m, dtype):
    torch.manual_seed(n + k + m)
    q, scale = _quantize(torch.randn(n, k, device="cuda"))
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    expected = _reference(x, q, scale)
    out = torch.empty(m, n, device="cuda", dtype=dtype)
    # Repeated calls reuse the arrival counters: each call rezeroes them.
    for _ in range(3):
        out.fill_(float("nan"))
        triton_gemv_a16w8(x, q, scale, out)
        torch.testing.assert_close(out, expected, rtol=_RTOL[dtype], atol=_ATOL)


@pytest.mark.skipif(is_cdna4(), reason="gfx950 registers a Gluon GEMV")
def test_mv_fp8_weight_selects_triton_gemv_without_vendor_gemv():
    kernel = select_kernel(
        "gemm",
        "mv_fp8_weight",
        mv_fp8_weight_signature(torch.bfloat16),
        traits={"m": 8, "n": 8192, "k": 8208},
    )
    # K = 8208 is no whole number of the gfx1250 Gluon GEMV's K tiles.
    assert kernel.name == "triton_gemv_a16w8"
    q, scale = _quantize(torch.randn(512, 1040, device="cuda"))
    x = torch.randn(40, 1040, device="cuda", dtype=torch.bfloat16)
    # 40 rows run as chunks of 32 and 8.
    torch.testing.assert_close(
        mv_fp8_weight(x, q, scale), _reference(x, q, scale), rtol=2**-7, atol=_ATOL
    )


def test_gemv_a16w8_row_count_does_not_recompile():
    q, scale = _quantize(torch.randn(1024, 4096, device="cuda"))
    xs = {
        m: torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
        for m in range(1, 33)
    }
    out = torch.empty(32, 1024, device="cuda", dtype=torch.bfloat16)
    # One specialization per row tile (16 or 32 rows).
    for m in (1, 32):
        triton_gemv_a16w8(xs[m], q, scale, out[:m])
    with assert_no_triton_compile(_gemv_a16w8_kernel):
        for m, x in xs.items():
            triton_gemv_a16w8(x, q, scale, out[:m])


def test_gemv_a16w8_weight_past_int32_bytes():
    # 2^31 + 2^20 bytes of weight: the last column tile starts past 2^31.
    n, k = 262272, 8192
    q = torch.zeros(n, k, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    tail, tail_scale = _quantize(torch.randn(128, k, device="cuda"))
    q[-128:] = tail
    scale = torch.ones(n, device="cuda")
    scale[-128:] = tail_scale
    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    out = triton_gemv_a16w8(
        x, q, scale, torch.empty(8, n, device="cuda", dtype=x.dtype)
    )
    torch.testing.assert_close(
        out[:, -128:], _reference(x, tail, tail_scale), rtol=2**-7, atol=_ATOL
    )
    assert not out[:, :-128].any()
