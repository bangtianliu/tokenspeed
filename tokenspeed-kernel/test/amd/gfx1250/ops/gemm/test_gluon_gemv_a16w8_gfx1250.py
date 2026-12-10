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
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mv_fp8_weight, select_kernel  # noqa: E402
from tokenspeed_kernel.ops.gemm.native import (  # noqa: E402
    mv_fp8_weight_signature,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp8.gemv_a16w8 import (  # noqa: E402
    _block_m,
    _split_k,
    _wide_columns,
    gluon_gemv_a16w8_gfx1250,
    launch_gluon_gemv_a16w8_gfx1250,
    supports_gluon_gemv_a16w8_gfx1250,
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
        (8192, 8192),  # two K splits
        (28672, 8192),  # one, 128-column tiles up to 16 rows
        (50512, 8192),  # ragged 128-column tile (DFlash2 LM-head shard)
        (8192, 2048),  # a ring shorter than eight buffers
        (1000, 768),  # ragged column tile, three K tiles
        (8, 512),
    ],
)
@pytest.mark.parametrize("m", [1, 8, 17, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemv_a16w8_matches_reference(n, k, m, dtype):
    torch.manual_seed(n + k + m)
    q, scale = _quantize(torch.randn(n, k, device="cuda"))
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    storage = torch.full((m, n + 16), float("nan"), device="cuda", dtype=dtype)
    out = storage[:, :n]
    launch_gluon_gemv_a16w8_gfx1250(x, q, scale, out)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[dtype], atol=_ATOL
    )
    assert torch.isnan(storage[:, n:]).all()


def test_mv_fp8_weight_selects_gluon_gemv_on_whole_k_tiles():
    signature = mv_fp8_weight_signature(torch.bfloat16)
    traits = {"m": 8, "n": 8192, "k": 8192}
    assert (
        select_kernel("gemm", "mv_fp8_weight", signature, traits=traits).name
        == "gluon_gemv_a16w8_gfx1250"
    )
    traits["k"] = 8208
    assert (
        select_kernel("gemm", "mv_fp8_weight", signature, traits=traits).name
        != "gluon_gemv_a16w8_gfx1250"
    )
    assert not supports_gluon_gemv_a16w8_gfx1250(8, 8192, 256)
    q, scale = _quantize(torch.randn(512, 1024, device="cuda"))
    x = torch.randn(40, 1024, device="cuda", dtype=torch.bfloat16)
    # 40 rows run as chunks of 32 and 8.
    torch.testing.assert_close(
        mv_fp8_weight(x, q, scale), _reference(x, q, scale), rtol=2**-7, atol=_ATOL
    )


@pytest.mark.parametrize(
    "n,k,wide",
    [
        # DFlash2 draft shards at TP4: two 16-row tiles pass one program per CU.
        (14336, 8192, True),
        (8192, 7168, True),
        (50512, 8192, True),
        # Both 16-row tiles fit beside each other and share the weight in L2.
        (2560, 8192, False),
        (8192, 2048, False),
    ],
)
def test_gemv_a16w8_rows_match_across_row_tiles(n, k, wide):
    # 17-32 rows take one 32-row tile where two 16-row tiles would not fit on
    # the CUs together; a row's bits do not depend on which tile computed it.
    assert (_block_m(32, n, _split_k(n, k)) == 32) == wide
    assert _block_m(16, n, _split_k(n, k)) == 16
    torch.manual_seed(n + k)
    q, scale = _quantize(torch.randn(n, k, device="cuda"))
    x = torch.randn(32, k, device="cuda", dtype=torch.bfloat16)
    rows32 = launch_gluon_gemv_a16w8_gfx1250(
        x, q, scale, torch.empty(32, n, device="cuda", dtype=torch.bfloat16)
    )
    rows16 = launch_gluon_gemv_a16w8_gfx1250(
        x[:16], q, scale, torch.empty(16, n, device="cuda", dtype=torch.bfloat16)
    )
    assert torch.equal(rows32[:16], rows16)
    torch.testing.assert_close(
        rows32, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


@pytest.mark.parametrize(
    "n,k,wide",
    [
        # DFlash2 draft shards at TP4.
        (50512, 8192, True),  # LM head: four 64-column rounds, two 128-column
        (14336, 8192, False),  # gate_up: one round against two
        # Three 64-column rounds against two 128-column ones (four).
        (40960, 8192, False),
    ],
)
def test_gemv_a16w8_wide_columns_match_narrow_bits(n, k, wide):
    # 128-column tiles change which program computes a column, not the
    # order of its K sums: 16-row launches match the 64-column tiles' bits.
    assert _split_k(n, k) == 1
    assert _wide_columns(n, 1, _block_m(16, n, 1)) == wide
    assert not _wide_columns(n, 1, 32)
    torch.manual_seed(n + k)
    q, scale = _quantize(torch.randn(n, k, device="cuda"))
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    out = launch_gluon_gemv_a16w8_gfx1250(
        x, q, scale, torch.empty(16, n, device="cuda", dtype=torch.bfloat16)
    )
    narrow = torch.empty_like(out)
    gluon_gemv_a16w8_gfx1250[((n + 63) // 64, 1, 1)](
        x,
        q,
        scale,
        narrow,
        x.stride(0),
        narrow.stride(0),
        narrow,
        16 * n,
        16,
        n,
        BLOCK_M=16,
        BLOCK_N=64,
        BLOCK_K=256,
        NUM_BUFFERS=8,
        K=k,
        SPLIT_K=1,
        WARP_BASES=((0, 1), (0, 2)),
        EVEN_N=n % 64 == 0,
        num_warps=4,
        num_stages=1,
        waves_per_eu=1,
    )
    assert torch.equal(out, narrow)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


@pytest.mark.parametrize("n", [1024, 28672])
def test_gemv_a16w8_row_count_does_not_recompile(n):
    q, scale = _quantize(torch.randn(n, 4096, device="cuda"))
    out = torch.empty(32, n, device="cuda", dtype=torch.bfloat16)
    xs = {
        m: torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
        for m in range(1, 33)
    }
    # One binary per row tile: 1-16 rows, and 17-32 rows.
    launch_gluon_gemv_a16w8_gfx1250(xs[1], q, scale, out[:1])
    launch_gluon_gemv_a16w8_gfx1250(xs[17], q, scale, out[:17])
    with assert_no_triton_compile(gluon_gemv_a16w8_gfx1250):
        for m, x in xs.items():
            launch_gluon_gemv_a16w8_gfx1250(x, q, scale, out[:m])


def test_gemv_a16w8_weight_past_int32_bytes():
    # 2^31 + 2^20 bytes of weight: the last column tiles start past 2^31.
    n, k = 262272, 8192
    q = torch.zeros(n, k, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    tail, tail_scale = _quantize(torch.randn(128, k, device="cuda"))
    q[-128:] = tail
    scale = torch.ones(n, device="cuda")
    scale[-128:] = tail_scale
    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(8, n, device="cuda", dtype=x.dtype)
    launch_gluon_gemv_a16w8_gfx1250(x, q, scale, out)
    torch.testing.assert_close(
        out[:, -128:], _reference(x, tail, tail_scale), rtol=2**-7, atol=_ATOL
    )
    assert not out[:, :-128].any()
