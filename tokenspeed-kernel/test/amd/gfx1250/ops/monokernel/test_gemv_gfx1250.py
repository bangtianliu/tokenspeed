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
"""The gfx1250 monokernel GEMV block (``ops/gfx1250/monokernel/gemv.py``):
TDM-streamed row-major BF16 weights times up to 16 activation rows."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import gemv  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark.launch import (  # noqa: E402
    check_wmma_results_settled,
)


@gluon.jit
def gemv_kernel(
    x,
    w,
    out,
    rows,
    N,
    K,
    BN: gl.constexpr,
    BK: gl.constexpr,
    TILES: gl.constexpr,
    BUFFERS: gl.constexpr,
    SPREAD: gl.constexpr,
):
    """One task a CTA: rows ``BN`` at axis 0, K range ``TILES * BK`` at axis
    1. The weight prefetch issues before the activation rows are stored, as
    a stage issues it before its poll."""
    n0 = gl.program_id(0) * BN
    split = gl.program_id(1)
    k0 = split * TILES * BK
    desc = gemv.weight_descriptor(w, N, K, K, BN, BK)
    ring = gemv.weight_ring(desc, BUFFERS)
    gemv.prefetch(desc, ring, n0, k0, TILES)
    xs = gemv.row_buffer(BK, TILES)
    gemv.store_rows(xs, x, rows, K, k0, SPREAD)
    gl.barrier()
    acc = gemv.gemv(xs, desc, ring, n0, k0)
    r, c = gemv.result_indices(acc)
    offsets = (split * 16 + r[:, None]) * N + n0 + c[None, :]
    gl.store(out + offsets, acc, mask=(r < rows)[:, None])


def _run(x, w, rows, bn, bk, tiles, buffers, spread):
    n, k = w.shape
    splits = k // (tiles * bk)
    out = torch.zeros(splits, 16, n, device="cuda")
    gemv_kernel[(n // bn, splits)](
        x, w, out, rows, n, k, bn, bk, tiles, buffers, spread, num_warps=bn // 16
    )
    return out[:, :rows]


@pytest.mark.parametrize(
    "bn, bk, tiles, buffers",
    [(64, 256, 2, 4), (64, 128, 8, 4), (128, 128, 4, 6), (32, 256, 1, 2)],
)
@pytest.mark.parametrize("rows", [1, 3, 8, 16])
@pytest.mark.parametrize("spread", [False, True])
def test_gemv_matches_fp32_reference(rows, bn, bk, tiles, buffers, spread):
    g = torch.Generator(device="cuda").manual_seed(rows * 1000 + bn + bk + tiles)
    n, k = 256, 2048
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.05).bfloat16()
    x = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
    parts = _run(x, w, rows, bn, bk, tiles, buffers, spread)
    want = x.float() @ w.float().T
    # Each split is one FP32 chain over its K range; the reference sums in
    # another order.
    torch.testing.assert_close(parts.sum(0), want, rtol=1e-5, atol=2e-5)
    # A row's result does not depend on the other rows.
    alone = _run(x[-1:].contiguous(), w, 1, bn, bk, tiles, buffers, spread)
    assert torch.equal(alone[:, 0], parts[:, -1])
    # Either load layout stores the same rows: the same sums, bit for bit.
    other = _run(x, w, rows, bn, bk, tiles, buffers, not spread)
    assert torch.equal(other, parts)


def test_rows_do_not_recompile():
    w = torch.randn(256, 2048, device="cuda").bfloat16()
    x = torch.randn(16, 2048, device="cuda").bfloat16()
    _run(x, w, 1, 64, 256, 2, 4, False)
    with assert_no_triton_compile(gemv_kernel):
        for rows in (2, 5, 16):
            _run(x, w, rows, 64, 256, 2, 4, False)


@pytest.mark.parametrize("bn, bk, tiles, buffers", [(64, 128, 8, 4), (128, 128, 4, 6)])
@pytest.mark.parametrize("spread", [False, True])
def test_stored_result_waits_for_the_wmma(bn, bk, tiles, buffers, spread):
    # The kernel stores gemv's FP32 result straight to memory: the store
    # must wait for the last WMMA, not for a count of later VALU ops.
    n, k = 256, 2048
    w = torch.zeros(n, k, device="cuda").bfloat16()
    x = torch.zeros(16, k, device="cuda").bfloat16()
    out = torch.zeros(k // (tiles * bk), 16, n, device="cuda")
    kernel = gemv_kernel.warmup(
        x,
        w,
        out,
        16,
        n,
        k,
        bn,
        bk,
        tiles,
        buffers,
        spread,
        grid=(n // bn, k // (tiles * bk)),
        num_warps=bn // 16,
    )
    check_wmma_results_settled(kernel.asm["amdgcn"])
