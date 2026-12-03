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
"""The gfx1250 monokernel MXFP4 GEMV block (``ops/gfx1250/monokernel/
mxgemv.py``): the regular path's preprocessed expert weights, streamed by
TDM, times up to 16 MXFP4 activation rows with scaled WMMA."""

from __future__ import annotations

import pytest
import torch
from monokernel_testing import random_mxfp4
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    dequantize_mxfp4,
)
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.weight_preprocess import (  # noqa: E402
    _swizzle_mxfp4,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mxgemv  # noqa: E402


# The expert and row count are runtime values, as in a stage.
@gluon.jit(do_not_specialize=["expert", "rows"])
def mxgemv_kernel(
    x,
    xs,
    w,
    s,
    out,
    expert,
    rows,
    N,
    K,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    BN: gl.constexpr,
    BK: gl.constexpr,
    STEPS: gl.constexpr,
    BUFFERS: gl.constexpr,
):
    """One task a CTA: weight rows ``BN`` at axis 0, K range ``STEPS * BK``
    at axis 1, of expert ``expert``. The weight prefetch issues before the
    activation rows are stored, as a stage issues it before its poll."""
    n0 = gl.program_id(0) * BN
    split = gl.program_id(1)
    k0 = split * STEPS * BK
    e = expert.to(gl.int64)
    w_desc, s_desc = mxgemv.weight_descriptors(
        w + e * stride_we, s + e * stride_se, N, K, stride_wn, stride_sn, BN, BK
    )
    w_ring, s_ring = mxgemv.weight_ring(w_desc, s_desc, BUFFERS)
    mxgemv.prefetch(w_desc, s_desc, w_ring, s_ring, n0, k0, STEPS)
    x_smem, xs_smem = mxgemv.row_buffers(BK, STEPS)
    bl: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [gl.num_warps(), 1], [1, 0])
    r = gl.arange(0, 16, gl.SliceLayout(1, bl))[:, None]
    c = gl.arange(0, BK // 2, gl.SliceLayout(0, bl))[None, :]
    cs = gl.arange(0, BK // 32, gl.SliceLayout(0, bl))[None, :]
    for t in gl.static_range(STEPS):
        kb = k0 // 2 + t * (BK // 2)
        v = gl.load(x + r * (K // 2) + kb + c, mask=(r < rows) & (c >= 0), other=0)
        x_smem.slice(t * 16, 16, 0).store(v)
        ks = k0 // 32 + t * (BK // 32)
        v = gl.load(xs + r * (K // 32) + ks + cs, mask=(r < rows) & (cs >= 0), other=0)
        xs_smem.slice(t * 16, 16, 0).store(v)
    gl.barrier()
    acc = mxgemv.gemv(x_smem, xs_smem, w_desc, s_desc, w_ring, s_ring, n0, k0)
    ri, ci = mxgemv.result_indices(acc)
    offsets = (split * 16 + ri[:, None]) * N + n0 + ci[None, :]
    gl.store(out + offsets, acc, mask=(ri < rows)[:, None])


def _run(x, xs, w, s, expert, rows, n, k, bn, bk, steps, buffers):
    splits = k // (steps * bk)
    out = torch.zeros(splits, 16, n, device="cuda")
    mxgemv_kernel[(n // bn, splits)](
        x,
        xs,
        w,
        s,
        out,
        expert,
        rows,
        n,
        k,
        w.stride(0),
        w.stride(2),
        s.stride(0),
        s.stride(2),
        bn,
        bk,
        steps,
        buffers,
        num_warps=8,
    )
    return out[:, :rows]


@pytest.mark.parametrize(
    "n, k, bk, steps, buffers",
    [(256, 4096, 512, 4, 4), (512, 1024, 512, 2, 3), (128, 2048, 256, 8, 4)],
)
@pytest.mark.parametrize("rows", [1, 3, 8, 16])
def test_mxgemv_matches_dequantized_reference(n, k, bk, steps, buffers, rows):
    g = torch.Generator().manual_seed(rows * 7 + n)
    experts = 3
    codes, scales = random_mxfp4((experts, n, k), g)
    w, s = _swizzle_mxfp4(codes, scales)
    xc, xsc = random_mxfp4((16, k), g, 120, 127)
    xc[rows:] = 0
    for expert in (0, 2):
        got = _run(xc, xsc, w, s, expert, rows, n, k, 128, bk, steps, buffers)
        a = dequantize_mxfp4(xc[:rows], xsc[:rows]).double()
        b = dequantize_mxfp4(codes[expert], scales[expert]).double()
        splits = k // (steps * bk)
        for p in range(splits):
            ks = slice(p * steps * bk, (p + 1) * steps * bk)
            want = a[:, ks] @ b[:, ks].T
            # FP32 sums of exact products: a relative bound on the terms.
            bound = 2**-20 * (a[:, ks].abs() @ b[:, ks].abs().T) + 1e-30
            err = (got[p].double() - want).abs()
            assert torch.all(err <= bound), float((err / bound).max())


def test_mxgemv_rows_do_not_recompile():
    g = torch.Generator().manual_seed(1)
    codes, scales = random_mxfp4((2, 128, 1024), g)
    w, s = _swizzle_mxfp4(codes, scales)
    xc, xsc = random_mxfp4((16, 1024), g, 120, 127)
    _run(xc, xsc, w, s, 0, 1, 128, 1024, 128, 512, 2, 3)
    with assert_no_triton_compile(mxgemv_kernel):
        for rows, expert in ((5, 1), (16, 0)):
            _run(xc, xsc, w, s, expert, rows, 128, 1024, 128, 512, 2, 3)
