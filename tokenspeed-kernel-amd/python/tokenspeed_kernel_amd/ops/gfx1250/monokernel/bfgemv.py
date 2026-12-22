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
"""BF16 expert GEMV steps of the gfx1250 monokernels.

The BF16 counterpart of :mod:`mxgemv`'s step interface, for a model's
layers whose routed experts are BF16 (Muse Spark's layers 0 and 61): a
task multiplies up to 16 BF16 activation rows by ``BN`` rows of one
expert's row-major BF16 weight (``[N, K]`` an expert, the regular path's
layout, read in place) over K steps of ``BK`` values. The tensor data mover
streams a ``[BN, BK]`` tile per step into a ring of ``BUFFERS`` LDS buffers
(one TDM load a step), and each step runs ``BK / 32`` chained ``16x16x32``
BF16 WMMAs, as :func:`.gemv.gemv` does.

The sums are bit for bit those of the regular BF16 expert stages
(``tokenspeed_kernel/ops/moe/_triton/bf16.py``): there, ``acc += tl.dot``
over K lowers to one in-place chain of the same WMMAs in K order (the
accumulator is the WMMA's C operand). A row's result depends only on its own
activation row, so neither the row grouping nor the column tiling changes a
bit; only the K order does, and here it is ascending over a whole task's K
range in one accumulator.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.gemv import (
    ROWS,
    WEIGHT_CACHE,
    lds_barrier,
    tile_layout,
)
from tokenspeed_kernel_amd.ops.gfx1250.tdm import tensor_wait

cdna5 = gl.amd.cdna5
WMMA_K = gl.constexpr(32)  # K of one 16x16x32 BF16 WMMA


@gluon.constexpr_function
def acc_layout(bn, num_warps):
    """WMMA layout of a ``[16, bn]`` FP32 result: wave ``w`` owns the
    ``bn / num_warps`` columns from ``w bn / num_warps``, in 16-column WMMA
    slices (one, :func:`.gemv.wmma_layout`'s layout, at ``bn = 16
    num_warps``). A wave reads a step's rows once for all its slices: the
    more columns a wave owns, the fewer times the CTA reads the rows."""
    slices = bn // (16 * num_warps)
    if slices * 16 * num_warps != bn or slices & (slices - 1):
        raise ValueError(
            f"{bn} columns are not a power of two 16-column slices a wave of {num_warps}"
        )
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        # In 16-column WMMA tiles: a wave's slices, then the waves.
        warp_bases=[[0, slices << i] for i in range((num_warps - 1).bit_length())],
        reg_bases=[[0, 1 << i] for i in range((slices - 1).bit_length())],
        instr_shape=[16, 16, 32],
    )


@gluon.jit
def weight_descriptor(w, N, K, stride, BN: gl.constexpr, BK: gl.constexpr):
    """TDM descriptor of one expert's row-major BF16 weight ``w`` ``[N, K]``
    (row stride ``stride``) in ``[BN, BK]`` tiles."""
    gl.static_assert(BK % WMMA_K == 0, "whole WMMA K steps")
    return cdna5.tdm.make_tensor_descriptor(
        base=w,
        shape=(N, K),
        strides=(stride, 1),
        block_shape=(BN, BK),
        layout=tile_layout(BN, BK),
    )


@gluon.jit
def ring(BN: gl.constexpr, BK: gl.constexpr, BUFFERS: gl.constexpr):
    """The LDS ring of ``BUFFERS`` ``[BN, BK]`` BF16 weight tiles, by tile
    shape, for a caller that allocates it before it knows which expert it
    will stream."""
    return gl.allocate_shared_memory(
        gl.bfloat16, [BUFFERS, BN, BK], tile_layout(BN, BK)
    )


@gluon.jit
def row_buffer(BK: gl.constexpr, STEPS: gl.constexpr):
    """LDS BF16 activation rows of one task's K range: ``.index(t)`` holds
    step ``t``'s ``[16, BK]`` values of the 16 rows."""
    return gl.allocate_shared_memory(
        gl.bfloat16, [STEPS, ROWS, BK], tile_layout(ROWS, BK)
    )


@gluon.jit
def issue_step(desc, w_ring, n0, k, buf):
    """Issue the step at weight rows ``n0``, K offset ``k`` (values) into
    ring buffer ``buf``: one TDM load."""
    cdna5.tdm.async_load(desc, [n0, k], w_ring.index(buf), cache_modifier=WEIGHT_CACHE)


@gluon.jit
def wait_step(later, AHEAD: gl.constexpr, LOADS: gl.constexpr):
    """Wait for this wave's part of the due step when ``later`` (at most
    ``AHEAD - 1``, a runtime value) steps were issued after it, then meet
    at a barrier: every wave's part has landed and every wave is done with
    the previous step's buffers, which the caller may now issue into. A step
    is ``LOADS`` TDM loads (:func:`issue_step` a weight: two for a stage
    that streams an expert's gate and up rows side by side)."""
    if later >= AHEAD - 1:
        tensor_wait(LOADS * (AHEAD - 1))
    else:
        for d in gl.static_range(AHEAD - 1):
            if later == d:
                tensor_wait(LOADS * d)
    lds_barrier()


@gluon.jit
def mma_step(acc, x_smem, w_ring, t, buf):
    """``acc`` plus step ``t`` of the rows (``x_smem.index(t)``) times ring
    buffer ``buf``: ``BK / 32`` WMMAs chained in K order, a chain a
    16-column slice (``acc``'s layout, :func:`zeros`)."""
    BK: gl.constexpr = w_ring.shape[2]
    layout: gl.constexpr = acc.type.layout
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=layout, k_width=8
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=layout, k_width=8
    )
    rows = x_smem.index(t)
    w = w_ring.index(buf)
    for h in gl.static_range(BK // WMMA_K):
        a = rows.slice(h * WMMA_K, WMMA_K, 1).load(layout=a_layout)
        b = w.slice(h * WMMA_K, WMMA_K, 1).permute([1, 0]).load(layout=b_layout)
        acc = cdna5.wmma(a, b, acc)
    return acc


@gluon.jit
def zeros(w_ring):
    """A zero ``[16, BN]`` FP32 accumulator in :func:`acc_layout`, for
    :func:`mma_step` over ``w_ring``'s ``[BN, BK]`` tiles."""
    BN: gl.constexpr = w_ring.shape[1]
    return gl.zeros((ROWS, BN), gl.float32, acc_layout(BN, gl.num_warps()))


@gluon.jit
def result_indices(acc):
    """Row and column indices of :func:`mma_step`'s result layout."""
    layout: gl.constexpr = acc.type.layout
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, acc.shape[1], gl.SliceLayout(0, layout))
    return r, c


@gluon.jit
def silu_mul(gate, up):
    """``silu(gate) * up`` in FP32 in the regular BF16 expert stage's float
    order (``bf16.py`` ``_stage1_kernel``): ``gate * (1 / (1 + exp(-gate)))``
    first, then times ``up``. The caller rounds to BF16."""
    return gate * (1.0 / (1.0 + gl.exp(-gate))) * up
