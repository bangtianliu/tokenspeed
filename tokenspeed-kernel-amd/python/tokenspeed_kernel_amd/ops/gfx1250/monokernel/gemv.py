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
"""BF16 decode GEMV building block of the gfx1250 monokernels.

A task multiplies up to 16 activation rows by ``BN`` weight rows over
``TILES`` K tiles of ``BK`` values, starting at K offset ``k0``. The weight
stays row-major ``[N, K]`` and is read in place: the tensor data mover (TDM)
streams ``[BN, BK]`` tiles into a ring of ``BUFFERS`` LDS buffers, so no
packed copy of the weight is needed.

A stage issues its first weight tiles with :func:`prefetch` before it polls
its inputs, so the weight stream overlaps the wait. It then stores its
activation rows to LDS (:func:`store_rows`), meets at a barrier, and runs
:func:`gemv`, which keeps ``BUFFERS - 1`` tiles in flight. Each WMMA
(``16x16x32`` BF16) takes the 16 rows (rows past the task's rows are zero)
and one 16-column slice of the tile per wave. A row's result depends only on
its own activation row, and the K order is fixed by ``TILES`` and ``BK``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon

cdna5 = gl.amd.cdna5
ROWS = gl.constexpr(16)  # WMMA rows: a task's activation rows, zero padded


@gluon.constexpr_function
def wmma_layout(num_warps):
    """WMMA layout of a ``[16, 16 * num_warps]`` result: wave ``w`` owns
    columns ``16 w ..``."""
    bases = [[0, 1 << i] for i in range((num_warps - 1).bit_length())]
    return gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=bases,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )


@gluon.constexpr_function
def tile_layout(rows, bk):
    """LDS layout of a ``[rows, BK]`` tile: rows padded by 8 values, as in
    ``gemm/fp16/mm.py``, against LDS bank conflicts."""
    return gl.PaddedSharedLayout.with_identity_for([[bk, 8]], [rows, bk], [1, 0])


@gluon.jit
def weight_descriptor(w, N, K, stride, BN: gl.constexpr, BK: gl.constexpr):
    """TDM descriptor of the row-major BF16 weight ``w`` ``[N, K]`` (row
    stride ``stride``) in ``[BN, BK]`` tiles."""
    return cdna5.tdm.make_tensor_descriptor(
        base=w,
        shape=(N, K),
        strides=(stride, 1),
        block_shape=(BN, BK),
        layout=tile_layout(BN, BK),
    )


@gluon.jit
def weight_ring(desc, BUFFERS: gl.constexpr):
    """The LDS ring of ``BUFFERS`` weight tiles that :func:`gemv` streams
    ``desc``'s tiles through."""
    BN: gl.constexpr = desc.block_shape[0]
    BK: gl.constexpr = desc.block_shape[1]
    return gl.allocate_shared_memory(desc.dtype, [BUFFERS, BN, BK], tile_layout(BN, BK))


@gluon.jit
def row_buffer(BK: gl.constexpr, TILES: gl.constexpr):
    """LDS ``[16, TILES, BK]`` BF16 activation rows of one task's K range."""
    return gl.allocate_shared_memory(
        gl.bfloat16, [TILES, ROWS, BK], tile_layout(ROWS, BK)
    )


@gluon.constexpr_function
def _in_flight(buffers, tiles):
    return min(buffers - 1, tiles)


@gluon.jit
def prefetch(desc, ring, n0, k0, TILES: gl.constexpr):
    """Issue the first weight tiles of the task at rows ``n0``, K offset
    ``k0`` (``TILES`` tiles). Call it once, before :func:`gemv` of the same
    arguments; nothing waits here."""
    BK: gl.constexpr = desc.block_shape[1]
    for t in gl.static_range(_in_flight(ring.shape[0], TILES)):
        cdna5.tdm.async_load(desc, [n0, k0 + t * BK], ring.index(t))


@gluon.jit
def store_rows(x_smem, x, rows, stride, k0):
    """Store activation rows ``x[r, k0 ..]`` (BF16, row stride ``stride``,
    ``r < rows``) to ``x_smem`` from :func:`row_buffer`, zeros past
    ``rows``. The caller meets at a barrier before :func:`gemv`."""
    TILES: gl.constexpr = x_smem.shape[0]
    BK: gl.constexpr = x_smem.shape[2]
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [1, 32], [1, gl.num_warps()], [1, 0]
    )
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, BK, gl.SliceLayout(0, layout))
    for t in gl.static_range(TILES):
        values = gl.load(
            x + r[:, None] * stride + (k0 + t * BK + c)[None, :],
            mask=(r < rows)[:, None],
            other=0.0,
        )
        x_smem.index(t).store(values)


@gluon.jit
def gemv(x_smem, desc, ring, n0, k0):
    """FP32 ``[16, BN]`` sums of the task's rows times weight rows ``n0 ..
    n0 + BN - 1`` over its K range; rows past the task's rows are zero.

    ``prefetch(desc, ring, n0, k0, TILES)`` must have run first. On return
    every weight load has landed and the ring is free.
    """
    TILES: gl.constexpr = x_smem.shape[0]
    BN: gl.constexpr = desc.block_shape[0]
    BK: gl.constexpr = desc.block_shape[1]
    BUFFERS: gl.constexpr = ring.shape[0]
    AHEAD: gl.constexpr = _in_flight(BUFFERS, TILES)
    gl.static_assert(BN == 16 * gl.num_warps(), "one 16-column slice a wave")
    layout: gl.constexpr = wmma_layout(gl.num_warps())
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=layout, k_width=8
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=layout, k_width=8
    )
    acc = gl.zeros((ROWS, BN), gl.float32, layout)
    for t in gl.static_range(TILES):
        if t + AHEAD < TILES:
            # This buffer held tile t - 1, which the WMMAs already consumed.
            cdna5.tdm.async_load(
                desc, [n0, k0 + (t + AHEAD) * BK], ring.index((t + AHEAD) % BUFFERS)
            )
            # Tile t is the oldest of the AHEAD + 1 loads in flight.
            cdna5.tdm.async_wait(AHEAD)
        else:
            cdna5.tdm.async_wait(TILES - 1 - t)
        w = ring.index(t % BUFFERS)
        for h in gl.static_range(BK // 32):
            a = x_smem.index(t).slice(h * 32, 32, 1).load(layout=a_layout)
            b = w.slice(h * 32, 32, 1).permute([1, 0]).load(layout=b_layout)
            acc = cdna5.wmma(a, b, acc)
    return acc


@gluon.jit
def result_indices(acc):
    """Row and column indices of :func:`gemv`'s result layout."""
    layout: gl.constexpr = acc.type.layout
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, acc.shape[1], gl.SliceLayout(0, layout))
    return r, c
