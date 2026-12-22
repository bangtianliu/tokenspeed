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

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule

# Every weight byte of a GEMV is read once a step (a launch serves at most 16
# rows, one task's WMMA rows), so weight tiles load as streaming (".cs") and
# do not evict the activations and mailbox words the stages reuse.
WEIGHT_CACHE: gl.constexpr = gl.constexpr(".cs")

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
    """LDS BF16 activation rows of one task's K range, tile-major: rows
    ``16 t ..`` hold K tile ``t`` of the 16 rows (``[16 TILES, BK]``)."""
    return gl.allocate_shared_memory(
        gl.bfloat16, [TILES * ROWS, BK], tile_layout(TILES * ROWS, BK)
    )


@gluon.jit
def _tiles(x_smem):
    return x_smem.shape[0] // ROWS


@gluon.constexpr_function
def _in_flight(buffers, tiles):
    """Tiles that load ahead: all of them when the ring holds the task's
    whole slice (no buffer is reused), else one buffer stays free."""
    return tiles if buffers >= tiles else buffers - 1


@gluon.constexpr_function
def _tensor_wait_asm(n):
    return f"s_wait_tensorcnt {int(n)}\ns_mov_b32 $0, 0"


@gluon.jit
def tensor_wait(N: gl.constexpr):
    """Wait until at most ``N`` of this wave's TDM operations are in flight,
    exactly so: TENSORcnt counts them down in issue order, so ``N`` is the
    count issued after the awaited one (more issued in between only makes
    the wait longer, never short).

    ``tdm.async_wait`` is not exact: the update-async-wait-count pass
    recounts its operand from the TDM operations it finds on every path to
    the wait, and finds too few, down to 0, when they were issued in another
    block (a prefetch in an earlier stage's ``if``) or in a loop with a
    runtime trip count and a conditional issue (a stream's last steps issue
    nothing). Each step then waited for every load in flight, so a stream
    ran its steps in series (~1 us a step whatever the tile size or ring
    depth)."""
    gl.inline_asm(_tensor_wait_asm(N), "=s", [], gl.int32, is_pure=False)


@gluon.jit
def lds_barrier():
    """Meet the CTA at a barrier that orders LDS only: this wave's LDS
    accesses complete first (``s_wait_dscnt``). ``gl.barrier`` also waits
    for the wave's global stores (``s_wait_storecnt``), which after a
    stage's peer puts is an xGMI round trip; a barrier that guards LDS
    buffer reuse or LDS rows does not need them."""
    gl.inline_asm(
        "s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait -1\ns_mov_b32 $0, 0",
        "=s",
        [],
        gl.int32,
        is_pure=False,
    )


@gluon.jit
def prefetch(desc, ring, n0, k0, TILES: gl.constexpr):
    """Issue the first weight tiles of the task at rows ``n0``, K offset
    ``k0`` (``TILES`` tiles). Call it once, before :func:`gemv` of the same
    arguments; nothing waits here."""
    BK: gl.constexpr = desc.block_shape[1]
    for t in gl.static_range(_in_flight(ring.shape[0], TILES)):
        cdna5.tdm.async_load(
            desc, [n0, k0 + t * BK], ring.index(t), cache_modifier=WEIGHT_CACHE
        )


# Rows of a launch up to which a stage stores its rows with the wave-spread
# layout (store_rows' SPREAD).
SPREAD_ROWS = 8


@gluon.constexpr_function
def _rows_layout(bk, num_warps, spread):
    """``[16, BK]`` layout of :func:`store_rows`.

    ``spread``: 8 values a thread along K, the threads and the waves along
    K, so every wave loads the whole tile again (16 loads a thread a tile);
    measured faster in serving at 8 rows (one request's verify, the draft
    steps). Otherwise the threads over one row's ``BK`` values and then
    rows, the waves over rows, so a tile loads once (one 16-byte load a
    thread): the wave-spread layout's loads in flight spill the layer at 16
    rows. Both store the same LDS bits."""
    if spread:
        return gl.BlockedLayout([1, 8], [1, 32], [1, num_warps], [1, 0])
    k_threads = min(32, int(bk) // 8)
    return gl.BlockedLayout(
        [1, 8], [32 // k_threads, k_threads], [num_warps, 1], [1, 0]
    )


@gluon.jit
def store_rows(x_smem, x, rows, stride, k0, SPREAD: gl.constexpr):
    """Store activation rows ``x[r, k0 ..]`` (BF16, row stride ``stride``,
    ``r < rows``) to ``x_smem`` from :func:`row_buffer`, zeros past
    ``rows``, in the load layout ``SPREAD`` selects (:func:`_rows_layout`;
    a stage passes ``rows <= SPREAD_ROWS`` of its plan's rows). The caller
    meets at a barrier before :func:`gemv`."""
    TILES: gl.constexpr = _tiles(x_smem)
    BK: gl.constexpr = x_smem.shape[1]
    layout: gl.constexpr = _rows_layout(BK, gl.num_warps(), SPREAD)
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, BK, gl.SliceLayout(0, layout))
    for t in gl.static_range(TILES):
        values = gl.load(
            x + r[:, None] * stride + (k0 + t * BK + c)[None, :],
            mask=(r < rows)[:, None],
            other=0.0,
        )
        x_smem.slice(t * ROWS, ROWS, 0).store(values)


@gluon.jit
def gemv(x_smem, desc, ring, n0, k0, acc=None):
    """FP32 ``[16, BN]`` sums of the task's rows times weight rows ``n0 ..
    n0 + BN - 1`` over its K range; rows past the task's rows are zero.
    ``acc``: None, or FP32 ``[16, BN]`` sums in :func:`wmma_layout` to
    continue (a K range split at a tile boundary then sums bit for bit as
    one range: the WMMAs accumulate in the same order).

    ``prefetch(desc, ring, n0, k0, TILES)`` must have run first. On return
    every weight load has landed and the ring is free.
    """
    TILES: gl.constexpr = _tiles(x_smem)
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
    if acc is None:
        acc = gl.zeros((ROWS, BN), gl.float32, layout)
    for t in gl.static_range(TILES):
        if t + AHEAD < TILES:
            # This buffer held tile t - 1, which the WMMAs already consumed.
            cdna5.tdm.async_load(
                desc,
                [n0, k0 + (t + AHEAD) * BK],
                ring.index((t + AHEAD) % BUFFERS),
                cache_modifier=WEIGHT_CACHE,
            )
            # Tile t is the oldest of the AHEAD + 1 loads in flight.
            tensor_wait(AHEAD)
        else:
            tensor_wait(TILES - 1 - t)
        w = ring.index(t % BUFFERS)
        for h in gl.static_range(BK // 32):
            rows = x_smem.slice(t * ROWS, ROWS, 0)
            a = rows.slice(h * 32, 32, 1).load(layout=a_layout)
            b = w.slice(h * 32, 32, 1).permute([1, 0]).load(layout=b_layout)
            acc = cdna5.wmma(a, b, acc)
    return settled(acc)


@gluon.jit
def settled(acc):
    """``acc`` once the WMMA that wrote it has completed. LLVM guards a
    DS or VMEM read of a WMMA's result with ``s_wait_alu depctr_va_vdst(N)``,
    counting the VALU ops issued after it as if they completed in order,
    but a later core VALU op can complete before an XDL WMMA: the store can
    take the accumulator from before the WMMA (a ksplit-2 o_proj partial
    missing its last 32 K for some lanes). ``va_vdst(0)`` waits for all."""
    return gl.inline_asm_elementwise(
        "s_wait_alu depctr_va_vdst(0)", "=v,0", [acc], gl.float32, is_pure=False, pack=1
    )


@gluon.constexpr_function
def line_layout(num_warps):
    """A ``[16, BN]`` layout for putting a result: a lane a value, the lanes
    of a wave along a row, so that one store instruction of a wave writes
    whole 128-byte lines of 64-bit pairs. In :func:`gemv`'s result layout a
    lane holds 8 columns of one row and a wave's store touches 32 lines."""
    return gl.BlockedLayout([1, 1], [1, 32], [num_warps, 1], [1, 0])


@gluon.jit
def result_indices(acc):
    """Row and column indices of :func:`gemv`'s result layout."""
    layout: gl.constexpr = acc.type.layout
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, acc.shape[1], gl.SliceLayout(0, layout))
    return r, c


@gluon.jit
def store_pair_rows(x_smem, mb, region: gl.constexpr, k0):
    """Poll the launch's BF16 rows, values ``k0 ..`` (``k0`` even), from
    mailbox ``region``, which holds each row as BF16 pairs (element 0 in a
    payload's low half), into ``x_smem`` from :func:`row_buffer`; zeros
    past the launch's rows. A poll covers several K tiles of the launch's
    rows, rounded up to a power of two (at most 32 pairs a thread), so a
    wide K takes few round trips; the WMMA padding rows past them join as
    zeros in registers. The caller meets at a barrier before :func:`gemv`."""
    TILES: gl.constexpr = _tiles(x_smem)
    BK: gl.constexpr = x_smem.shape[1]
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = _polled_rows(R)
    GROUP: gl.constexpr = _poll_group(TILES, RP, BK, gl.num_warps())
    layout: gl.constexpr = _pair_rows_layout(GROUP, gl.num_warps())
    t = gl.arange(0, GROUP, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    p = gl.arange(0, BK // 2, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    # Rows past the launch's (up to RP) poll the last row's pairs and keep
    # zeros.
    row = mb.row_offset(gl.minimum(r, R - 1))[None, :, None]
    live = (r < R)[None, :, None]
    for g in gl.static_range(TILES // GROUP):
        pair = k0 // 2 + ((g * GROUP + t) * (BK // 2))[:, None, None] + p[None, None, :]
        got = gl.where(live, mb.poll(region, row + pair), 0)
        lo = (got << 16).to(gl.float32, bitcast=True).to(gl.bfloat16)
        hi = (got & -65536).to(gl.float32, bitcast=True).to(gl.bfloat16)
        values = gl.reshape(gl.join(lo, hi), [GROUP, RP, BK])
        # Double the rows with zeros below until a tile holds 16.
        for _ in gl.static_range(_log2(ROWS // RP)):
            values = gl.permute(gl.join(values, gl.zeros_like(values)), [0, 3, 1, 2])
            values = gl.reshape(values, [GROUP, 2 * values.shape[2], BK])
        values = gl.reshape(values, [GROUP * ROWS, BK])
        x_smem.slice(g * GROUP * ROWS, GROUP * ROWS, 0).store(values)


@gluon.constexpr_function
def _log2(n):
    return n.bit_length() - 1


@gluon.constexpr_function
def _polled_rows(rows):
    """Rows :func:`store_pair_rows` polls: the launch's, rounded up to a
    power of two (at most the 16 WMMA rows)."""
    return min(ROWS.value, triton.next_power_of_2(rows))


@gluon.constexpr_function
def _poll_group(tiles, rows, bk, num_warps):
    """K tiles a poll of :func:`store_pair_rows` covers: 32 pairs a thread
    at most over ``rows`` rows, and a divisor of ``tiles``."""
    group = max(1, min(tiles, 32 * 32 * num_warps // (rows * bk // 2)))
    while tiles % group:
        group -= 1
    return group


@gluon.constexpr_function
def _pair_rows_layout(group, num_warps):
    """``[tile, row, pair]`` layout of a :func:`store_pair_rows` poll: 4
    pairs a thread, 16 threads along the pairs, the waves over the tiles
    first, so few polled rows are not replicated across waves."""
    tile_waves = min(num_warps, group)
    return gl.BlockedLayout(
        [1, 1, 4], [1, 2, 16], [tile_waves, num_warps // tile_waves, 1], [2, 1, 0]
    )
