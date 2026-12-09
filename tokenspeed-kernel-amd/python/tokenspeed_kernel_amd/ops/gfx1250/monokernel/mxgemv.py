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
"""MXFP4 decode GEMV building block of the gfx1250 monokernels.

The MXFP4 counterpart of :mod:`gemv`: a task multiplies up to 16 MXFP4
activation rows by ``BN`` rows of one expert's MXFP4 weight over ``STEPS``
K steps of ``BK`` values, starting at K offset ``k0``. It reads the regular
path's gfx1250 expert weights in place (``preprocess_gluon_mxfp4_gfx1250_
moe_weights``): E2M1 bytes N-major (``[N, K / 2]`` an expert) and E8M0
scales in the GFX1250 preshuffled layout (``[N / 128, K / 32 * 128]`` an
expert). The tensor data mover streams a ``[BN, BK / 2]`` byte tile and its
``[BN / 128, BK / 32 * 128]`` scale tile per step into a ring of ``BUFFERS``
LDS buffers, and each step runs scaled WMMAs (``16x16x128``, E2M1 times
E2M1) with the activation rows and scales from LDS, as the regular decode
kernel (``moe/mxfp4/decode.py``) does with ``BLOCK_M = 16``.

As in :mod:`gemv`, a stage issues its first steps with :func:`prefetch`
before it polls its inputs, stores its activation rows to LDS
(:func:`row_buffers`), meets at a barrier and runs :func:`gemv`. A row's
result depends only on its own row, and the K order is fixed by ``STEPS``
and ``BK``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon

# Weights stream through once a step, so their TDM loads are streaming
# (".cs"): they would only evict the activations and mailboxes the stages
# reuse. Layer bench, TP4, 8 rows: 121.2 -> 113.5 us (sliding layer).
WEIGHT_CACHE: gl.constexpr = gl.constexpr(".cs")
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4._common import get_wmma_layout

cdna5 = gl.amd.cdna5
ROWS = gl.constexpr(16)  # WMMA rows: a task's activation rows, zero padded
SCALE_BLOCK = gl.constexpr(32)  # values sharing one E8M0 scale
PRESHUFFLE = gl.constexpr(128)  # weight rows of one preshuffled scale row


@gluon.constexpr_function
def acc_layout(num_warps, bn):
    """Layout of the FP32 ``[16, BN]`` result."""
    return get_wmma_layout(num_warps, 16, bn, False, True, True)


@gluon.constexpr_function
def _operand_layout(index, num_warps, bn):
    return gl.DotOperandLayout(
        operand_index=index,
        parent=get_wmma_layout(num_warps, 16, bn, True, True, True),
        k_width=16,
    )


@gluon.constexpr_function
def _bytes_layout(rows, cols):
    return gl.PaddedSharedLayout.with_identity_for(
        [[256 if cols <= 256 else cols, 16]], [rows, cols], [1, 0]
    )


@gluon.constexpr_function
def _scales_layout(rows, cols):
    return gl.PaddedSharedLayout.with_identity_for([[256, 8]], [rows, cols], [1, 0])


@gluon.jit
def weight_descriptors(
    w, s, N, K, stride_w, stride_s, BN: gl.constexpr, BK: gl.constexpr
):
    """TDM descriptors of one expert's MXFP4 weight: E2M1 bytes ``w`` ``[N,
    K / 2]`` (row stride ``stride_w``) and preshuffled scales ``s`` ``[N /
    128, K / 32 * 128]`` (row stride ``stride_s``), in tiles of ``BN`` rows
    and ``BK`` values."""
    gl.static_assert(BN % PRESHUFFLE == 0, "whole preshuffled scale rows")
    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w,
        shape=(N, K // 2),
        strides=(stride_w, 1),
        block_shape=(BN, BK // 2),
        layout=_bytes_layout(BN, BK // 2),
    )
    s_desc = cdna5.tdm.make_tensor_descriptor(
        base=s,
        shape=(N // PRESHUFFLE, K // SCALE_BLOCK * PRESHUFFLE),
        strides=(stride_s, 1),
        block_shape=(BN // PRESHUFFLE, BK // SCALE_BLOCK * PRESHUFFLE),
        layout=_scales_layout(BN // PRESHUFFLE, BK // SCALE_BLOCK * PRESHUFFLE),
    )
    return w_desc, s_desc


@gluon.jit
def weight_ring(w_desc, s_desc, BUFFERS: gl.constexpr):
    """The LDS rings of ``BUFFERS`` byte and scale tiles."""
    BN: gl.constexpr = w_desc.block_shape[0]
    BKB: gl.constexpr = w_desc.block_shape[1]
    SR: gl.constexpr = s_desc.block_shape[0]
    SC: gl.constexpr = s_desc.block_shape[1]
    w_ring = gl.allocate_shared_memory(
        gl.uint8, [BUFFERS, BN, BKB], _bytes_layout(BN, BKB)
    )
    s_ring = gl.allocate_shared_memory(
        gl.uint8, [BUFFERS, SR, SC], _scales_layout(SR, SC)
    )
    return w_ring, s_ring


@gluon.jit
def rings(BN: gl.constexpr, BK: gl.constexpr, BUFFERS: gl.constexpr):
    """:func:`weight_ring` by tile shape, for a caller that allocates the
    rings before it knows which weight they will stream."""
    SR: gl.constexpr = BN // PRESHUFFLE
    SC: gl.constexpr = BK // SCALE_BLOCK * PRESHUFFLE
    w_ring = gl.allocate_shared_memory(
        gl.uint8, [BUFFERS, BN, BK // 2], _bytes_layout(BN, BK // 2)
    )
    s_ring = gl.allocate_shared_memory(
        gl.uint8, [BUFFERS, SR, SC], _scales_layout(SR, SC)
    )
    return w_ring, s_ring


@gluon.jit
def row_buffers(BK: gl.constexpr, STEPS: gl.constexpr):
    """LDS MXFP4 activation rows of one task's K range: ``.index(t)`` holds
    step ``t`` of the 16 rows. E2M1 bytes ``[STEPS, 16, BK / 2]`` (value
    ``2 j`` in byte ``j``'s low nibble) and E8M0 scales ``[STEPS, 16, BK /
    32]``."""
    x = gl.allocate_shared_memory(
        gl.uint8, [STEPS, ROWS, BK // 2], _bytes_layout(ROWS, BK // 2)
    )
    xs = gl.allocate_shared_memory(
        gl.uint8,
        [STEPS, ROWS, BK // SCALE_BLOCK],
        _scales_layout(ROWS, BK // SCALE_BLOCK),
    )
    return x, xs


@gluon.constexpr_function
def in_flight(buffers, steps):
    """Steps a ring of ``buffers`` keeps in flight over ``steps`` steps."""
    return min(buffers - 1, steps)


@gluon.constexpr_function
def _later(t, ahead, steps):
    """Steps issued after step ``t`` when step ``t`` is due."""
    return min(t + ahead, steps) - t - 1


@gluon.jit
def issue_step(w_desc, s_desc, w_ring, s_ring, n0, k, buf):
    """Issue the step at weight rows ``n0``, K offset ``k`` (values) into
    ring buffer ``buf``: two TDM loads."""
    cdna5.tdm.async_load(
        w_desc, [n0, k // 2], w_ring.index(buf), cache_modifier=WEIGHT_CACHE
    )
    cdna5.tdm.async_load(
        s_desc,
        [n0 // PRESHUFFLE, k // SCALE_BLOCK * PRESHUFFLE],
        s_ring.index(buf),
        cache_modifier=WEIGHT_CACHE,
    )


@gluon.jit
def wait_step(later, AHEAD: gl.constexpr):
    """Wait for this wave's part of the due step when ``later`` (at most
    ``AHEAD - 1``, a runtime value) steps were issued after it, then meet
    at a barrier: every wave's part has landed and every wave is done with
    the previous step's buffer, which the caller may now issue into."""
    if later >= AHEAD - 1:
        cdna5.tdm.async_wait(2 * (AHEAD - 1))
    else:
        for d in gl.static_range(AHEAD - 1):
            if later == d:
                cdna5.tdm.async_wait(2 * d)
    gl.barrier()


@gluon.jit
def mma_step(acc, x_smem, xs_smem, w_ring, s_ring, t, buf):
    """``acc`` plus step ``t`` of the rows (``x_smem.index(t)``) times ring
    buffer ``buf``."""
    BN: gl.constexpr = w_ring.shape[1]
    BKS: gl.constexpr = w_ring.shape[2] * 2 // SCALE_BLOCK
    KW: gl.constexpr = 4 if BKS >= 4 else BKS
    nw: gl.constexpr = gl.num_warps()
    a_layout: gl.constexpr = _operand_layout(0, nw, BN)
    b_layout: gl.constexpr = _operand_layout(1, nw, BN)
    as_layout: gl.constexpr = cdna5.get_wmma_scale_layout(a_layout, [ROWS, BKS])
    bs_layout: gl.constexpr = cdna5.get_wmma_scale_layout(b_layout, [BN, BKS])
    a = x_smem.index(t).load(layout=a_layout)
    a_s = xs_smem.index(t).load(layout=as_layout)
    w = w_ring.index(buf).permute([1, 0]).load(layout=b_layout)
    # The GFX1250 preshuffled scale row back to [BN, BK / 32], as
    # MoEProgramBase.issue_local_loads reads it.
    w_s = (
        s_ring.index(buf)
        .reshape((BN // PRESHUFFLE, BKS // KW, PRESHUFFLE // 4, 4, KW))
        .permute((0, 3, 2, 1, 4))
        .reshape((BN, BKS))
        .load(layout=bs_layout)
    )
    return cdna5.wmma_scaled(a, a_s, "e2m1", w, w_s, "e2m1", acc)


@gluon.jit
def zeros(w_ring):
    """A zero ``[16, BN]`` FP32 accumulator in :func:`gemv`'s layout."""
    BN: gl.constexpr = w_ring.shape[1]
    return gl.zeros((ROWS, BN), gl.float32, acc_layout(gl.num_warps(), BN))


@gluon.jit
def prefetch(w_desc, s_desc, w_ring, s_ring, n0, k0, STEPS: gl.constexpr):
    """Issue the first steps of the task at weight rows ``n0``, K offset
    ``k0`` (``STEPS`` steps) into buffers ``0 ..``. Call it once, before
    :func:`gemv` of the same arguments. It meets the CTA at a barrier first,
    so it may follow an earlier :func:`gemv` on the same rings: every wave
    has read the buffers it overwrites."""
    BK: gl.constexpr = w_desc.block_shape[1] * 2
    gl.barrier()
    for t in gl.static_range(in_flight(w_ring.shape[0], STEPS)):
        issue_step(w_desc, s_desc, w_ring, s_ring, n0, k0 + t * BK, t)


@gluon.jit
def gemv(x_smem, xs_smem, w_desc, s_desc, w_ring, s_ring, n0, k0):
    """FP32 ``[16, BN]`` sums of the task's MXFP4 rows times weight rows
    ``n0 .. n0 + BN - 1`` over its K range; rows past the task's rows are
    zero (zero bytes).

    ``prefetch`` of the same arguments must have run first. On return every
    weight load has landed. A stage that streams several weights back to
    back (:mod:`.muse_spark.moe_experts`) drives :func:`issue_step`,
    :func:`wait_step` and :func:`mma_step` itself instead.
    """
    STEPS: gl.constexpr = x_smem.shape[0]
    BK: gl.constexpr = w_desc.block_shape[1] * 2
    BUFFERS: gl.constexpr = w_ring.shape[0]
    AHEAD: gl.constexpr = in_flight(BUFFERS, STEPS)
    acc = zeros(w_ring)
    for t in gl.static_range(STEPS):
        # Steps t .. t + AHEAD - 1 are in flight, two loads each.
        cdna5.tdm.async_wait(2 * _later(t, AHEAD, STEPS))
        gl.barrier()
        if t + AHEAD < STEPS:
            # Into step t - 1's buffer.
            issue_step(
                w_desc,
                s_desc,
                w_ring,
                s_ring,
                n0,
                k0 + (t + AHEAD) * BK,
                (t + AHEAD) % BUFFERS,
            )
        acc = mma_step(acc, x_smem, xs_smem, w_ring, s_ring, t, t % BUFFERS)
    return acc


@gluon.jit
def result_indices(acc):
    """Row and column indices of :func:`gemv`'s result layout."""
    layout: gl.constexpr = acc.type.layout
    r = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    c = gl.arange(0, acc.shape[1], gl.SliceLayout(0, layout))
    return r, c
