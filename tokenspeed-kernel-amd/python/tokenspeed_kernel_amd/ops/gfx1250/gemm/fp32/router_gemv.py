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

"""Deterministic split-K FP32 router GEMM for gfx1250 (MoE router logits)."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

# Most rows one launch takes; larger batches run in slices of this many. The
# partials grow with the rows (SPLIT_K * rows * N floats, 32 MB at 1024 rows
# of a 256-expert router), and the slices keep every row on the same splits,
# so prefill chunks sum bitwise as decode does. An 8192-row chunk of the
# 8192 x 256 router takes 265 us against hipBLASLt's 308 us (2048 rows: 63
# against 110), with a quarter of its error against an FP64 reference;
# splitting K four ways for such batches alone would take 187 us but give up
# batch invariance.
MAX_ROWS = 1024
# K splits of one launch and K values per WMMA chunk (16x16x4 FP32
# instructions). Both depend only on K, never on the row count, so every row
# accumulates in the same order whatever batch it is in. 32 splits of 256
# beat 16 of 512 from 17 rows (4.95 against 6.70 us) to 512 (19.7 against
# 19.8); at 1024 rows they lose 2.4 us (30.7 against 28.3).
_MAX_SPLIT_K = 32
_K_CHUNK = 64
# A split spans at least this many K values; shorter rows take fewer splits.
_MIN_SPLIT_K_SPAN = 256

# Row tiles by the largest row count each serves, as (BLOCK_M, waves,
# loads). Swept on MI455X in HIP-graph replays over 16 weight copies,
# 8192 x 256 router. Decode and verify sizes stream the weight with the
# tensor data mover into a four-deep LDS ring (3.5 us at 1 to 16 rows with
# the reduce, against 5.0-5.7 with per-lane loads, which one wave per CU
# leaves latency-bound); through 64 rows it still beats K-contiguous loads
# (with the fused top-k reduce, 32 rows 8.1 -> 6.2 us, 48 rows 8.6 -> 6.9,
# and with 32-row tiles 64 rows 8.4 -> 7.3). Larger batches load
# K-contiguous rows and convert (7.5 us at 160 rows, 30.9 at 1024 against
# hipBLASLt's 98 and 115 us).
_TDM = "tdm"
_COALESCED = "coalesced"
_TILE_CONFIGS: tuple[tuple[int, tuple[int, int, str]], ...] = (
    (48, (16, 2, _TDM)),
    (64, (32, 2, _TDM)),
    (512, (16, 2, _COALESCED)),
    (MAX_ROWS, (32, 2, _COALESCED)),
)
# LDS ring depth of the TDM variant.
_TDM_BUFFERS = 4
# Waves of the partial reduction.
_REDUCE_WAVES = 4


def _launch_metadata(grid, kernel, args):
    """Report FP32 WMMA work and operand traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    return {
        "name": kernel.name,
        "flops32": 2 * m * n * k,
        "bytes": (n * k + m * k + m * n) * 4,
    }


def _reduce_launch_metadata(grid, kernel, args):
    """Report the partials read and logits written to Proton."""
    m, n = args["M"], args["N"]
    return {
        "name": kernel.name,
        "bytes": (args["SPLIT_K"] + 1) * m * n * 4,
    }


@gluon.constexpr_function
def _wmma_layout(waves: int):
    # Waves tile the output columns, one 16-wide WMMA tile apiece (bases
    # count tiles); rows repeat in registers.
    warp_bases = [[0, 1 << i] for i in range(waves.bit_length() - 1)]
    return gl.amd.AMDWMMALayout(
        3, transposed=True, warp_bases=warp_bases, reg_bases=[], instr_shape=[16, 16, 4]
    )


@gluon.constexpr_function
def _x_load_layout(waves: int, k_chunk: int):
    # [row, K]: four K values (16 bytes) per lane, lanes along K.
    lanes_k = min(32, k_chunk // 4)
    return gl.BlockedLayout([1, 4], [32 // lanes_k, lanes_k], [waves, 1], [1, 0])


@gluon.constexpr_function
def _w_load_layout(waves: int, k_chunk: int):
    # [K, output]: four K values (16 bytes) per lane, lanes along K.
    lanes_k = min(32, k_chunk // 4)
    return gl.BlockedLayout([4, 1], [lanes_k, 32 // lanes_k], [1, waves], [0, 1])


@gluon.constexpr_function
def _reduce_layout(block_n: int, waves: int):
    # [row, output]: four outputs (16 bytes) per lane.
    lanes_n = block_n // 4
    return gl.BlockedLayout([1, 4], [32 // lanes_n, lanes_n], [waves, 1], [1, 0])


@gluon.jit
def _load_chunk(ptrs, k, K: gl.constexpr, EVEN_K: gl.constexpr, STREAM: gl.constexpr):
    """Load one K chunk, zero past ``K`` when the splits do not tile it."""
    if EVEN_K:
        if STREAM:
            return gl.load(ptrs, cache_modifier=".cg")
        return gl.load(ptrs)
    if STREAM:
        return gl.load(ptrs, mask=k < K, other=0.0, cache_modifier=".cg")
    return gl.load(ptrs, mask=k < K, other=0.0)


@gluon.jit
def _store_tile(
    acc,
    out_ptr,
    partial_ptr,
    M,
    tile,
    num_tiles,
    split,
    m0,
    n0,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    MULTIPLIER: gl.constexpr,
    layout: gl.constexpr,
):
    """Write the scaled tile with one split, else its split's FP32 partial."""
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    on = gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    if SPLIT_K == 1:
        out_ptrs = out_ptr + (m0 + om[:, None]) * N + (n0 + on[None, :])
        out_mask = (m0 + om < M)[:, None] & (n0 + on < N)[None, :]
        gl.store(out_ptrs, acc * MULTIPLIER, mask=out_mask)
    else:
        TILE: gl.constexpr = BLOCK_M * BLOCK_N
        partial_tile = partial_ptr + (split * num_tiles + tile) * TILE
        gl.store(partial_tile + om[:, None] * BLOCK_N + on[None, :], acc)


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_fp32_router_gemv_gfx1250(
    x_ptr,
    weight_ptr,
    out_ptr,
    partial_ptr,
    M,
    K: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    K_SPLIT: gl.constexpr,
    K_CHUNK: gl.constexpr,
    COALESCED: gl.constexpr,
    MULTIPLIER: gl.constexpr,
):
    """FP32 WMMA GEMM of ``x [M, K]`` and a transposed ``weight [N, K]``.

    Program ``pid`` takes output tile ``pid % tiles`` and K split
    ``pid // tiles`` (``K_SPLIT`` values from ``split * K_SPLIT``). With one
    split it writes the scaled tile itself; with more it stores its FP32
    partial for :func:`gluon_fp32_router_gemv_reduce_gfx1250`.
    """
    WAVES: gl.constexpr = gl.num_warps()
    BLOCK_N: gl.constexpr = 16 * WAVES
    gl.static_assert(K_SPLIT % K_CHUNK == 0, "splits span whole chunks")
    EVEN_K: gl.constexpr = K_SPLIT * SPLIT_K == K
    wmma: gl.constexpr = _wmma_layout(WAVES)
    dot_x: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=2)
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=2)
    if COALESCED:
        x_layout: gl.constexpr = _x_load_layout(WAVES, K_CHUNK)
        w_layout: gl.constexpr = _w_load_layout(WAVES, K_CHUNK)
    else:
        x_layout: gl.constexpr = dot_x
        w_layout: gl.constexpr = dot_w

    pid = gl.program_id(0)
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_tiles = gl.cdiv(M, BLOCK_M) * num_n
    tile = pid % num_tiles
    split = pid // num_tiles
    m0 = (tile // num_n) * BLOCK_M
    n0 = (tile % num_n) * BLOCK_N
    k0 = split * K_SPLIT

    # Rows and outputs past the edges read the last one rather than masking;
    # the stores drop them. Offsets stay int32: the launcher bounds M * K,
    # N * K and the partials below 2^31.
    xm = gl.minimum(m0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, x_layout)), M - 1)
    xk = k0 + gl.arange(0, K_CHUNK, gl.SliceLayout(0, x_layout))
    wk = k0 + gl.arange(0, K_CHUNK, gl.SliceLayout(1, w_layout))
    wn = gl.minimum(n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, w_layout)), N - 1)
    x_ptrs = x_ptr + xm[:, None] * K + xk[None, :]
    w_ptrs = weight_ptr + wn[None, :] * K + wk[:, None]

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma)
    # Unrolled so every chunk's loads can issue before the first WMMA. Each
    # weight element is read once per call, so its loads skip the caches.
    for chunk in gl.static_range(K_SPLIT // K_CHUNK):
        x = _load_chunk(
            x_ptrs + chunk * K_CHUNK, xk[None, :] + chunk * K_CHUNK, K, EVEN_K, False
        )
        w = _load_chunk(
            w_ptrs + chunk * K_CHUNK, wk[:, None] + chunk * K_CHUNK, K, EVEN_K, True
        )
        if COALESCED:
            x = gl.convert_layout(x, dot_x)
            w = gl.convert_layout(w, dot_w)
        acc = gl.amd.cdna5.wmma(x, w, acc)
    _store_tile(
        acc, out_ptr, partial_ptr, M, tile, num_tiles, split, m0, n0,
        N, BLOCK_M, BLOCK_N, SPLIT_K, MULTIPLIER, wmma,
    )  # fmt: skip


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_fp32_router_gemv_tdm_gfx1250(
    x_ptr,
    weight_ptr,
    out_ptr,
    partial_ptr,
    M,
    K: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    K_SPLIT: gl.constexpr,
    K_CHUNK: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    MULTIPLIER: gl.constexpr,
):
    """:func:`gluon_fp32_router_gemv_gfx1250` fed by the tensor data mover.

    Same tiles, splits and chunk order, so the same sums bitwise. The TDM
    streams ``x`` and weight chunks into an ``NUM_BUFFERS``-deep LDS ring and
    zero-fills rows, outputs and K past the edges.
    """
    WAVES: gl.constexpr = gl.num_warps()
    BLOCK_N: gl.constexpr = 16 * WAVES
    gl.static_assert(K_SPLIT % K_CHUNK == 0, "splits span whole chunks")
    NUM_CHUNKS: gl.constexpr = K_SPLIT // K_CHUNK
    wmma: gl.constexpr = _wmma_layout(WAVES)
    dot_x: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=2)
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=2)
    tdm: gl.constexpr = gl.amd.cdna5.tdm

    pid = gl.program_id(0)
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_tiles = gl.cdiv(M, BLOCK_M) * num_n
    tile = pid % num_tiles
    split = pid // num_tiles
    m0 = (tile // num_n) * BLOCK_M
    n0 = (tile % num_n) * BLOCK_N
    k0 = split * K_SPLIT

    x_smem: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K_CHUNK, 4]], [BLOCK_M, K_CHUNK], [1, 0]
    )
    w_smem: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K_CHUNK, 4]], [BLOCK_N, K_CHUNK], [1, 0]
    )
    x_bufs = gl.allocate_shared_memory(
        gl.float32, [NUM_BUFFERS, BLOCK_M, K_CHUNK], x_smem
    )
    w_bufs = gl.allocate_shared_memory(
        gl.float32, [NUM_BUFFERS, BLOCK_N, K_CHUNK], w_smem
    )
    x_desc = tdm.make_tensor_descriptor(
        base=x_ptr + m0 * K,
        shape=(M - m0, K),
        strides=(K, 1),
        block_shape=(BLOCK_M, K_CHUNK),
        layout=x_smem,
    )
    w_desc = tdm.make_tensor_descriptor(
        base=weight_ptr + n0 * K,
        shape=(N - n0, K),
        strides=(K, 1),
        block_shape=(BLOCK_N, K_CHUNK),
        layout=w_smem,
    )
    AHEAD: gl.constexpr = NUM_BUFFERS - 1
    for c in gl.static_range(min(AHEAD, NUM_CHUNKS)):
        tdm.async_load(x_desc, [0, k0 + c * K_CHUNK], x_bufs.index(c))
        tdm.async_load(w_desc, [0, k0 + c * K_CHUNK], w_bufs.index(c))
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma)
    for c in gl.static_range(NUM_CHUNKS):
        if c + AHEAD < NUM_CHUNKS:
            ring = (c + AHEAD) % NUM_BUFFERS
            tdm.async_load(x_desc, [0, k0 + (c + AHEAD) * K_CHUNK], x_bufs.index(ring))
            tdm.async_load(w_desc, [0, k0 + (c + AHEAD) * K_CHUNK], w_bufs.index(ring))
        # Two loads per chunk; leave the later chunks' loads in flight.
        tdm.async_wait(2 * (min(c + AHEAD, NUM_CHUNKS - 1) - c))
        x = x_bufs.index(c % NUM_BUFFERS).load(layout=dot_x)
        w = w_bufs.index(c % NUM_BUFFERS).permute([1, 0]).load(layout=dot_w)
        acc = gl.amd.cdna5.wmma(x, w, acc)
    _store_tile(
        acc, out_ptr, partial_ptr, M, tile, num_tiles, split, m0, n0,
        N, BLOCK_M, BLOCK_N, SPLIT_K, MULTIPLIER, wmma,
    )  # fmt: skip


@gluon.jit(launch_metadata=_reduce_launch_metadata, do_not_specialize=("M",))
def gluon_fp32_router_gemv_reduce_gfx1250(
    partial_ptr,
    out_ptr,
    M,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    MULTIPLIER: gl.constexpr,
):
    """Sum a tile's split partials in split order, scale and write it.

    A separate launch: on MI455X a last-arrival reduce inside the GEMM loses
    to it at 32 splits (6.4 against 4.95 us at 17 rows, 78.8 against 30.7 at
    1024).
    """
    layout: gl.constexpr = _reduce_layout(BLOCK_N, gl.num_warps())
    tile = gl.program_id(0)
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_tiles = gl.cdiv(M, BLOCK_M) * num_n
    m0 = (tile // num_n) * BLOCK_M
    n0 = (tile % num_n) * BLOCK_N
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    on = gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    TILE: gl.constexpr = BLOCK_M * BLOCK_N
    partial_tile = partial_ptr + tile * TILE + om[:, None] * BLOCK_N + on[None, :]
    total = gl.load(partial_tile)
    for s in gl.static_range(1, SPLIT_K):
        total += gl.load(partial_tile + s * num_tiles * TILE)
    out_ptrs = out_ptr + (m0 + om[:, None]) * N + (n0 + on[None, :])
    out_mask = (m0 + om < M)[:, None] & (n0 + on < N)[None, :]
    gl.store(out_ptrs, total * MULTIPLIER, mask=out_mask)


def _reduce_topk_launch_metadata(grid, kernel, args):
    """Report the partials read and the logits, ids and weights written."""
    m, n, topk = args["M"], args["N"], args["TOPK"]
    return {
        "name": kernel.name,
        "bytes": (args["SPLIT_K"] + 1) * m * n * 4 + m * topk * 8,
    }


@gluon.jit(launch_metadata=_reduce_topk_launch_metadata, do_not_specialize=("M",))
def gluon_fp32_router_gemv_reduce_sigmoid_topk_gfx1250(
    partial_ptr,
    out_ptr,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    M,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    MULTIPLIER: gl.constexpr,
    EP: gl.constexpr,
    TOPK: gl.constexpr,
    TKP: gl.constexpr,
    NORMALIZE_TOPK_WEIGHTS: gl.constexpr,
    ROUTED_SCALING_FACTOR: gl.constexpr,
):
    """Reduce one token's split partials, then pick its biased-sigmoid top-k.

    One wave per token. The logits are the split partials summed in split
    order and scaled, as :func:`gluon_fp32_router_gemv_reduce_gfx1250`
    computes them, and are written to ``out``; the selection and weights are
    then :func:`gluon_sigmoid_bias_topk_route_gfx1250`'s arithmetic on those
    FP32 logits, so ids, weights and logits are bitwise the two launches'.
    """
    VEC: gl.constexpr = 4 if EP >= 128 else 1
    layout: gl.constexpr = gl.BlockedLayout([VEC], [32], [1], [0])
    token = gl.program_id(0)
    expert = gl.arange(0, EP, layout=layout)
    expert_mask = expert < N
    # The GEMM's partials are tile-major: [split, tile, BLOCK_M, BLOCK_N].
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_tiles = gl.cdiv(M, BLOCK_M) * num_n
    TILE: gl.constexpr = BLOCK_M * BLOCK_N
    tile = (token // BLOCK_M) * num_n + expert // BLOCK_N
    offsets = tile * TILE + (token % BLOCK_M) * BLOCK_N + expert % BLOCK_N
    total = gl.load(partial_ptr + offsets, mask=expert_mask, other=0.0)
    for s in gl.static_range(1, SPLIT_K):
        total += gl.load(
            partial_ptr + offsets + s * num_tiles * TILE, mask=expert_mask, other=0.0
        )
    logits = total * MULTIPLIER
    gl.store(out_ptr + token * N + expert, logits, mask=expert_mask)

    logits = gl.where(expert_mask, logits, -float("inf"))
    # Match torch.sigmoid, including large finite logits.
    abs_logits = gl.where(logits < 0, -logits, logits)
    exp_neg = gl.exp(-abs_logits)
    scores = gl.where(
        logits >= 0, gl.fdiv(1.0, 1.0 + exp_neg), gl.fdiv(exp_neg, 1.0 + exp_neg)
    )
    bias = gl.load(bias_ptr + expert, mask=expert_mask, other=0.0).to(gl.float32)
    choice = scores + bias
    choice = gl.where(expert_mask & (choice == choice), choice, -float("inf"))

    topk_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    topk_lane = gl.arange(0, TKP, layout=topk_layout)
    selected_ids = gl.zeros([TKP], gl.int32, topk_layout)
    selected_weights = gl.zeros([TKP], gl.float32, topk_layout)
    sentinel = gl.full([EP], N, gl.int32, layout)
    for rank in gl.static_range(TOPK):
        maximum = gl.max(choice, axis=0)
        selected = gl.min(
            gl.where((choice == maximum) & expert_mask, expert, sentinel), axis=0
        )
        weight = gl.sum(gl.where(expert == selected, scores, 0.0), axis=0)
        selected_ids = gl.where(topk_lane == rank, selected, selected_ids)
        selected_weights = gl.where(topk_lane == rank, weight, selected_weights)
        choice = gl.where(expert == selected, -float("inf"), choice)
    if NORMALIZE_TOPK_WEIGHTS:
        denominator = gl.sum(selected_weights, axis=0)
        denominator = gl.where(denominator != 0.0, denominator, 1.0)
        selected_weights = selected_weights / denominator
    selected_weights = selected_weights * ROUTED_SCALING_FACTOR
    topk_mask = topk_lane < TOPK
    gl.store(topk_ids_ptr + token * TOPK + topk_lane, selected_ids, mask=topk_mask)
    gl.store(
        topk_weights_ptr + token * TOPK + topk_lane, selected_weights, mask=topk_mask
    )


def transpose_fp32_router_weight_gfx1250(weight: torch.Tensor) -> torch.Tensor:
    """Transpose a canonical ``[K, N]`` router weight to the ``[N, K]`` operand."""
    if weight.ndim != 2 or weight.dtype != torch.float32 or not weight.is_cuda:
        raise ValueError("router weight must be a two-dimensional FP32 GPU tensor")
    return weight.T.contiguous()


def _split_k(k: int) -> tuple[int, int]:
    """``(SPLIT_K, K_SPLIT)`` for rows of ``k`` values: whole chunks per split."""
    split_k = max(1, min(_MAX_SPLIT_K, k // _MIN_SPLIT_K_SPAN))
    k_split = triton.cdiv(triton.cdiv(k, split_k), _K_CHUNK) * _K_CHUNK
    # Rounding up to whole chunks can leave the last splits empty; drop them.
    return triton.cdiv(k, k_split), k_split


def _tile_config(rows: int) -> tuple[int, int, str]:
    return next(config for bound, config in _TILE_CONFIGS if rows <= bound)


def _waves(n: int, waves: int) -> int:
    # Fewer waves when the output tiles would mostly overhang N.
    while waves > 1 and n <= 16 * (waves // 2):
        waves //= 2
    return waves


def _num_tiles(rows: int, n: int) -> int:
    block_m, waves, _ = _tile_config(rows)
    return triton.cdiv(rows, block_m) * triton.cdiv(n, 16 * _waves(n, waves))


def _partial_numel(rows: int, n: int, k: int) -> int:
    block_m, waves, _ = _tile_config(rows)
    split_k = _split_k(k)[0]
    if split_k == 1:
        return 1
    return split_k * _num_tiles(rows, n) * block_m * 16 * _waves(n, waves)


def _launches(x, weight, out, partial, rows: int, multiplier: float, route):
    """``(kernel, grid, args, options)`` of the GEMM and, when split, the reduce.

    ``route`` is None, or ``(bias, ids, weights, topk, scale, normalize)`` to
    reduce and select each token's biased-sigmoid top-k in one launch.
    """
    k, n = x.shape[1], weight.shape[0]
    block_m, waves, loads = _tile_config(rows)
    waves = _waves(n, waves)
    split_k, k_split = _split_k(k)
    tiles = _num_tiles(rows, n)
    common = dict(
        K=k,
        N=n,
        BLOCK_M=block_m,
        SPLIT_K=split_k,
        K_SPLIT=k_split,
        K_CHUNK=_K_CHUNK,
        MULTIPLIER=float(multiplier),
        num_warps=waves,
        **extern_compile_options(),
    )
    if loads == _TDM:
        gemm = gluon_fp32_router_gemv_tdm_gfx1250
        options = dict(common, NUM_BUFFERS=_TDM_BUFFERS)
    else:
        gemm = gluon_fp32_router_gemv_gfx1250
        options = dict(common, COALESCED=loads == _COALESCED)
    launches = [(gemm, (tiles * split_k,), (x, weight, out, partial, rows), options)]
    if route is not None:
        if split_k == 1:
            raise ValueError("the fused top-k reduces split partials; K is too short")
        bias, ids, route_weights, topk, scale, normalize = route
        route_options = dict(
            N=n,
            BLOCK_M=block_m,
            BLOCK_N=16 * waves,
            SPLIT_K=split_k,
            MULTIPLIER=float(multiplier),
            EP=_next_pow2(n),
            TOPK=topk,
            TKP=_next_pow2(topk),
            NORMALIZE_TOPK_WEIGHTS=normalize,
            ROUTED_SCALING_FACTOR=float(scale),
            num_warps=1,
            **extern_compile_options(),
        )
        launches.append(
            (
                gluon_fp32_router_gemv_reduce_sigmoid_topk_gfx1250,
                (rows,),
                (partial, out, bias, ids, route_weights, rows),
                route_options,
            )
        )
    elif split_k > 1:
        reduce_options = dict(
            N=n,
            BLOCK_M=block_m,
            BLOCK_N=16 * waves,
            SPLIT_K=split_k,
            MULTIPLIER=float(multiplier),
            num_warps=_REDUCE_WAVES,
            **extern_compile_options(),
        )
        launches.append(
            (
                gluon_fp32_router_gemv_reduce_gfx1250,
                (tiles,),
                (partial, out, rows),
                reduce_options,
            )
        )
    return launches


def _next_pow2(value: int) -> int:
    return 1 << (max(1, value) - 1).bit_length()


def _compile_router_variants(x, weight, multiplier: float, route) -> None:
    """Compile, without launching, the variants every row-count bucket selects.

    Rows are a runtime argument, but the row tile is compile-time, so a
    bucket startup never reached would compile while serving.
    """
    k, n = x.shape[1], weight.shape[0]
    for rows, _ in _TILE_CONFIGS:
        rows_in = x.new_empty((rows, k))
        out = x.new_empty((rows, n))
        partial = x.new_empty((_partial_numel(rows, n, k),))
        bucket_route = None
        if route is not None:
            bias, _, _, topk, scale, normalize = route
            bucket_route = (
                bias,
                x.new_empty((rows, topk), dtype=torch.int32),
                x.new_empty((rows, topk)),
                topk,
                scale,
                normalize,
            )
        for kernel, _, args, options in _launches(
            rows_in, weight, out, partial, rows, multiplier, bucket_route
        ):
            compile_ahead(kernel, *args, **options)


def _check_router_operands(x: torch.Tensor, weight: torch.Tensor) -> None:
    if (
        x.ndim != 2
        or x.dtype != torch.float32
        or not x.is_cuda
        or not x.is_contiguous()
    ):
        raise ValueError("x must be contiguous FP32 GPU rows")
    if (
        weight.ndim != 2
        or weight.shape[1] != x.shape[1]
        or weight.dtype != torch.float32
        or weight.device != x.device
        or not weight.is_contiguous()
    ):
        raise ValueError("weight must be contiguous transposed FP32 [N, K] beside x")
    n, k = weight.shape
    # The kernels keep element offsets in int32: rows and outputs times K,
    # and the partials of the largest launch.
    if max(MAX_ROWS, n) * k >= 2**31 or _partial_numel(MAX_ROWS, n, k) >= 2**31:
        raise ValueError(f"router of {n} x {k} exceeds int32 element offsets")


def launch_gluon_fp32_router_gemv_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    multiplier: float,
    *,
    warm_variants: bool,
) -> torch.Tensor:
    """Project FP32 rows through a transposed router weight.

    The split-K FP32 WMMA GEMM and a reduce of its partials run up to
    ``MAX_ROWS`` rows at a time; a row's logits do not depend on the other
    rows of the batch.

    Args:
        x: Contiguous FP32 ``[M, K]`` rows.
        weight: Contiguous FP32 ``[N, K]`` weight from
            :func:`transpose_fp32_router_weight_gfx1250`.
        multiplier: Scale applied to every logit.
        warm_variants: Also compile, without launching, the variants every
            other row-count bucket picks (startup warmup).

    Returns:
        FP32 ``[M, N]`` logits.
    """
    _check_router_operands(x, weight)
    rows, k = x.shape
    n = weight.shape[0]
    if warm_variants:
        _compile_router_variants(x, weight, multiplier, None)
    if rows == 0:
        return x.new_empty((0, n))
    out = torch.empty((rows, n), dtype=torch.float32, device=x.device)
    partial = torch.empty(
        (_partial_numel(min(rows, MAX_ROWS), n, k),),
        dtype=torch.float32,
        device=x.device,
    )
    for start in range(0, rows, MAX_ROWS):
        stop = min(rows, start + MAX_ROWS)
        for kernel, grid, args, options in _launches(
            x[start:stop],
            weight,
            out[start:stop],
            partial,
            stop - start,
            multiplier,
            None,
        ):
            kernel[grid](*args, **options)
    return out


# The fused top-k keeps one wave's selection over every expert in registers.
SIGMOID_TOPK_MAX_EXPERTS = 1024
SIGMOID_TOPK_MAX_TOPK = 16


def supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(
    rows: int, hidden: int, experts: int, topk: int
) -> bool:
    """Whether :func:`launch_gluon_fp32_router_gemv_sigmoid_topk_gfx1250`
    serves a router of ``experts`` x ``hidden`` over ``rows`` tokens: the
    GEMM must split K (the selection reduces its partials) and one launch
    must cover the rows."""
    return (
        1 <= rows <= MAX_ROWS
        and experts <= SIGMOID_TOPK_MAX_EXPERTS
        and 0 < topk <= min(experts, SIGMOID_TOPK_MAX_TOPK)
        and _split_k(hidden)[0] > 1
    )


def launch_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    multiplier: float,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float,
    normalize_topk_weights: bool,
    *,
    warm_variants: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Router logits and their biased-sigmoid top-k in two launches.

    The split-K GEMM of :func:`launch_gluon_fp32_router_gemv_gfx1250` runs
    unchanged; its reduce also selects each token's experts, which replaces
    the reduce and the separate top-k launch. Logits, ids and weights are
    bitwise those of the GEMM followed by
    ``launch_gluon_sigmoid_bias_topk_route_gfx1250``.

    Args:
        x: Contiguous FP32 ``[M, K]`` rows, ``1 <= M <= MAX_ROWS``.
        weight: Contiguous FP32 ``[N, K]`` weight from
            :func:`transpose_fp32_router_weight_gfx1250`.
        multiplier: Scale applied to every logit.
        correction_bias: Contiguous selection-only bias ``[N]`` beside ``x``.
        topk: Experts selected per token.
        routed_scaling_factor: Scale applied to the selected weights.
        normalize_topk_weights: Divide the selected sigmoid scores by their sum.
        warm_variants: Also compile, without launching, the variants every
            other row-count bucket picks (startup warmup).

    Returns:
        ``(logits, topk_weights, topk_ids)``: FP32 ``[M, N]``, FP32
        ``[M, topk]`` and INT32 ``[M, topk]``.
    """
    _check_router_operands(x, weight)
    rows, k = x.shape
    n = weight.shape[0]
    if not supports_gluon_fp32_router_gemv_sigmoid_topk_gfx1250(rows, k, n, topk):
        raise ValueError(
            f"fused router top-k does not serve {rows} rows of a {n} x {k} router "
            f"with top-{topk}"
        )
    if (
        correction_bias.shape != (n,)
        or correction_bias.device != x.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError(f"correction bias must be contiguous [{n}] beside x")
    route = (
        correction_bias,
        None,
        None,
        topk,
        routed_scaling_factor,
        normalize_topk_weights,
    )
    if warm_variants:
        _compile_router_variants(x, weight, multiplier, route)
    out = torch.empty((rows, n), dtype=torch.float32, device=x.device)
    ids = torch.empty((rows, topk), dtype=torch.int32, device=x.device)
    weights = torch.empty((rows, topk), dtype=torch.float32, device=x.device)
    partial = torch.empty(
        (_partial_numel(rows, n, k),), dtype=torch.float32, device=x.device
    )
    route = (
        correction_bias,
        ids,
        weights,
        topk,
        routed_scaling_factor,
        normalize_topk_weights,
    )
    for kernel, grid, args, options in _launches(
        x, weight, out, partial, rows, multiplier, route
    ):
        kernel[grid](*args, **options)
    return out, weights, ids
