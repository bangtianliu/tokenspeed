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
# 8192 x 256 router. Decode sizes stream the weight with the tensor data
# mover into a four-deep LDS ring (3.5 us at 1 to 16 rows with the reduce,
# against 5.0-5.7 with per-lane loads, which one wave per CU leaves
# latency-bound); larger batches load K-contiguous rows and convert (7.5 us
# at 160 rows, 30.9 at 1024 against hipBLASLt's 98 and 115 us).
_TDM = "tdm"
_COALESCED = "coalesced"
_TILE_CONFIGS: tuple[tuple[int, tuple[int, int, str]], ...] = (
    (16, (16, 2, _TDM)),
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


def _launches(x, weight, out, partial, rows: int, multiplier: float):
    """``(kernel, grid, args, options)`` of the GEMM and, when split, the reduce."""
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
    if split_k > 1:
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


def _compile_router_variants(x, weight, multiplier: float) -> None:
    """Compile, without launching, the variants every row-count bucket selects.

    Rows are a runtime argument, but the row tile is compile-time, so a
    bucket startup never reached would compile while serving.
    """
    k, n = x.shape[1], weight.shape[0]
    for rows, _ in _TILE_CONFIGS:
        rows_in = x.new_empty((rows, k))
        out = x.new_empty((rows, n))
        partial = x.new_empty((_partial_numel(rows, n, k),))
        for kernel, _, args, options in _launches(
            rows_in, weight, out, partial, rows, multiplier
        ):
            compile_ahead(kernel, *args, **options)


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
    rows, k = x.shape
    n = weight.shape[0]
    # The kernels keep element offsets in int32: rows and outputs times K,
    # and the partials of the largest launch.
    if max(MAX_ROWS, n) * k >= 2**31 or _partial_numel(MAX_ROWS, n, k) >= 2**31:
        raise ValueError(f"router of {n} x {k} exceeds int32 element offsets")
    if warm_variants:
        _compile_router_variants(x, weight, multiplier)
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
            x[start:stop], weight, out[start:stop], partial, stop - start, multiplier
        ):
            kernel[grid](*args, **options)
    return out
