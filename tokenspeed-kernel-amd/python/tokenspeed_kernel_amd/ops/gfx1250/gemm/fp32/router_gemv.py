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
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_stores
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

# Most rows one launch takes; more go to torch.addmm. The partials grow with
# the rows (SPLIT_K * rows * N floats), and past this hipBLASLt's FP32 GEMM
# is within 1.7x while the launch would hold a 16 MB scratch.
MAX_ROWS = 1024
# K splits of one launch and K values per WMMA chunk (16x16x4 FP32
# instructions). Both depend only on K, never on the row count, so every row
# accumulates in the same order whatever batch it is in.
_MAX_SPLIT_K = 16
_K_CHUNK = 64
# A split spans at least this many K values; shorter rows take fewer splits.
_MIN_SPLIT_K_SPAN = 512

# Row tiles by the largest row count each serves, as (BLOCK_M, waves,
# coalesced loads). Swept on MI455X in HIP-graph replays over 16 weight
# copies, 8192 x 256 router: one wave loading straight into WMMA operands
# wins at decode sizes (9.7 us at 8 rows against hipBLASLt's 93 us, 6.0 us
# since the reduction's loads stopped being volatile); larger
# batches load K-contiguous rows and convert (12.7 us at 160 rows, 39 us at
# 1024 against 98 and 115 us).
_TILE_CONFIGS: tuple[tuple[int, tuple[int, int, bool]], ...] = (
    (16, (16, 1, False)),
    (512, (16, 2, True)),
    (MAX_ROWS, (32, 2, True)),
)


def _launch_metadata(grid, kernel, args):
    """Report FP32 WMMA work and operand traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    return {
        "name": kernel.name,
        "flops32": 2 * m * n * k,
        "bytes": (n * k + m * k + m * n) * 4,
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


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("M",))
def gluon_fp32_router_gemv_gfx1250(
    x_ptr,
    weight_ptr,
    out_ptr,
    partial_ptr,
    counter_ptr,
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
    split it writes the scaled tile itself. With more, each program stores
    its FP32 partial and bumps the tile's arrival counter; the last to arrive
    sums the partials in split order (so the result does not depend on
    arrival order), scales and writes the tile, and rezeroes the counter.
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
    # the store drops them. Offsets stay int32: the launcher bounds M * K and
    # N * K below 2^31.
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

    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma))
    on = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma))
    out_ptrs = out_ptr + (m0 + om[:, None]) * N + (n0 + on[None, :])
    out_mask = (m0 + om < M)[:, None] & (n0 + on < N)[None, :]
    if SPLIT_K == 1:
        gl.store(out_ptrs, acc * MULTIPLIER, mask=out_mask)
    else:
        TILE: gl.constexpr = BLOCK_M * BLOCK_N
        partial_tile = partial_ptr + tile * TILE + om[:, None] * BLOCK_N + on[None, :]
        stride_split = num_tiles * TILE
        # The programs of a tile can run on different XCDs: ".cg" stores and
        # loads work at device scope, so the arrival publishes them once every
        # wave's stores have landed (the wait and the barrier). The arrival
        # acquires, so the last program's partial loads cannot run ahead of
        # it; they are not volatile, so all SPLIT_K of them issue together
        # (volatile loads issued one at a time, 9.8 us against 6.0 at 1 row).
        gl.store(partial_tile + split * stride_split, acc, cache_modifier=".cg")
        wait_stores()
        gl.barrier()
        arrived = gl.atomic_add(counter_ptr + tile, 1, sem="acquire", scope="gpu")
        if arrived == SPLIT_K - 1:
            gl.store(counter_ptr + tile, 0)
            total = gl.load(partial_tile, cache_modifier=".cg")
            for s in gl.static_range(1, SPLIT_K):
                total += gl.load(partial_tile + s * stride_split, cache_modifier=".cg")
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


def _tile_config(rows: int) -> tuple[int, int, bool]:
    return next(config for bound, config in _TILE_CONFIGS if rows <= bound)


def _waves(n: int, waves: int) -> int:
    # Fewer waves when the output tiles would mostly overhang N.
    while waves > 1 and n <= 16 * (waves // 2):
        waves //= 2
    return waves


def _num_tiles(rows: int, n: int) -> int:
    block_m, waves, _ = _tile_config(rows)
    return triton.cdiv(rows, block_m) * triton.cdiv(n, 16 * _waves(n, waves))


def gluon_fp32_router_gemv_num_counters_gfx1250(rows: int, n: int, k: int) -> int:
    """Arrival counters a launch of ``rows`` rows needs; 0 when it does not split K."""
    if rows > MAX_ROWS or _split_k(k)[0] == 1:
        return 0
    return _num_tiles(rows, n)


def _launch(x, weight, out, partial, counters, rows: int, multiplier: float):
    k, n = x.shape[1], weight.shape[0]
    block_m, waves, coalesced = _tile_config(rows)
    split_k, k_split = _split_k(k)
    grid = (_num_tiles(rows, n) * split_k,)
    args = (x, weight, out, partial, counters, rows)
    options = dict(
        K=k,
        N=n,
        BLOCK_M=block_m,
        SPLIT_K=split_k,
        K_SPLIT=k_split,
        K_CHUNK=_K_CHUNK,
        COALESCED=coalesced,
        MULTIPLIER=float(multiplier),
        num_warps=_waves(n, waves),
        **extern_compile_options(),
    )
    return grid, args, options


def _partial_numel(rows: int, n: int, k: int) -> int:
    block_m, waves, _ = _tile_config(rows)
    split_k = _split_k(k)[0]
    if split_k == 1:
        return 1
    return split_k * _num_tiles(rows, n) * block_m * 16 * _waves(n, waves)


def _compile_router_variants(x, weight, multiplier: float) -> None:
    """Compile, without launching, the variant every row-count bucket selects.

    Rows are a runtime argument, but the row tile is compile-time, so a
    bucket startup never reached would compile while serving.
    """
    k, n = x.shape[1], weight.shape[0]
    for rows, _ in _TILE_CONFIGS:
        rows_in = x.new_empty((rows, k))
        out = x.new_empty((rows, n))
        partial = x.new_empty((_partial_numel(rows, n, k),))
        counters = torch.zeros(
            max(1, _num_tiles(rows, n)), dtype=torch.int32, device=x.device
        )
        _, args, options = _launch(
            rows_in, weight, out, partial, counters, rows, multiplier
        )
        compile_ahead(gluon_fp32_router_gemv_gfx1250, *args, **options)


def launch_gluon_fp32_router_gemv_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    multiplier: float,
    counters: torch.Tensor,
    *,
    warm_variants: bool,
) -> torch.Tensor:
    """Project FP32 rows through a transposed router weight.

    Up to ``MAX_ROWS`` rows run the split-K FP32 WMMA GEMM, whose logits for a
    row do not depend on the other rows of the batch; more take hipBLASLt with
    ``multiplier`` as alpha.

    Args:
        x: Contiguous FP32 ``[M, K]`` rows.
        weight: Contiguous FP32 ``[N, K]`` weight from
            :func:`transpose_fp32_router_weight_gfx1250`.
        multiplier: Scale applied to every logit.
        counters: Zeroed int32 arrival counters, at least
            ``gluon_fp32_router_gemv_num_counters_gfx1250(M, N, K)`` of them;
            the launch leaves them zeroed.
        warm_variants: Also compile, without launching, the variant every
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
    # The kernel keeps element offsets in int32 (rows and outputs times K).
    if max(MAX_ROWS, n) * k >= 2**31:
        raise ValueError(f"router of {n} x {k} exceeds int32 element offsets")
    if warm_variants:
        _compile_router_variants(x, weight, multiplier)
    if rows == 0:
        return x.new_empty((0, n))
    out = torch.empty((rows, n), dtype=torch.float32, device=x.device)
    if rows > MAX_ROWS:
        # hipBLASLt applies alpha once to the finished FP32 dot product.
        return torch.addmm(out, x, weight.T, beta=0, alpha=multiplier)
    num_counters = gluon_fp32_router_gemv_num_counters_gfx1250(rows, n, k)
    if num_counters and (
        counters.dtype != torch.int32
        or counters.device != x.device
        or not counters.is_contiguous()
        or counters.numel() < num_counters
    ):
        raise ValueError(
            f"gfx1250 FP32 router GEMM needs {num_counters} contiguous int32 "
            f"counters on {x.device}"
        )
    partial = torch.empty(
        (_partial_numel(rows, n, k),), dtype=torch.float32, device=x.device
    )
    grid, args, options = _launch(x, weight, out, partial, counters, rows, multiplier)
    gluon_fp32_router_gemv_gfx1250[grid](*args, **options)
    return out
