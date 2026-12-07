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

"""The Lamport route scatter: Muse's expert-TP route reduction fused with the
routed RMSNorm and top-k sum, one launch per MoE layer."""

from __future__ import annotations

import itertools

import torch
from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_group_heap_base,
    _iris_sanitize_lamport_bf16x2,
    _iris_subgroup_any,
    _iris_subgroup_any_wave32,
    iris_arch_policy,
)
from tokenspeed_kernel.platform import current_platform

MUSE_ROUTE_SCATTER_WIDTH = 4096
MUSE_ROUTE_SCATTER_TOPK = 8
# Decode and verify batches (32 requests of eight verify rows), mixed rounds
# that add a prompt's rows to them, and prefill graphs of up to 512 tokens,
# whose route all-reduce RCCL served at ~100 us per call inside Muse Spark's
# TP4 prefill graphs (86 rows).
MUSE_ROUTE_SCATTER_MAX_ROWS = 512
# Sixteen waves keep a row's eight routes from four ranks in registers.
_WAVES = 16
# Sender workgroups per row, most first; each divides the eight routes.
_SENDER_CHOICES = (8, 4, 2, 1)
# Dispatch waves of workgroups (one per CU) a launch spreads its senders over.
_SENDER_WAVES = 2


def route_scatter_senders(rows: int, compute_units: int) -> int:
    """Sender workgroups per row for a launch of ``rows`` rows.

    The most senders whose ``rows * (senders + 1)`` workgroups fit two
    dispatch waves. More short senders hide the remote-store latency of a
    small batch; past two waves their dispatch costs more than they save.
    MI455X TP4 (256 CUs), graph replay, 8 / 4 / 2 / 1 senders: 32 rows
    14.9 / 15.9 / 20.7 / 29.9 us, 64 rows 19.0 / 16.8 / 21.2 / 31.0,
    128 rows 28.3 / 24.9 / 22.3 / 32.0, 256 rows 57.3 / 51.2 / 43.0 / 33.1.
    """
    for senders in _SENDER_CHOICES:
        if rows * (senders + 1) <= _SENDER_WAVES * compute_units:
            return senders
    return _SENDER_CHOICES[-1]


# A BF16 pair whose halves are both negative zero: an empty mailbox word.
_EMPTY = gl.constexpr(0x80008000)


@gluon.jit
def _route_scatter_wait_owner(
    words_ptr, slot, WORDS_PER_THREAD: gl.constexpr, WARP_SIZE: gl.constexpr
):
    """Reload one peer's packed BF16 row until no word holds the empty marker."""
    THREADS: gl.constexpr = slot.shape[0] // WORDS_PER_THREAD
    slot = gl.reshape(slot, [THREADS, WORDS_PER_THREAD])
    waiting = True
    words = gl.zeros_like(slot).to(gl.uint32)
    while waiting:
        words = gl.amd.cdna4.buffer_load(words_ptr, slot, cache=".cv")
        missing = ((words >> 16) == 0x8000).to(gl.int32)
        if WARP_SIZE == 64:
            waiting = _iris_subgroup_any(gl.max(missing, 1))
        else:
            waiting = _iris_subgroup_any_wave32(gl.max(missing, 1))
    return gl.reshape(words, [THREADS * WORDS_PER_THREAD])


@gluon.jit
def _route_words(
    routes_words, route_map, route, half_stride, pair, HAS_MAP: gl.constexpr
):
    """This rank's partial route ``route`` as BF16 pairs; zeros when unmapped.

    Without a map the routes are in token order, every row defined."""
    if HAS_MAP:
        source = gl.load(route_map + route)
    else:
        source = route
    words = gl.amd.cdna4.buffer_load(
        routes_words,
        gl.maximum(source, 0) * half_stride + pair,
        mask=(pair >= 0) & (source >= 0),
        other=0,
    )
    return _iris_sanitize_lamport_bf16x2(words)


@gluon.jit
def _route_scatter_send(
    routes_words,
    route_map,
    route_words_box,
    heaps,
    half_stride,
    row,
    slot,
    owner,
    stage,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    PAIRS: gl.constexpr,
    TOPK: gl.constexpr,
    BOX_ROWS: gl.constexpr,
    HAS_MAP: gl.constexpr,
    layout: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Push this rank's partial route ``slot`` of ``row`` to the row's owner."""
    pair = gl.arange(0, PAIRS, layout=layout)
    local = _route_words(
        routes_words, route_map, row * TOPK + slot, half_stride, pair, HAS_MAP
    )
    box = (
        ((stage * WORLD_SIZE + RANK) * BOX_ROWS + row // WORLD_SIZE) * TOPK + slot
    ) * PAIRS + pair
    offset = route_words_box.to(gl.uint64) - _iris_group_heap_base(RANK, heaps)
    destination = gl.multiple_of(
        (_iris_group_heap_base(owner, heaps) + offset).to(gl.pointer_type(gl.uint32)),
        16,
    )
    gl.amd.cdna4.buffer_store(local, destination, box, cache=PEER_SIGNAL_STORE_CACHE)


@gluon.jit
def _route_scatter_own(
    routes_words,
    route_map,
    route_weights,
    norm_weight,
    output_words,
    route_words_box,
    sum_words_box,
    heaps,
    half_stride,
    row,
    stage,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    WIDTH: gl.constexpr,
    TOPK: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    BOX_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    WEIGHT_OFFSET: gl.constexpr,
    HAS_MAP: gl.constexpr,
    WORDS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WARP_SIZE: gl.constexpr,
    layout: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Complete the row's routes, normalize, weight and sum them, and publish
    the sum to the peers.

    Each thread holds the same columns of all TOPK routes, so the routes'
    variances take one workgroup reduction and their weighted sum none.
    """
    PAIRS: gl.constexpr = WIDTH // 2
    routes_layout: gl.constexpr = gl.BlockedLayout(
        [TOPK, WORDS_PER_THREAD], [1, WARP_SIZE], [1, NUM_WARPS], [1, 0]
    )
    pair = gl.arange(0, PAIRS, layout=gl.SliceLayout(0, routes_layout))[None, :]
    slots = gl.arange(0, TOPK, layout=gl.SliceLayout(1, routes_layout))
    routes = row * TOPK + slots
    if HAS_MAP:
        sources = gl.load(route_map + routes)
    else:
        sources = routes
    local = _iris_sanitize_lamport_bf16x2(
        gl.amd.cdna4.buffer_load(
            routes_words,
            gl.maximum(sources, 0)[:, None] * half_stride + pair,
            mask=(sources >= 0)[:, None] & (pair >= 0),
            other=0,
        )
    )
    route_weight = gl.load(route_weights + routes)
    weight_words = gl.amd.cdna4.buffer_load(
        norm_weight.to(gl.pointer_type(gl.uint32), bitcast=True), pair
    )
    # The norm weight's center is added with BF16 rounding, as the unfused
    # routed sum does.
    weight_even = (
        ((weight_words << 16).to(gl.float32, bitcast=True) + WEIGHT_OFFSET)
        .to(gl.bfloat16)
        .to(gl.float32)
    )
    weight_odd = (
        ((weight_words & 0xFFFF0000).to(gl.float32, bitcast=True) + WEIGHT_OFFSET)
        .to(gl.bfloat16)
        .to(gl.float32)
    )
    box = (
        (stage * WORLD_SIZE * BOX_ROWS + row // WORLD_SIZE) * TOPK + slots[:, None]
    ) * PAIRS + pair
    PEER_STRIDE: gl.constexpr = BOX_ROWS * TOPK * PAIRS
    # Every peer's TOPK routes; each wave polls its own words.
    waiting = True
    # Loop-carried: the tuple's types must not change across iterations.
    received = ()
    for _ in gl.static_range(1, WORLD_SIZE):
        received += (gl.zeros_like(local),)
    while waiting:
        missing = gl.zeros([TOPK, PAIRS], gl.int32, routes_layout)
        loaded = ()
        for delta in gl.static_range(1, WORLD_SIZE):
            peer = (RANK + delta) % WORLD_SIZE
            words = gl.amd.cdna4.buffer_load(
                route_words_box, box + peer * PEER_STRIDE, cache=".cv"
            )
            loaded += (words,)
            missing |= ((words >> 16) == 0x8000).to(gl.int32)
        received = loaded
        # Each thread's words of all routes from all peers, one flag per lane.
        lanes = gl.max(
            gl.reshape(gl.max(missing, 0), [NUM_WARPS * WARP_SIZE, WORDS_PER_THREAD]),
            1,
        )
        if WARP_SIZE == 64:
            waiting = _iris_subgroup_any(lanes)
        else:
            waiting = _iris_subgroup_any_wave32(lanes)
    # Consumed: peers rewrite these slots three launches later, after this
    # launch's results reached them.
    empty = gl.full([TOPK, PAIRS], _EMPTY, gl.uint32, routes_layout)
    for delta in gl.static_range(1, WORLD_SIZE):
        peer = (RANK + delta) % WORLD_SIZE
        gl.amd.cdna4.buffer_store(
            empty, route_words_box, box + peer * PEER_STRIDE, cache=".wt"
        )
    # Sum the partial routes in FP32 rank order and round to BF16, as the
    # route all-reduce does, then normalize as the routed sum does.
    for peer in gl.static_range(WORLD_SIZE):
        if peer == RANK:
            words = local
        else:
            words = received[(peer - RANK + WORLD_SIZE) % WORLD_SIZE - 1]
        if peer == 0:
            route_even = (words << 16).to(gl.float32, bitcast=True)
            route_odd = (words & 0xFFFF0000).to(gl.float32, bitcast=True)
        else:
            route_even += (words << 16).to(gl.float32, bitcast=True)
            route_odd += (words & 0xFFFF0000).to(gl.float32, bitcast=True)
    product_even = route_even.to(gl.bfloat16).to(gl.float32) * weight_even
    product_odd = route_odd.to(gl.bfloat16).to(gl.float32) * weight_odd
    variance = (
        gl.sum(product_even * product_even + product_odd * product_odd, 1) / WIDTH
    )
    inv_rms = gl.rsqrt(variance + EPS)[:, None]
    scale = route_weight[:, None]
    acc_even = gl.sum(product_even * inv_rms * scale, 0)
    acc_odd = gl.sum(product_odd * inv_rms * scale, 0)
    even_bits = acc_even.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    odd_bits = acc_odd.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    # Every rank stores the same bits, negative zero sent as zero included.
    words = gl.convert_layout(
        _iris_sanitize_lamport_bf16x2(even_bits | (odd_bits << 16)), layout
    )
    flat = gl.arange(0, PAIRS, layout=layout)
    gl.amd.cdna4.buffer_store(words, output_words, row * PAIRS + flat)
    box = ((stage * WORLD_SIZE + RANK) * MAX_ROWS + row) * PAIRS + flat
    offset = sum_words_box.to(gl.uint64) - _iris_group_heap_base(RANK, heaps)
    for delta in gl.static_range(1, WORLD_SIZE):
        peer = (RANK + delta) % WORLD_SIZE
        destination = gl.multiple_of(
            (_iris_group_heap_base(peer, heaps) + offset).to(
                gl.pointer_type(gl.uint32)
            ),
            16,
        )
        gl.amd.cdna4.buffer_store(
            words, destination, box, cache=PEER_SIGNAL_STORE_CACHE
        )


@gluon.jit
def _route_scatter_receive(
    output_words,
    sum_words_box,
    row,
    owner,
    stage,
    WORLD_SIZE: gl.constexpr,
    PAIRS: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    WORDS_PER_THREAD: gl.constexpr,
    WARP_SIZE: gl.constexpr,
    layout: gl.constexpr,
):
    """Wait for the owner's sum of the row, store it and clear its slot."""
    pair = gl.arange(0, PAIRS, layout=layout)
    box = ((stage * WORLD_SIZE + owner) * MAX_ROWS + row) * PAIRS + pair
    words = _route_scatter_wait_owner(sum_words_box, box, WORDS_PER_THREAD, WARP_SIZE)
    gl.amd.cdna4.buffer_store(
        gl.full([PAIRS], _EMPTY, gl.uint32, layout), sum_words_box, box, cache=".wt"
    )
    gl.amd.cdna4.buffer_store(words, output_words, row * PAIRS + pair)


@gluon.jit
def iris_fused_lamport_route_scatter_muse_moetail(
    routes,
    route_map,
    route_weights,
    norm_weight,
    output,
    route_box,
    sum_box,
    epochs,
    heaps,
    row_stride,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    WIDTH: gl.constexpr,
    TOPK: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    WEIGHT_OFFSET: gl.constexpr,
    HAS_MAP: gl.constexpr,
    WORDS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WARP_SIZE: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    SENDERS: gl.constexpr,
):
    """Reduce expert-TP partial routes on each row's owner, normalize and sum
    them there, and hand every rank the BF16 sums.

    Grid (rows, SENDERS + 1). Row ``r``'s owner is rank ``r % WORLD_SIZE``.
    Workgroup ``(r, j < SENDERS)`` pushes this rank's partial routes ``s`` of
    row ``r`` with ``s // (TOPK // SENDERS) == j``, read through ``route_map``
    (-1: zeros), into the owner's route mailbox; without a map (``HAS_MAP``
    off) route ``s`` of row ``r`` is routes row ``r * TOPK + s``. The last
    workgroup of a row, on the owner, waits for the peers' routes, sums each
    in FP32 rank order, rounds to BF16, applies the routed RMSNorm and route
    weight, sums the routes in FP32 and pushes the BF16 row to every peer; on
    the other ranks it waits for that row. Waiting workgroups are the last
    role so that every sender dispatches first.

    ``epochs`` holds one stage of three per row, which every workgroup of
    the row reads and only the waiting one advances: on the owner the
    senders send nothing, and elsewhere the row's sum arrives only after the
    owner received this rank's routes, which its senders pushed after
    reading the stage. Launches may therefore use any ``SENDERS``.
    """
    gl.static_assert(WORLD_SIZE == 4 or WORLD_SIZE == 8)
    gl.static_assert(WIDTH % 2 == 0)
    PAIRS: gl.constexpr = WIDTH // 2
    # Rows of a sender's route mailbox: an owner's share.
    BOX_ROWS: gl.constexpr = (MAX_ROWS + WORLD_SIZE - 1) // WORLD_SIZE
    gl.static_assert(PAIRS == WORDS_PER_THREAD * WARP_SIZE * NUM_WARPS)
    layout: gl.constexpr = gl.BlockedLayout(
        [WORDS_PER_THREAD], [WARP_SIZE], [NUM_WARPS], [0]
    )
    row = gl.program_id(0)
    role = gl.program_id(1)
    epoch = epochs + row
    stage = (gl.load(epoch).to(gl.uint32) % 3).to(gl.int32)
    owner = row % WORLD_SIZE
    routes_words = routes.to(gl.pointer_type(gl.uint32), bitcast=True)
    half_stride = row_stride // 2
    route_words_box = route_box.to(gl.pointer_type(gl.uint32), bitcast=True)
    sum_words_box = sum_box.to(gl.pointer_type(gl.uint32), bitcast=True)
    output_words = output.to(gl.pointer_type(gl.uint32), bitcast=True)
    if role < SENDERS:
        if owner != RANK:
            for k in gl.static_range(TOPK // SENDERS):
                _route_scatter_send(
                    routes_words,
                    route_map,
                    route_words_box,
                    heaps,
                    half_stride,
                    row,
                    role * (TOPK // SENDERS) + k,
                    owner,
                    stage,
                    RANK,
                    WORLD_SIZE,
                    PAIRS,
                    TOPK,
                    BOX_ROWS,
                    HAS_MAP,
                    layout,
                    PEER_SIGNAL_STORE_CACHE,
                )
    elif owner == RANK:
        _route_scatter_own(
            routes_words,
            route_map,
            route_weights,
            norm_weight,
            output_words,
            route_words_box,
            sum_words_box,
            heaps,
            half_stride,
            row,
            stage,
            RANK,
            WORLD_SIZE,
            WIDTH,
            TOPK,
            MAX_ROWS,
            BOX_ROWS,
            EPS,
            WEIGHT_OFFSET,
            HAS_MAP,
            WORDS_PER_THREAD,
            NUM_WARPS,
            WARP_SIZE,
            layout,
            PEER_SIGNAL_STORE_CACHE,
        )
    else:
        _route_scatter_receive(
            output_words,
            sum_words_box,
            row,
            owner,
            stage,
            WORLD_SIZE,
            PAIRS,
            MAX_ROWS,
            WORDS_PER_THREAD,
            WARP_SIZE,
            layout,
        )
    if role == SENDERS:
        # Every wave has used its stage before the barrier.
        gl.barrier()
        gl.store(epoch, (stage + 1) % 3)


class MuseLamportRouteScatter:
    """Complete Muse's expert-TP routes and apply the routed RMSNorm sum in one
    launch, for up to ``max_rows`` rows.

    With MoE TP and EP1 each rank holds partial sums of every route. Rather
    than all-reducing all ``rows * 8`` routes, each rank pushes a row's routes
    only to the row's owner (rank ``row % world_size``), which completes,
    normalizes, weights and sums them and pushes the 8x narrower BF16 sum
    back. Every rank returns the same bits. Every rank makes the same calls in
    one stream order.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks here."""
        platform = current_platform()
        # The wave64 path compiles but gfx950 serves Muse through MuseIrisState.
        return platform.is_cdna5 and world_size in (4, 8)

    @staticmethod
    def _box_shapes(max_rows: int, world_size: int):
        """Owner route and sum mailboxes."""
        route = (MUSE_ROUTE_SCATTER_TOPK, MUSE_ROUTE_SCATTER_WIDTH)
        return (
            (3, world_size, triton.cdiv(max_rows, world_size), *route),
            (3, world_size, max_rows, MUSE_ROUTE_SCATTER_WIDTH),
        )

    @staticmethod
    def heap_bytes(max_rows: int, world_size: int) -> int:
        return sum(
            allocation_bytes(shape, torch.bfloat16)
            for shape in MuseLamportRouteScatter._box_shapes(max_rows, world_size)
        )

    def __init__(self, peers: IrisGroup, max_rows: int) -> None:
        if not self.supported(peers.world_size):
            raise ValueError(
                f"The Muse route scatter needs 4 or 8 CDNA4/CDNA5 ranks, got "
                f"{peers.world_size}"
            )
        if not 0 < max_rows <= MUSE_ROUTE_SCATTER_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in [1, {MUSE_ROUTE_SCATTER_MAX_ROWS}], got "
                f"{max_rows}"
            )
        self.peers = peers
        self.max_rows = max_rows
        self._arch = iris_arch_policy()
        self._warp_size = triton.runtime.driver.active.get_current_target().warp_size
        route_shape, sum_shape = self._box_shapes(max_rows, peers.world_size)
        # Three rotating slots; 0x8000 (negative zero) marks an empty element.
        self.route_box = peers.ctx.empty(route_shape, dtype=torch.bfloat16)
        self.sum_box = peers.ctx.empty(sum_shape, dtype=torch.bfloat16)
        for box in (self.route_box, self.sum_box):
            box.view(torch.int16).fill_(-32768)
        self._compute_units = torch.cuda.get_device_properties(
            peers.device
        ).multi_processor_count
        # One stage counter per row, advanced only by the kernel.
        self.epochs = torch.zeros((max_rows,), dtype=torch.int32, device=peers.device)

    def can_run(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        num_tokens: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> bool:
        """Check shapes, dtypes and the row limit for one call."""
        device = self.peers.device
        topk = MUSE_ROUTE_SCATTER_TOPK
        return (
            0 < num_tokens <= self.max_rows
            and routes.ndim == 2
            and routes.shape[1] >= MUSE_ROUTE_SCATTER_WIDTH
            and routes.dtype == torch.bfloat16
            and routes.device == device
            and routes.stride(1) == 1
            and routes.stride(0) % 2 == 0
            and (
                route_map is None
                and routes.shape[0] >= num_tokens * topk
                or route_map is not None
                and route_map.shape == (num_tokens * topk,)
                and route_map.dtype == torch.int32
                and route_map.device == device
                and route_map.is_contiguous()
            )
            and route_weights.shape == (num_tokens, topk)
            and route_weights.dtype == torch.float32
            and route_weights.device == device
            and route_weights.is_contiguous()
            and norm_weight.shape == (MUSE_ROUTE_SCATTER_WIDTH,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.device == device
            and norm_weight.is_contiguous()
        )

    def __call__(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        num_tokens: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> torch.Tensor:
        """Reduce, normalize and sum the routes of ``num_tokens`` rows.

        Args:
            routes: This rank's BF16 expert-TP partial routes ``[*, >= 4096]``
                with unit inner stride; the first 4096 columns are read.
            route_map: int32 ``[num_tokens * 8]``: the ``routes`` row of each
                token's top-k slot, -1 for none; None when ``routes`` is in
                token order.
            num_tokens: Rows of the batch.
            route_weights: FP32 ``[num_tokens, 8]`` top-k weights.
            norm_weight: The BF16 ``[4096]`` routed RMSNorm weight.
            eps, weight_offset: The norm's epsilon and the center added to its
                weight.

        Returns:
            BF16 ``[num_tokens, 4096]`` weighted sums of the normalized routes.
        """
        assert self.can_run(routes, route_map, num_tokens, route_weights, norm_weight)
        output = torch.empty(
            (num_tokens, MUSE_ROUTE_SCATTER_WIDTH),
            dtype=torch.bfloat16,
            device=self.peers.device,
        )
        self._launch(
            routes,
            route_map,
            route_weights,
            norm_weight,
            output,
            num_tokens,
            eps,
            weight_offset,
            senders=route_scatter_senders(num_tokens, self._compute_units),
            compile_only=False,
        )
        return output

    def warmup(
        self,
        routes: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> None:
        """Compile the mapped and token-order variants of every sender count
        a launch of up to ``max_rows`` rows takes, without running them, for
        ``routes`` of the serving storage kind, so a first decode batch does
        not compile one while peers wait."""
        device = self.peers.device
        topk = MUSE_ROUTE_SCATTER_TOPK
        maps = (None, torch.empty((topk,), dtype=torch.int32, device=device))
        sender_counts = {
            route_scatter_senders(rows, self._compute_units)
            for rows in range(1, self.max_rows + 1)
        }
        for route_map, senders in itertools.product(maps, sorted(sender_counts)):
            self._launch(
                routes,
                route_map,
                torch.empty((1, topk), dtype=torch.float32, device=device),
                norm_weight,
                torch.empty(
                    (1, MUSE_ROUTE_SCATTER_WIDTH), dtype=torch.bfloat16, device=device
                ),
                1,
                eps,
                weight_offset,
                senders=senders,
                compile_only=True,
            )

    def _launch(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        num_tokens: int,
        eps: float,
        weight_offset: float,
        *,
        senders: int,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_lamport_route_scatter_muse_moetail
        args = (
            routes,
            # Unread without a map; any int32 pointer keeps the signature.
            route_map if route_map is not None else self.epochs,
            route_weights,
            norm_weight,
            output,
            self.route_box,
            self.sum_box,
            self.epochs,
            self.peers.addresses[: self.peers.world_size],
            routes.stride(0),
        )
        options = dict(
            RANK=self.peers.rank,
            WORLD_SIZE=self.peers.world_size,
            WIDTH=MUSE_ROUTE_SCATTER_WIDTH,
            TOPK=MUSE_ROUTE_SCATTER_TOPK,
            MAX_ROWS=self.max_rows,
            EPS=eps,
            WEIGHT_OFFSET=weight_offset,
            HAS_MAP=route_map is not None,
            WORDS_PER_THREAD=MUSE_ROUTE_SCATTER_WIDTH // (2 * _WAVES * self._warp_size),
            NUM_WARPS=_WAVES,
            WARP_SIZE=self._warp_size,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=_WAVES,
            SENDERS=senders,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(num_tokens, senders + 1)](*args, **options)
