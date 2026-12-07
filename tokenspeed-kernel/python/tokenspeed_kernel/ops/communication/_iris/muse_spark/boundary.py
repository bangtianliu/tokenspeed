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

"""The Lamport push boundary: Muse's per-layer all-reduce fused with its
gated residual update and the next RMSNorms."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
    iris_fused_lamport_allreduce_muse_attntail,
)
from tokenspeed_kernel.platform import current_platform

# Decode and verify rows, mixed rounds that add a prompt to 32 requests'
# verify rows, and prefill graphs of up to 512 tokens: RCCL served those
# (86 rows) at ~124 us per call inside Muse Spark's TP4 prefill graphs.
MUSE_BOUNDARY_MAX_ROWS = 512
# Muse's full Iris state (gfx950) hands larger batches to its owned-row and
# row-scatter paths.
MUSE_IRIS_STATE_BOUNDARY_MAX_ROWS = 26
# Rows that also apply a post-norm weight; one row fewer measured faster.
MUSE_WEIGHTED_BOUNDARY_MAX_ROWS = 25
MUSE_BOUNDARY_WIDTH = 8192
# Workgroups that push each row (one more waits and normalizes), most first;
# each divides a row's 4096 BF16 pairs.
_SENDER_CHOICES = (8, 4, 2)
# From this many rows, staggering each sender's peer order spreads link load.
MUSE_BOUNDARY_ROTATE_MIN_ROWS = 5
_WAVES = 16
# Dispatch waves a launch may span when no sender count fits one.
_MULTI_WAVE_LIMIT = 3


def boundary_senders(rows: int, compute_units: int) -> int:
    """Sender workgroups per row for a launch of ``rows`` rows.

    The most senders whose ``rows * (senders + 1)`` workgroups still fit one
    dispatch wave (one 16-wave workgroup per CU). Past it a launch costs about
    twice as much: MI455X TP4 (256 CUs), graph replay, 8 senders take 7.9 us at
    27 rows but 16.5 us at 32; 4 senders take 8.6-8.9 us at 32-48 rows and 2
    senders 10.0-10.2 us at 56-64, against 11.8-14.1 us for an RCCL all-reduce
    plus the separate boundary.

    When none fits one wave, the most within three waves, and two past them.
    A single sender per row pushes its whole row to every peer and is bound by
    that one workgroup's latency, so it loses at every size. Waves past the
    first only cost time: the waiting workgroup is the last role, so every
    sender dispatches before any of them spins. MI455X TP4, graph replay,
    1 / 2 / 4 senders: 96 rows 23.9 / 18.9 / 17.3 us, 128 rows 25.1 / 21.2 /
    15.5, 160 rows 29.3 / 21.1 / 22.3, 256 rows 33.1 / 19.9 / 27.3; 1 / 2
    senders: 320 rows 42.1 / 25.3, 384 rows 44.5 / 29.1, 512 rows 52.5 / 36.6.
    """
    for limit in (compute_units, _MULTI_WAVE_LIMIT * compute_units):
        for senders in _SENDER_CHOICES:
            if rows * (senders + 1) <= limit:
                return senders
    return 2


def _row_ranges_per_sender_count(
    max_rows: int, compute_units: int
) -> dict[int, tuple[int, int]]:
    """The fewest and most rows each sender count serves among launches of
    1..max_rows rows."""
    ranges: dict[int, tuple[int, int]] = {}
    for rows in range(1, max_rows + 1):
        senders = boundary_senders(rows, compute_units)
        ranges[senders] = (ranges.get(senders, (rows, rows))[0], rows)
    return ranges


def _compute_units(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class MuseLamportBoundary:
    """All-reduce up to ``max_rows`` 8192-wide BF16 rows and apply Muse's
    boundary in the same launch.

    Each rank pushes its rows into every peer's three-stage mailbox; the
    receiving workgroup sums the ranks in FP32 rank order, so every rank gets
    the same bits, then computes::

        residual = alpha * residual + beta * post_norm(bf16(sum))
        pre = pre_norm(residual)

    and stores ``residual`` (FP32), ``pre`` in FP32 and BF16. The branch rows
    are only read locally, so they need not live on the Iris heap. Every rank
    makes the same calls in one stream order.

    The sender count follows the row count (``boundary_senders``). Each count
    has its own mailbox and stage counters: a workgroup's counter picks the
    stage its peers' workgroups of the same index use, so launches of
    different widths must not share them.
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks here."""
        platform = current_platform()
        return (platform.is_cdna4 or platform.is_cdna5) and world_size in (4, 8)

    @staticmethod
    def heap_bytes(max_rows: int, world_size: int, device: torch.device) -> int:
        """Iris heap bytes of the mailboxes for ``max_rows`` rows on ``device``."""
        return sum(
            allocation_bytes((3, world_size, rows, MUSE_BOUNDARY_WIDTH), torch.bfloat16)
            for _, rows in _row_ranges_per_sender_count(
                max_rows, _compute_units(device)
            ).values()
        )

    def __init__(self, peers: IrisGroup, max_rows: int) -> None:
        if not self.supported(peers.world_size):
            raise ValueError(
                f"The Muse Lamport boundary needs 4 or 8 CDNA4/CDNA5 ranks, got "
                f"{peers.world_size}"
            )
        if not 0 < max_rows <= MUSE_BOUNDARY_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in [1, {MUSE_BOUNDARY_MAX_ROWS}], got {max_rows}"
            )
        self.peers = peers
        self.max_rows = max_rows
        self._arch = iris_arch_policy()
        self._warp_size = triton.runtime.driver.active.get_current_target().warp_size
        self._compute_units = _compute_units(peers.device)
        # Per sender count: three rotating slots per row, 0x8000 (negative
        # zero) marking empty, and one stage counter per workgroup, advanced
        # only by the kernel.
        self.mailboxes: dict[int, torch.Tensor] = {}
        self.epochs: dict[int, torch.Tensor] = {}
        self._row_ranges = _row_ranges_per_sender_count(max_rows, self._compute_units)
        for senders, (_, rows) in self._row_ranges.items():
            mailbox = peers.ctx.empty(
                (3, peers.world_size, rows, MUSE_BOUNDARY_WIDTH), dtype=torch.bfloat16
            )
            mailbox.view(torch.int16).fill_(-32768)
            self.mailboxes[senders] = mailbox
            self.epochs[senders] = torch.zeros(
                (rows, senders + 1), dtype=torch.int32, device=peers.device
            )

    def can_run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
    ) -> bool:
        """Check shapes, dtypes and the row limit for one call."""
        max_rows = (
            min(self.max_rows, MUSE_WEIGHTED_BOUNDARY_MAX_ROWS)
            if post_weight is not None
            else self.max_rows
        )
        device = self.peers.device
        if (
            branch.ndim != 2
            or not 0 < branch.shape[0] <= max_rows
            or branch.shape[1] != MUSE_BOUNDARY_WIDTH
            or branch.dtype != torch.bfloat16
            or branch.device != device
            or not branch.is_contiguous()
            or stream.shape != branch.shape
            or stream.dtype != torch.float32
            or stream.device != device
            or not stream.is_contiguous()
        ):
            return False
        vectors = [
            (pre_weight, torch.bfloat16),
            (alpha, torch.float32),
            (beta, torch.float32),
        ]
        if post_weight is not None:
            vectors.append((post_weight, torch.bfloat16))
        return all(
            value.shape == (MUSE_BOUNDARY_WIDTH,)
            and value.dtype == dtype
            and value.device == device
            and value.is_contiguous()
            for value, dtype in vectors
        )

    def __call__(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reduce ``branch`` across the group and apply the boundary.

        Args:
            branch: This rank's BF16 ``[rows, 8192]`` partial sum.
            stream: The FP32 residual rows, read before the update.
            post_weight: The BF16 post-norm weight, or None for an unweighted
                post-norm.
            alpha: FP32 per-column residual coefficient.
            beta: FP32 per-column branch coefficient.
            pre_weight: The BF16 weight of the norm applied to the result.
            post_eps, post_weight_offset, pre_eps, pre_weight_offset: The two
                norms' epsilons and the offsets added to their weights.

        Returns:
            The updated FP32 residual and the pre-normalized rows in FP32 and
            BF16.
        """
        assert self.can_run(branch, stream, post_weight, alpha, beta, pre_weight)
        out_stream = torch.empty_like(stream)
        pre_fp32 = torch.empty_like(stream)
        pre_bf16 = torch.empty_like(branch)
        self._launch(
            branch,
            stream,
            post_weight,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            post_eps,
            post_weight_offset,
            pre_eps,
            pre_weight_offset,
            senders=boundary_senders(branch.shape[0], self._compute_units),
            rotate_peers=branch.shape[0] >= MUSE_BOUNDARY_ROTATE_MIN_ROWS,
            compile_only=False,
        )
        return out_stream, pre_fp32, pre_bf16

    def warmup(
        self,
        branch: torch.Tensor,
        post_weight: torch.Tensor | None,
        pre_weight: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> None:
        """Compile the push for each sender count and peer order without
        running it.

        Rows pick both at launch, and startup's warmup and capture may reach
        only some of them, so the first batch on another would compile it
        while peers wait in the exchange. ``branch`` is a one-row view like
        the serving branches: its storage is part of the specialization.
        """
        device = self.peers.device
        stream = torch.empty(branch.shape, dtype=torch.float32, device=device)
        alpha = torch.empty((MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device)
        for senders, (first, last) in self._row_ranges.items():
            # Rows below MUSE_BOUNDARY_ROTATE_MIN_ROWS keep the plain peer order.
            peer_orders = [
                rotate_peers
                for rotate_peers, reached in (
                    (False, first < MUSE_BOUNDARY_ROTATE_MIN_ROWS),
                    (True, last >= MUSE_BOUNDARY_ROTATE_MIN_ROWS),
                )
                if reached
            ]
            for rotate_peers in peer_orders:
                self._launch(
                    branch,
                    stream,
                    post_weight,
                    alpha,
                    alpha,
                    pre_weight,
                    stream,
                    stream,
                    branch,
                    post_eps,
                    post_weight_offset,
                    pre_eps,
                    pre_weight_offset,
                    senders=senders,
                    rotate_peers=rotate_peers,
                    compile_only=True,
                )

    def _launch(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        out_stream: torch.Tensor,
        pre_fp32: torch.Tensor,
        pre_bf16: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
        *,
        senders: int,
        rotate_peers: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_lamport_allreduce_muse_attntail
        mailbox = self.mailboxes[senders]
        args = (
            branch,
            mailbox,
            stream,
            post_weight if post_weight is not None else branch,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            self.epochs[senders],
            self.peers.addresses[: self.peers.world_size],
        )
        options = dict(
            RANK=self.peers.rank,
            WORLD_SIZE=self.peers.world_size,
            WIDTH=MUSE_BOUNDARY_WIDTH,
            MAX_ROWS=mailbox.shape[2],
            POST_EPS=post_eps,
            POST_WEIGHT_OFFSET=post_weight_offset,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            POST_HAS_WEIGHT=post_weight is not None,
            SENDERS=senders,
            ROTATE_PEERS=rotate_peers,
            # The receiving workgroup holds one row: WIDTH over its threads.
            ELEMENTS_PER_THREAD=MUSE_BOUNDARY_WIDTH // (_WAVES * self._warp_size),
            NUM_WARPS=_WAVES,
            WARP_SIZE=self._warp_size,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=_WAVES,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(branch.shape[0], senders + 1)](*args, **options)
