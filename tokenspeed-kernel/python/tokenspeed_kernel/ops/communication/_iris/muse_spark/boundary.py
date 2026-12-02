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

MUSE_BOUNDARY_MAX_ROWS = 26
# Rows that also apply a post-norm weight; one row fewer measured faster.
MUSE_WEIGHTED_BOUNDARY_MAX_ROWS = 25
MUSE_BOUNDARY_WIDTH = 8192
# Workgroups that push each row; one more waits and normalizes.
MUSE_BOUNDARY_SENDERS = 8
# From this many rows, staggering each sender's peer order spreads link load.
MUSE_BOUNDARY_ROTATE_MIN_ROWS = 5
_WAVES = 16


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
    """

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks here."""
        platform = current_platform()
        return (platform.is_cdna4 or platform.is_cdna5) and world_size in (4, 8)

    @staticmethod
    def heap_bytes(max_rows: int, world_size: int) -> int:
        return allocation_bytes(
            (3, world_size, max_rows, MUSE_BOUNDARY_WIDTH), torch.bfloat16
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
        # Three rotating slots per row; 0x8000 (negative zero) marks empty.
        self.mailbox = peers.ctx.empty(
            (3, peers.world_size, max_rows, MUSE_BOUNDARY_WIDTH), dtype=torch.bfloat16
        )
        self.mailbox.view(torch.int16).fill_(-32768)
        # One stage counter per workgroup, advanced only by the kernel.
        self.epochs = torch.zeros(
            (max_rows, MUSE_BOUNDARY_SENDERS + 1),
            dtype=torch.int32,
            device=peers.device,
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
        """Compile the push for each peer order without running it.

        Rows pick the peer order at launch, and startup's warmup and capture
        may reach only one side, so the first batch on the other side would
        compile it while peers wait in the exchange. ``branch`` is a one-row
        view like the serving branches: its storage is part of the
        specialization.
        """
        device = self.peers.device
        stream = torch.empty(branch.shape, dtype=torch.float32, device=device)
        alpha = torch.empty((MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device)
        for rotate_peers in (
            (False, True)
            if self.max_rows >= MUSE_BOUNDARY_ROTATE_MIN_ROWS
            else (False,)
        ):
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
        rotate_peers: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_lamport_allreduce_muse_attntail
        args = (
            branch,
            self.mailbox,
            stream,
            post_weight if post_weight is not None else branch,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            self.epochs,
            self.peers.addresses[: self.peers.world_size],
        )
        options = dict(
            RANK=self.peers.rank,
            WORLD_SIZE=self.peers.world_size,
            WIDTH=MUSE_BOUNDARY_WIDTH,
            MAX_ROWS=self.max_rows,
            POST_EPS=post_eps,
            POST_WEIGHT_OFFSET=post_weight_offset,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            POST_HAS_WEIGHT=post_weight is not None,
            SENDERS=MUSE_BOUNDARY_SENDERS,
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
            kernel[(branch.shape[0], MUSE_BOUNDARY_SENDERS + 1)](*args, **options)
