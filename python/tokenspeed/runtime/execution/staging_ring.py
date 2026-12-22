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

"""Persistent host staging for a forward's non-blocking copies.

Every forward stages its per-step host metadata (row slots, input lengths,
prep-tape registers, the packed block tables) for non-blocking H2D copies
(the first three in one copy, laid out by ``StepInputsLayout``),
and lands its outputs (the sampler's packed tokens and lengths, the
request-end verdicts) through non-blocking D2H copies. Fresh pinned tensors
per step would be fenced by torch's caching host allocator, which records an
event on the copy's stream when the tensor is freed: one event record on the
execution stream per freed block per step. These are host buffers, not GPU
memory, so the memory saver's release/resume rule does not apply to them.

A :class:`StagingRing` instead keeps one persistent block per forward that
may be in flight. ``ModelExecutor.execute_forward_op`` acquires a
:class:`StagingLease` on a :class:`StepStaging`, carries the lease on the
forward's ``ModelExecutionResult``, and the forward thread releases it when
the control plane has committed the forward
(``HostDataPlane.note_committed``). Why that release point is a
complete fence for every copy that reads or writes the block:

* All of a forward's H2D copies from the block and D2H copies into it are
  enqueued on the execution stream before that forward's ``copy_event``,
  except the block-table upload, which runs on the executor's upload stream
  (``BlockTableUploadStage``); the execution stream waits for that copy's
  event before the expansion reads it, so ``copy_event`` still follows it.
* The control thread's ``complete`` waits on ``copy_event``
  (``ModelExecutionResult.sync``) and copies the outputs out of the block
  before it queues the forward's ``Committed`` note.
* The forward thread runs its queue in order, so the release runs after that
  wait, and a later ``acquire`` that hands the block out again runs after the
  release. The host therefore never rewrites a block a pending copy may still
  read, nor one whose outputs the commit has not yet read.

Ring depth: the control plane keeps at most ``in_flight_depth`` forwards
uncommitted when it dispatches the next one (``docs/design/event-loop.md``,
Principle 4: it commits from the queue head once the queue exceeds the depth,
after each dispatch), and every earlier commit's note is queued ahead of the
next forward on the forward thread. A forward therefore runs with at most
``in_flight_depth`` older blocks held, and the ring needs
``in_flight_depth + 1`` blocks. Running out is a broken invariant and raises.

A failed forward is terminal; the ring is not reused after it. Ordinary
serving, retraction and abort always commit every dispatched forward: the
control plane pops its in-flight queue only in ``commit_down_to``
(tokenspeed-engine ``ts-control/src/event_loop.rs``). A forward misses its
commit only when the data plane failed or shuts down
(``ts-host/src/data_plane.rs``): a failure, recorded once in
``Shared::fail`` and by ``complete``, is never cleared, and ``forward_loop``
skips every later ``Execute`` and ``Committed`` op, so no later ``acquire``
runs; ``PythonDataPlane::drop`` discards the forwards launched but never
committed at shutdown. Such a forward's block stays held.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

# Alignment of each region inside a step's block, in bytes.
_REGION_ALIGN = 64


def _aligned(nbytes: int) -> int:
    return (nbytes + _REGION_ALIGN - 1) // _REGION_ALIGN * _REGION_ALIGN


@dataclass(frozen=True)
class StepInputsLayout:
    """Byte layout of the per-step inputs a forward uploads in one H2D copy.

    The host staging (``StepStaging.step_inputs``) and the device block
    (``InputBuffers``) both lay their regions out by this, so one copy of
    ``nbytes`` bytes lands every region in its device buffer. Regions, in
    order:

    * ``row_slots``: int64 ``[3 * max_bs]``: fresh execution slots,
      execution slots and request rows (``InputBuffers._stage_row_slots``).
    * ``state_write_rows``: int64 ``[max_bs]``: the request rows state
      writes go to, padded with the state-write padding row.
    * ``tape_regs``: int64 ``[tape_regs]``: the pad tape's registers.
    * ``input_lengths``: int32 ``[max_bs]``: each row's input length, 0 past
      the batch. It is last so the device buffer may extend past ``max_bs``
      (``InputBuffers.input_lengths_buf`` holds ``max_num_tokens``).

    Attributes:
        max_bs: Rows of a forward (``InputBuffers.max_bs``).
        tape_regs: Registers of the input buffers' prep tape.
    """

    max_bs: int
    tape_regs: int

    def __post_init__(self) -> None:
        for name, value in (("max_bs", self.max_bs), ("tape_regs", self.tape_regs)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")

    def regions(self) -> tuple[tuple[str, int, int, torch.dtype], ...]:
        """``(name, byte offset, numel, dtype)`` of each region, in order."""
        specs = (
            ("row_slots", 3 * self.max_bs, torch.int64),
            ("state_write_rows", self.max_bs, torch.int64),
            ("tape_regs", self.tape_regs, torch.int64),
            ("input_lengths", self.max_bs, torch.int32),
        )
        out = []
        offset = 0
        for name, numel, dtype in specs:
            out.append((name, offset, numel, dtype))
            # Every region starts 8-byte aligned, so int64 views stay legal.
            offset += (numel * dtype.itemsize + 7) // 8 * 8
        return tuple(out)

    @property
    def nbytes(self) -> int:
        """Bytes of the one upload: through the last region's end."""
        _, offset, numel, dtype = self.regions()[-1]
        return offset + numel * dtype.itemsize

    def views(
        self, block: torch.Tensor, *, input_lengths_numel: int
    ) -> dict[str, torch.Tensor]:
        """Typed views of ``block`` (uint8) for each region.

        Args:
            block: Contiguous uint8 tensor of at least ``nbytes`` bytes plus
                room for ``input_lengths_numel`` int32 input lengths.
            input_lengths_numel: Elements of the ``input_lengths`` view, at
                least ``max_bs``; the extra elements are outside the upload.

        Returns:
            Region name to its view.
        """
        if input_lengths_numel < self.max_bs:
            raise ValueError(
                f"input_lengths_numel {input_lengths_numel} < max_bs {self.max_bs}"
            )
        views = {}
        for name, offset, numel, dtype in self.regions():
            if name == "input_lengths":
                numel = input_lengths_numel
            end = offset + numel * dtype.itemsize
            if end > block.numel():
                raise ValueError(f"block of {block.numel()} bytes ends before {name}")
            views[name] = block[offset:end].view(dtype)
        return views


@dataclass(frozen=True)
class StepStagingLayout:
    """The fixed regions of one forward's host staging block.

    Attributes:
        max_bs: Rows of a forward (``InputBuffers.max_bs``): sizes the row
            slots (``3 * max_bs`` int64), the input lengths and the request
            ends (``max_bs`` int32 each).
        tape_regs: Registers of the input buffers' prep tape (int64).
        output_pack_numel: The sampler's packed D2H destination
            (``SamplingBackend.packed_output_host_numel``), int32.
    """

    max_bs: int
    tape_regs: int
    output_pack_numel: int

    @property
    def step_inputs(self) -> StepInputsLayout:
        """The layout of the per-step inputs' one upload."""
        return StepInputsLayout(max_bs=self.max_bs, tape_regs=self.tape_regs)

    def __post_init__(self) -> None:
        for name, value in (
            ("max_bs", self.max_bs),
            ("tape_regs", self.tape_regs),
            ("output_pack_numel", self.output_pack_numel),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")


class StepStaging:
    """One forward's host staging: views into one persistent block.

    Each region serves one copy per forward; a region written twice within a
    forward would overwrite data a copy enqueued earlier in the same forward
    may still read. The packed block tables, whose size has no configured
    bound at hand, live in a separate grow-only block (``block_table_upload``).

    Attributes:
        slot: This block's index in its ring.
        step_inputs: uint8 ``[layout.step_inputs.nbytes]``: the per-step
            inputs uploaded in one H2D copy (``StepInputsLayout``); the next
            four attributes are views of it.
        row_slots: int64 ``[3 * max_bs]``: fresh execution slots, execution
            slots and request rows (``InputBuffers._stage_row_slots``).
        state_write_rows: int64 ``[max_bs]``: the state-write request rows.
        tape_regs: int64 ``[tape_regs]``: the prep tape's registers.
        input_lengths: int32 ``[max_bs]``: each row's input length.
        output_pack: int32 ``[output_pack_numel]``: the sampler's packed
            predict and accept-length D2H destination.
        request_ends: int32 ``[max_bs]``: the request-end verdicts' D2H
            destination.
    """

    def __init__(self, *, slot: int, layout: StepStagingLayout, pin_memory: bool):
        self.slot = slot
        self._pin_memory = pin_memory
        step_inputs = layout.step_inputs
        regions = (
            ("step_inputs", step_inputs.nbytes, torch.uint8),
            ("output_pack", layout.output_pack_numel, torch.int32),
            ("request_ends", layout.max_bs, torch.int32),
        )
        offsets = []
        nbytes = 0
        for _, numel, dtype in regions:
            offsets.append(nbytes)
            nbytes += _aligned(numel * dtype.itemsize)
        # One allocation for every fixed region; never freed while the ring
        # lives, so the host allocator records no event for it.
        self._block = torch.zeros(nbytes, dtype=torch.uint8, pin_memory=pin_memory)
        views = {
            name: self._block[offset : offset + numel * dtype.itemsize].view(dtype)
            for (name, numel, dtype), offset in zip(regions, offsets, strict=True)
        }
        self.step_inputs: torch.Tensor = views["step_inputs"]
        inputs = step_inputs.views(
            self.step_inputs, input_lengths_numel=layout.max_bs
        )
        self.row_slots: torch.Tensor = inputs["row_slots"]
        self.state_write_rows: torch.Tensor = inputs["state_write_rows"]
        self.tape_regs: torch.Tensor = inputs["tape_regs"]
        self.input_lengths: torch.Tensor = inputs["input_lengths"]
        self.output_pack: torch.Tensor = views["output_pack"]
        self.request_ends: torch.Tensor = views["request_ends"]
        self._block_tables = torch.empty(0, dtype=torch.int32, pin_memory=pin_memory)
        # Whether this acquisition already handed out the block-table region.
        self._block_tables_taken = False

    def block_table_upload(self, numel: int) -> torch.Tensor:
        """The int32 host region for this forward's packed block-table upload.

        The scheduler's table windows have no fixed bound here, so the region
        grows (to the next power of two) when a forward needs more. Growing is
        safe: the block is held, so its previous forward committed and no copy
        reads the old storage. Freeing the old storage costs one allocator
        event, once per growth; steady decode does not grow.

        Args:
            numel: int32 elements the upload needs.

        Returns:
            A contiguous int32 view of ``numel`` elements.

        Raises:
            RuntimeError: If this forward already took the region.
        """
        if self._block_tables_taken:
            raise RuntimeError(
                "a forward stages its block tables once; a second upload would "
                "overwrite the first while its copy may be pending"
            )
        self._block_tables_taken = True
        if numel > self._block_tables.numel():
            capacity = 1 << max(numel - 1, 0).bit_length()
            self._block_tables = torch.empty(
                capacity, dtype=torch.int32, pin_memory=self._pin_memory
            )
        return self._block_tables[:numel]

    def begin_forward(self) -> None:
        """Start a new holder's forward: its block-table upload may take the
        region again (``block_table_upload``)."""
        self._block_tables_taken = False


class StagingLease:
    """A forward's hold on one :class:`StagingRing` block, from ``acquire``
    to the ring's ``release`` at the forward's commit.

    The forward's ``ModelExecutionResult`` carries the lease, so the block's
    owner is explicit and travels with the forward to its commit. A forward
    that never commits leaves its block held: a failed forward is terminal
    and the ring is not reused after it (see the module docstring).

    Attributes:
        staging: The block the forward stages through.
    """

    def __init__(self, *, staging: StepStaging):
        self.staging = staging
        self._held = True

    def end(self) -> bool:
        """End the hold for the ring's ``release``; False if it already
        ended."""
        held = self._held
        self._held = False
        return held


class StagingRing:
    """``depth`` persistent :class:`StepStaging` blocks, handed out one per
    forward and taken back when the forward commits (see the module
    docstring for why that release fences every copy)."""

    def __init__(self, *, layout: StepStagingLayout, depth: int, pin_memory: bool):
        """Allocate the blocks.

        Args:
            layout: The fixed regions of each block.
            depth: Blocks in the ring: the in-flight depth plus one.
            pin_memory: Page-lock the blocks; a non-blocking copy from or into
                pageable memory waits for the stream.
        """
        if type(depth) is not int or depth <= 0:
            raise ValueError(
                f"staging ring depth must be a positive int, got {depth!r}"
            )
        self.layout = layout
        self.depth = depth
        self._slots: tuple[StepStaging, ...] = tuple(
            StepStaging(slot=slot, layout=layout, pin_memory=pin_memory)
            for slot in range(depth)
        )
        self._free: deque[int] = deque(range(depth))
        self._held: set[int] = set()

    def acquire(self) -> StagingLease:
        """Hand out a block no uncommitted forward holds.

        Raises:
            RuntimeError: If every block is held: more forwards are in flight
                than the ring was sized for.
        """
        if not self._free:
            raise RuntimeError(
                f"all {self.depth} staging blocks are held by uncommitted "
                "forwards; the ring is smaller than the in-flight depth + 1"
            )
        slot = self._free.popleft()
        self._held.add(slot)
        staging = self._slots[slot]
        staging.begin_forward()
        return StagingLease(staging=staging)

    def release(self, lease: StagingLease) -> None:
        """Take back a committed forward's block.

        Call only once the host waited on the forward's copy event and read
        its outputs; the block's next holder rewrites it.

        Raises:
            ValueError: If the lease is not for this ring's block or was
                already released.
        """
        slot = lease.staging.slot
        if not 0 <= slot < self.depth or self._slots[slot] is not lease.staging:
            raise ValueError("staging block does not belong to this ring")
        if not lease.end():
            raise ValueError(f"staging block {slot} is not held")
        self._held.remove(slot)
        self._free.append(slot)

    def num_held(self) -> int:
        """Blocks held by forwards not yet committed."""
        return len(self._held)
