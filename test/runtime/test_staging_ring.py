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

"""The forward staging ring: blocks are reused only after their forward
commits, so a copy that may still be pending always reads its own forward's
staged values. CPU-only (``pin_memory=False``)."""

from __future__ import annotations

import os
import sys
from collections import deque

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# CPU-only; scheduled with the runtime unit tests.
register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.staging_ring import (  # noqa: E402
    StagingLease,
    StagingRing,
    StepStaging,
    StepStagingLayout,
)

_LAYOUT = StepStagingLayout(max_bs=4, tape_regs=32, output_pack_numel=20)


def _ring(depth: int) -> StagingRing:
    return StagingRing(layout=_LAYOUT, depth=depth, pin_memory=False)


def _storages(staging: StepStaging) -> tuple[int, ...]:
    return (
        staging.row_slots.data_ptr(),
        staging.tape_regs.data_ptr(),
        staging.input_lengths.data_ptr(),
        staging.output_pack.data_ptr(),
        staging.request_ends.data_ptr(),
    )


def test_a_released_block_serves_a_later_forward_in_place():
    ring = _ring(2)
    first = ring.acquire()
    addresses = _storages(first.staging)
    second = ring.acquire()
    ring.release(first)
    third = ring.acquire()
    assert third.staging is first.staging
    assert _storages(third.staging) == addresses
    ring.release(second)
    ring.release(third)
    # Across many single-forward steps the same two blocks alternate; no
    # step allocates.
    seen = set()
    for _ in range(10):
        lease = ring.acquire()
        seen.add(_storages(lease.staging))
        ring.release(lease)
    assert seen <= {_storages(first.staging), _storages(second.staging)}


def test_a_held_block_is_never_handed_out_again():
    ring = _ring(3)
    held = [ring.acquire() for _ in range(3)]
    regions = [address for lease in held for address in _storages(lease.staging)]
    assert len(set(regions)) == len(regions)
    assert ring.num_held() == 3
    with pytest.raises(RuntimeError, match="held by uncommitted forwards"):
        ring.acquire()
    ring.release(held[1])
    again = ring.acquire()
    assert again.staging is held[1].staging
    with pytest.raises(RuntimeError):
        ring.acquire()


def test_a_block_is_released_once_and_only_by_its_ring():
    ring = _ring(2)
    lease = ring.acquire()
    ring.release(lease)
    with pytest.raises(ValueError, match="not held"):
        ring.release(lease)
    other = _ring(2).acquire()
    with pytest.raises(ValueError, match="does not belong"):
        ring.release(other)


def _stage(staging: StepStaging, step: int, rows: int) -> dict[str, torch.Tensor]:
    """Write step-specific values into every region, as a forward does,
    and return what each pending copy must read."""
    staging.row_slots.copy_(torch.arange(3 * _LAYOUT.max_bs) + 1000 * step)
    staging.tape_regs.copy_(torch.full((_LAYOUT.tape_regs,), step))
    staging.input_lengths[:rows] = torch.arange(rows, dtype=torch.int32) + step
    # Uploads vary in size step to step, as the block tables do.
    upload = staging.block_table_upload(7 + 5 * (step % 4))
    upload.copy_(torch.arange(upload.numel(), dtype=torch.int32) - step)
    staging.output_pack.fill_(-step)
    staging.request_ends[:rows] = step % 3
    return {
        "row_slots": staging.row_slots.clone(),
        "tape_regs": staging.tape_regs.clone(),
        "input_lengths": staging.input_lengths[:rows].clone(),
        "block_tables": upload.clone(),
        "output_pack": staging.output_pack.clone(),
        "request_ends": staging.request_ends[:rows].clone(),
        "upload": upload,
    }


def _land(staging: StepStaging, rows: int, staged: dict) -> dict[str, torch.Tensor]:
    """The copies of a forward, run as late as they may: right before the
    copy event its commit waits on. Each reads the block into the consumer's
    own tensor (the device inputs, or the outputs the commit reads)."""
    consumer = {
        "row_slots": torch.empty(3 * _LAYOUT.max_bs, dtype=torch.int64),
        "tape_regs": torch.empty(_LAYOUT.tape_regs, dtype=torch.int64),
        "input_lengths": torch.empty(rows, dtype=torch.int32),
        "block_tables": torch.empty(staged["upload"].numel(), dtype=torch.int32),
        "output_pack": torch.empty(_LAYOUT.output_pack_numel, dtype=torch.int32),
        "request_ends": torch.empty(rows, dtype=torch.int32),
    }
    consumer["row_slots"].copy_(staging.row_slots, non_blocking=True)
    consumer["tape_regs"].copy_(staging.tape_regs, non_blocking=True)
    consumer["input_lengths"].copy_(staging.input_lengths[:rows], non_blocking=True)
    consumer["block_tables"].copy_(staged["upload"], non_blocking=True)
    consumer["output_pack"].copy_(staging.output_pack, non_blocking=True)
    consumer["request_ends"].copy_(staging.request_ends[:rows], non_blocking=True)
    return consumer


@pytest.mark.parametrize("in_flight_depth", [0, 1, 2])
def test_overlapped_forwards_read_their_own_staging_until_commit(in_flight_depth):
    """The event loop's order: dispatch a forward, then commit from the queue
    head while more than ``in_flight_depth`` await commit; the commit's
    release runs before the next dispatch. Every forward's late copies see
    exactly what it staged, though later forwards staged meanwhile."""
    ring = _ring(in_flight_depth + 1)
    in_flight: deque[tuple[int, StagingLease, dict]] = deque()
    for step in range(12):
        rows = 1 + step % _LAYOUT.max_bs
        lease = ring.acquire()
        in_flight.append((rows, lease, _stage(lease.staging, step, rows)))
        while len(in_flight) > in_flight_depth:
            rows, lease, staged = in_flight.popleft()
            landed = _land(lease.staging, rows, staged)
            for name, values in landed.items():
                assert torch.equal(values, staged[name]), name
            ring.release(lease)
    assert ring.num_held() == in_flight_depth


def test_more_forwards_than_blocks_cycle_through_the_ring():
    """Overlap (one forward ahead, two blocks) over 16 forwards: each commit
    returns its block before the next dispatch, so the ring never runs dry
    and every committed forward reads its own staging."""
    in_flight_depth = 1
    ring = _ring(in_flight_depth + 1)
    in_flight: deque[tuple[StagingLease, dict]] = deque()
    committed = 0
    for step in range(16):
        lease = ring.acquire()
        in_flight.append((lease, _stage(lease.staging, step, rows=2)))
        while len(in_flight) > in_flight_depth:
            lease, staged = in_flight.popleft()
            landed = _land(lease.staging, 2, staged)
            for name, values in landed.items():
                assert torch.equal(values, staged[name]), name
            ring.release(lease)
            committed += 1
    assert committed == 16 - in_flight_depth
    assert ring.num_held() == in_flight_depth


def test_a_ring_smaller_than_the_depth_fails_instead_of_overwriting():
    ring = _ring(1)
    held = ring.acquire()
    # A second forward launched before the first commits.
    with pytest.raises(RuntimeError, match="in-flight depth"):
        ring.acquire()
    ring.release(held)


def test_the_block_table_region_is_taken_once_per_forward_and_kept_when_it_fits():
    ring = _ring(1)
    lease = ring.acquire()
    upload = lease.staging.block_table_upload(100)
    assert upload.numel() == 100 and upload.dtype == torch.int32
    address = upload.data_ptr()
    # A second upload in one forward would overwrite the first one's source.
    with pytest.raises(RuntimeError, match="once"):
        lease.staging.block_table_upload(10)
    ring.release(lease)
    again = ring.acquire()
    smaller = again.staging.block_table_upload(60)
    assert smaller.data_ptr() == address
    ring.release(again)
    grown = ring.acquire().staging.block_table_upload(1000)
    assert grown.numel() == 1000


@pytest.mark.parametrize(
    "fields",
    [
        dict(max_bs=0, tape_regs=32, output_pack_numel=8),
        dict(max_bs=4, tape_regs=-1, output_pack_numel=8),
        dict(max_bs=4, tape_regs=32, output_pack_numel=2.0),
    ],
)
def test_the_layout_rejects_non_positive_sizes(fields):
    with pytest.raises(ValueError, match="positive int"):
        StepStagingLayout(**fields)


def test_the_ring_rejects_a_non_positive_depth():
    with pytest.raises(ValueError, match="depth"):
        _ring(0)
