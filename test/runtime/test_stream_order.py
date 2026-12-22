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

"""A forward's prologue waits on the default stream only while its queued
work may still run, and the consumer always sees that work's writes."""

from __future__ import annotations

import os
import sys

import pytest
import torch

from tokenspeed.runtime.execution.stream_order import wait_for_pending_work

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

# Long enough that the producer is still running when the host asks.
_SLEEP_CYCLES = 200_000_000


def test_a_consumer_follows_producer_work_still_running():
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    source = torch.zeros(1 << 16, device="cuda")
    seen = torch.full_like(source, -1.0)
    torch.cuda.synchronize()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(_SLEEP_CYCLES)
        source.fill_(7.0)
    assert wait_for_pending_work(consumer, producer) is True
    with torch.cuda.stream(consumer):
        seen.copy_(source)
    torch.cuda.synchronize()
    assert seen.eq(7.0).all()


def test_a_finished_producer_places_no_wait_and_its_writes_are_seen():
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    source = torch.zeros(1 << 16, device="cuda")
    seen = torch.full_like(source, -1.0)
    with torch.cuda.stream(producer):
        source.fill_(3.0)
    producer.synchronize()
    assert wait_for_pending_work(consumer, producer) is False
    with torch.cuda.stream(consumer):
        seen.copy_(source)
    torch.cuda.synchronize()
    assert seen.eq(3.0).all()


def test_the_default_stream_is_ordered_like_any_producer():
    """The prologue's producer is the device's default stream."""
    producer = torch.cuda.default_stream()
    consumer = torch.cuda.Stream()
    source = torch.zeros(1 << 16, device="cuda")
    seen = torch.full_like(source, -1.0)
    torch.cuda.synchronize()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(_SLEEP_CYCLES)
        source.fill_(5.0)
    assert wait_for_pending_work(consumer, producer) is True
    with torch.cuda.stream(consumer):
        seen.copy_(source)
    torch.cuda.synchronize()
    assert seen.eq(5.0).all()
    assert wait_for_pending_work(consumer, producer) is False
