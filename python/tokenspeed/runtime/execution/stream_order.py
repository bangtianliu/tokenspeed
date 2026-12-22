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

"""Cross-stream ordering that skips the wait when it would order nothing."""

from __future__ import annotations

import torch


def wait_for_pending_work(consumer: torch.Stream, producer: torch.Stream) -> bool:
    """Order ``consumer``'s later work after the work queued so far on
    ``producer``, when any of it may still be running.

    A wait on a producer whose queued work has all completed orders nothing,
    yet the GPU still processes its barrier packet on the consumer. The
    producer's own completion state decides, not a record of who enqueued
    what, so no producer can be missed: ``query()`` reports True only once
    every operation queued on ``producer`` so far has completed, and their
    writes are then visible to whatever ``consumer`` runs next.

    Call it outside stream capture: a capture records the wait into the
    graph, where skipping it would drop the edge from the replay.

    Args:
        consumer: The stream whose later work must follow the producer's.
        producer: The stream whose queued work it must follow.

    Returns:
        Whether a wait was placed on ``consumer``.
    """
    if producer.query():
        return False
    consumer.wait_stream(producer)
    return True
