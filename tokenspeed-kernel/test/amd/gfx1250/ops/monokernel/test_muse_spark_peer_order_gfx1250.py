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

"""Peer destination ordering invariants for gfx1250 Muse Spark monokernel puts."""

from __future__ import annotations

import pytest
from tokenspeed_kernel_amd.ops.gfx1250.monokernel.muse_spark import dims


@pytest.mark.parametrize("world", [4, 8])
def test_remote_first_peer_hits_every_peer_once_and_remote_first(world: int):
    for rank in range(world):
        order = [dims.remote_first_peer(i, rank, world) for i in range(world)]
        assert sorted(order) == list(range(world))
        if world == 8:
            remote = set(range(4, 8)) if rank < 4 else set(range(0, 4))
            assert set(order[:4]) == remote
        else:
            assert order == list(range(world))


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("fn", [dims.red_striped_peer, dims.rr_striped_peer])
def test_striped_peer_hits_every_peer_once_remote_first_and_distinct(world: int, fn):
    for rank in range(world):
        order = [fn(i, rank, world) for i in range(world)]
        assert sorted(order) == list(range(world))
        if world == 8:
            remote = set(range(4, 8)) if rank < 4 else set(range(0, 4))
            assert set(order[:4]) == remote
            if fn is dims.rr_striped_peer:
                assert order[-1] == rank
        else:
            assert order == list(range(world))
    if world == 8:
        for step in range(world):
            node0 = [fn(step, r, world) for r in range(4)]
            node1 = [fn(step, r, world) for r in range(4, 8)]
            assert len(set(node0)) == 4
            assert len(set(node1)) == 4
