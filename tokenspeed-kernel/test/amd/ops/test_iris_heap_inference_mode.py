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
"""A heap first created inside inference mode still serves later
preparations, whose peer refresh updates the heap's peer bases in place."""

from __future__ import annotations

import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# The Iris heap ships only with AMD's communication stack.
pytest.importorskip("iris")

WORLD_SIZE = 2
NUMEL = 4096


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _worker(rank: int, port: int, errors) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
        device_id=device,
    )
    try:
        from tokenspeed_kernel.ops.communication.iris import create_iris_state

        capacities = dict(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=NUMEL,
            producer_direct_max_numel=NUMEL,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        with torch.inference_mode():
            first = create_iris_state(**capacities)
        # A second state on the same heap refreshes the peers' mappings.
        second = create_iris_state(**capacities)
        assert torch.equal(first.peers.bases, second.peers.bases)
        assert len(set(second.peers.bases.tolist())) == WORLD_SIZE
    except Exception:
        errors.put(traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


def test_heap_created_in_inference_mode_accepts_later_preparations() -> None:
    if torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip(f"needs {WORLD_SIZE} GPUs")
    context = mp.get_context("spawn")
    errors = context.SimpleQueue()
    mp.spawn(_worker, args=(_open_port(), errors), nprocs=WORLD_SIZE, join=True)
    assert errors.empty(), errors.get()
