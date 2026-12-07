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
"""gfx1250 Iris all-reduce over the Lamport mailbox: ordinary BF16 payloads
up to its capacity, eager and under CUDA-graph replay."""

from __future__ import annotations

import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)
pytest.importorskip("tokenspeed_kernel.ops.communication._iris", exc_type=ImportError)

HIDDEN = 8192


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _payload(rows: int, call: int, rank: int, device) -> torch.Tensor:
    """Rank-and-call-specific BF16 rows, with negative zeros sprinkled in."""
    generator = torch.Generator(device=device).manual_seed(1000 * call + rank)
    values = torch.randn(rows, HIDDEN, device=device, generator=generator)
    values[:, ::97] = -0.0
    return values.to(torch.bfloat16)


def _expected(rows: int, call: int, world_size: int, device) -> torch.Tensor:
    """FP32 sum in rank order, rounded once: the bits every rank must get."""
    total = _payload(rows, call, 0, device).float()
    for rank in range(1, world_size):
        total += _payload(rows, call, rank, device).float()
    return total.to(torch.bfloat16)


def _worker(rank, world_size, port, errors):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=f"tcp://localhost:{port}", rank=rank, world_size=world_size
    )
    try:
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            StagedLamport,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            configure_iris,
            create_iris_state,
            iris_all_reduce,
            iris_all_reduce_out_of_place,
        )

        configure_iris(heap_size=None, allocator_type=None)
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=600 * HIDDEN,
            producer_direct_max_numel=0,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        assert state.staged_lamport is not None
        assert state.staged_lamport.max_numel == StagedLamport.MAX_NUMEL

        def check(tensor, rows, call):
            # Identical bits on every rank, equal to the rank-order sum.
            torch.testing.assert_close(
                tensor, _expected(rows, call, world_size, device), atol=0, rtol=0
            )

        # Eager: grids that grow and shrink between calls, a partial tile,
        # and enough calls per tile to wrap the stage rotation several times.
        call = 0
        for rows in (1, 8, 64, 3, 256, 1, 129, 8, 512, 8, 8, 2, 300, 1):
            local = _payload(rows, call, rank, device)
            check(iris_all_reduce(state, local, safe=True), rows, call)
            call += 1
        # Past the mailbox's capacity the staged pull serves the payload.
        local = _payload(600, call, rank, device)
        check(iris_all_reduce(state, local, safe=True), 600, call)
        call += 1

        # Out of place, through the Lamport mailbox and past it: the sum lands
        # in new storage and the input keeps its values.
        for rows in (1, 300, 600):
            local = _payload(rows, call, rank, device)
            before = local.clone()
            out = iris_all_reduce_out_of_place(state, local)
            assert out.data_ptr() != local.data_ptr()
            check(out, rows, call)
            torch.testing.assert_close(local, before, atol=0, rtol=0)
            call += 1

        # Graph replay with fresh data each time, two sizes interleaved.
        small = torch.empty(8, HIDDEN, dtype=torch.bfloat16, device=device)
        large = torch.empty(200, HIDDEN, dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            iris_all_reduce(state, small, safe=False)
            iris_all_reduce(state, large, safe=False)
            iris_all_reduce(state, small, safe=False)
        for replay in range(5):
            small.copy_(_payload(8, call, rank, device))
            large.copy_(_payload(200, call + 1, rank, device))
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            # The small rows were reduced twice: the second pass sums the
            # first's result across ranks.
            once = _expected(8, call, world_size, device).float()
            torch.testing.assert_close(
                small, (once * world_size).to(torch.bfloat16), atol=0, rtol=0
            )
            check(large, 200, call + 1)
            call += 2
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        errors[rank] = traceback.format_exc()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_lamport_all_reduce_matches_rank_order_sum(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(
        _worker, args=(world_size, _open_port(), errors), nprocs=world_size, join=True
    )
    if errors:
        raise RuntimeError("\n".join(f"rank {r}: {e}" for r, e in errors.items()))
