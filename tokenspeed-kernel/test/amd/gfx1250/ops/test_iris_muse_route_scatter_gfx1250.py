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
"""gfx1250 Muse MoE route scatter: the expert-TP route reduction fused with the
routed RMSNorm and top-k sum, eager and under CUDA-graph replay."""

from __future__ import annotations

import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("gfx1250 is required", allow_module_level=True)
pytest.importorskip("tokenspeed_kernel.ops.communication._iris", exc_type=ImportError)

WIDTH = 4096
TOPK = 8
EPS = 1e-6
WEIGHT_OFFSET = 1.0


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _problem(rows: int, call: int, rank: int, device, padded_width: int):
    """Rank-specific partial expert rows (negative zeros sprinkled in: the
    mailboxes mark empty slots with them) and a shared route map that leaves
    some expert rows unused and one route of every third token absent."""
    generator = torch.Generator(device=device).manual_seed(1000 * call + rank)
    expert_rows = rows * TOPK + 5
    routes = torch.randn(expert_rows, padded_width, device=device, generator=generator)
    routes[:, ::97] = -0.0
    shared = torch.Generator(device=device).manual_seed(call)
    route_map = torch.randperm(expert_rows, device=device, generator=shared)
    route_map = route_map[: rows * TOPK].int()
    route_map[:: 3 * TOPK] = -1
    weights = torch.rand(rows, TOPK, device=device, generator=shared)
    return routes.to(torch.bfloat16), route_map.contiguous(), weights


def _reference(rows, call, world_size, norm, device, padded_width):
    """The unfused path: gather each rank's routes, sum them in FP32 rank
    order rounded to BF16, then the routed RMSNorm sum."""
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum

    full = None
    for rank in range(world_size):
        routes, route_map, weights = _problem(rows, call, rank, device, padded_width)
        rank_routes = routes[route_map.clamp(min=0).long(), :WIDTH].float()
        rank_routes[route_map < 0] = 0.0
        full = rank_routes if full is None else full + rank_routes
    return routed_input_scale_rmsnorm_sum(
        full.to(torch.bfloat16).view(rows, TOPK, WIDTH),
        weights,
        norm,
        EPS,
        WEIGHT_OFFSET,
        False,
        None,
    )


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.008)


def _worker(rank, world_size, port, errors):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=f"tcp://localhost:{port}", rank=rank, world_size=world_size
    )
    try:
        from tokenspeed_kernel.ops.communication._iris.muse_spark import (
            prepare_muse_lamport_route_scatter,
        )
        from tokenspeed_kernel.ops.communication._iris.muse_spark.route_scatter import (
            MUSE_ROUTE_SCATTER_MAX_ROWS,
            MuseLamportRouteScatter,
            iris_fused_lamport_route_scatter_muse_moetail,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            configure_iris,
            create_iris_state,
            reserve_iris_heap,
        )

        configure_iris(heap_size=None, allocator_type=None)
        reserve_iris_heap(
            "test_muse_route_scatter",
            MuseLamportRouteScatter.heap_bytes(MUSE_ROUTE_SCATTER_MAX_ROWS, world_size),
        )
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=64 * WIDTH,
            producer_direct_max_numel=0,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        scatter = prepare_muse_lamport_route_scatter(state, MUSE_ROUTE_SCATTER_MAX_ROWS)
        torch.manual_seed(7)
        norm = (torch.randn(WIDTH, device=device) * 0.1).bfloat16()

        def run(rows, call, padded_width, mapped):
            routes, route_map, weights = _problem(
                rows, call, rank, device, padded_width
            )
            if not mapped:
                # Token order, as the deferred-finalize experts hand it over.
                canonical = routes[route_map.clamp(min=0).long()]
                canonical[route_map < 0] = 0
                routes, route_map = canonical, None
            return scatter(routes, route_map, rows, weights, norm, EPS, WEIGHT_OFFSET)

        # The row limit.
        probe = torch.empty(1, WIDTH, dtype=torch.bfloat16, device=device)
        for rows, accepted in (
            (MUSE_ROUTE_SCATTER_MAX_ROWS, True),
            (MUSE_ROUTE_SCATTER_MAX_ROWS + 1, False),
        ):
            assert (
                scatter.can_run(
                    probe.expand(rows * TOPK, WIDTH),
                    None,
                    rows,
                    torch.empty(rows, TOPK, device=device),
                    norm,
                )
                == accepted
            )

        # Eager: fewer rows than ranks, uneven owners, the row limit, padded
        # expert rows, map-less routes, enough calls per row to wrap the
        # three-stage rotation, and every sender count (on 256 CUs: 8 to 56
        # rows, 4 to 102, 2 to 170, 1 to 256) with its first and last row
        # counts, interleaved, so rows' stages advance under several counts.
        call = 0
        for rows in (
            *(1, 2, 5, 8, 1, 64, 3, 1, 16, 16, 33),
            *(56, 57, 102, 103, 170, 171, 256, 1, 64, 128, 256, 57, 171, 3),
        ):
            padded = WIDTH + 128 if call % 3 == 1 else WIDTH
            actual = run(rows, call, padded, mapped=call % 2 == 0)
            _check(actual, _reference(rows, call, world_size, norm, device, padded))
            # Every rank returns the same bits.
            local = actual.cpu()
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local)
            assert all(torch.equal(gathered[0], other) for other in gathered)
            call += 1

        # Graph replay with fresh data each time; one rank lags so peers
        # wait in the mailboxes.
        rows_sequence = (8, 1, 16, 128, 256, 40)
        inputs = []
        for index, rows in enumerate(rows_sequence):
            routes, route_map, weights = _problem(rows, index, rank, device, WIDTH)
            inputs.append((routes, route_map, weights, rows))
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [
                scatter(routes, route_map, rows, weights, norm, EPS, WEIGHT_OFFSET)
                for routes, route_map, weights, rows in inputs
            ]
        for replay in range(4):
            calls = [call + index for index in range(len(rows_sequence))]
            for (routes, route_map, weights, rows), index in zip(inputs, calls):
                fresh = _problem(rows, index, rank, device, WIDTH)
                routes.copy_(fresh[0])
                route_map.copy_(fresh[1])
                weights.copy_(fresh[2])
            torch.cuda.synchronize()
            dist.barrier()
            if rank == replay % world_size:
                torch.cuda._sleep(10000)
            graph.replay()
            torch.cuda.synchronize()
            for actual, rows, index in zip(outputs, rows_sequence, calls):
                _check(actual, _reference(rows, index, world_size, norm, device, WIDTH))
            call += len(rows_sequence)

        # Rows reach the kernel only through the grid.
        with assert_no_triton_compile(iris_fused_lamport_route_scatter_muse_moetail):
            for rows in (3, 7, 40, 60, 120, 200):
                actual = run(rows, call, WIDTH, mapped=True)
                _check(actual, _reference(rows, call, world_size, norm, device, WIDTH))
                call += 1
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        errors[rank] = traceback.format_exc()
    finally:
        dist.destroy_process_group()


def test_route_scatter_senders_fill_two_dispatch_waves():
    """Each launch keeps rows * (senders + 1) workgroups within twice the CUs,
    with the most senders that allow it."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.route_scatter import (
        route_scatter_senders,
    )

    rows = (1, 56, 57, 102, 103, 170, 171, 256)
    assert [route_scatter_senders(r, 256) for r in rows] == [8, 8, 4, 4, 2, 2, 1, 1]


@pytest.mark.parametrize("world_size", [4])
def test_muse_route_scatter_matches_unfused_path(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(
        _worker, args=(world_size, _open_port(), errors), nprocs=world_size, join=True
    )
    if errors:
        raise RuntimeError("\n".join(f"rank {r}: {e}" for r, e in errors.items()))
