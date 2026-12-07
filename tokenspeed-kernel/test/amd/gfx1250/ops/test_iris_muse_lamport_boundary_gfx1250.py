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
"""gfx1250 Muse attention boundary: the Lamport push all-reduce fused with the
gated residual update and both RMSNorms, eager and under CUDA-graph replay."""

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

HIDDEN = 8192
EPS = 1e-6
WEIGHT_OFFSET = 1.0


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _branch(rows: int, call: int, rank: int, device) -> torch.Tensor:
    """Rank-and-call-specific BF16 rows, with negative zeros sprinkled in:
    the mailbox marks empty slots with negative zero."""
    generator = torch.Generator(device=device).manual_seed(1000 * call + rank)
    values = torch.randn(rows, HIDDEN, device=device, generator=generator)
    values[:, ::97] = -0.0
    return values.to(torch.bfloat16)


def _reference(stream, rows, call, world_size, post, alpha, beta, pre, device):
    """The unfused path: FP32 rank-order sum rounded to BF16, then the
    Triton boundary."""
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        triton_post_norm_residual_pre_norm,
    )

    reduced = _branch(rows, call, 0, device).float()
    for rank in range(1, world_size):
        reduced += _branch(rows, call, rank, device).float()
    return triton_post_norm_residual_pre_norm(
        stream,
        reduced.to(torch.bfloat16),
        post,
        EPS,
        WEIGHT_OFFSET,
        alpha,
        beta,
        pre,
        EPS,
        WEIGHT_OFFSET,
        False,
        None,
        1,
    )


def _check(actual, expected):
    for got, reference in zip(actual, expected):
        torch.testing.assert_close(
            got,
            reference,
            atol=1e-5 if got.dtype == torch.float32 else 0.015625,
            rtol=2e-5 if got.dtype == torch.float32 else 0.008,
        )


def _worker(rank, world_size, port, errors):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=f"tcp://localhost:{port}", rank=rank, world_size=world_size
    )
    try:
        from tokenspeed_kernel.ops.communication._iris.muse_spark import (
            prepare_muse_lamport_boundary,
        )
        from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
            iris_fused_lamport_allreduce_muse_attntail,
        )
        from tokenspeed_kernel.ops.communication._iris.muse_spark.boundary import (
            MUSE_BOUNDARY_MAX_ROWS,
            MUSE_WEIGHTED_BOUNDARY_MAX_ROWS,
            MuseLamportBoundary,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            configure_iris,
            create_iris_state,
            reserve_iris_heap,
        )

        configure_iris(heap_size=None, allocator_type=None)
        reserve_iris_heap(
            "test_muse_lamport_boundary",
            MuseLamportBoundary.heap_bytes(MUSE_BOUNDARY_MAX_ROWS, world_size, device),
        )
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=64 * HIDDEN,
            producer_direct_max_numel=0,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        boundary = prepare_muse_lamport_boundary(state, MUSE_BOUNDARY_MAX_ROWS)
        torch.manual_seed(7)
        pre = torch.randn(HIDDEN, device=device).bfloat16()
        post = torch.randn(HIDDEN, device=device).bfloat16()
        beta = torch.sigmoid(torch.randn(HIDDEN, device=device))
        alpha = torch.sqrt(1 - beta.square())

        def run(branch, stream, post_weight):
            return boundary(
                branch,
                stream,
                post_weight,
                alpha,
                beta,
                pre,
                EPS,
                WEIGHT_OFFSET,
                EPS,
                WEIGHT_OFFSET,
            )

        # The row limits, with and without a post-norm weight.
        probe = torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=device)
        stream_probe = torch.empty(1, HIDDEN, device=device)
        for rows, weight, accepted in (
            (MUSE_WEIGHTED_BOUNDARY_MAX_ROWS, post, True),
            (MUSE_WEIGHTED_BOUNDARY_MAX_ROWS + 1, post, False),
            (MUSE_BOUNDARY_MAX_ROWS, None, True),
            (MUSE_BOUNDARY_MAX_ROWS + 1, None, False),
        ):
            branch = probe.expand(rows, HIDDEN).contiguous()
            stream = stream_probe.expand(rows, HIDDEN).contiguous()
            assert (
                boundary.can_run(branch, stream, weight, alpha, beta, pre) == accepted
            )

        # Eager: both peer orders (rotation from five rows), both norm forms,
        # every sender count (on 256 CUs: 8 to 28 rows, 4 to 51 and 86 to 153,
        # 2 to 85 and 154 to 512) with
        # its first and last row counts, interleaved, and enough calls per
        # sender count to wrap each mailbox's three-stage rotation.
        call = 0
        for rows in (
            *(1, 2, 5, 8, 1, 26, 3, 1, 8, 8),
            *(28, 29, 64, 51, 52, 32, 29, 64, 48, 52, 64, 28, 33),
            *(86, 153, 85, 154, 256, 100, 200, 86, 153, 154, 256, 51, 128, 256),
            *(257, 512, 320, 154, 512, 384, 257, 256, 300),
        ):
            weight = (
                None if rows > MUSE_WEIGHTED_BOUNDARY_MAX_ROWS or call % 2 else post
            )
            stream = torch.randn(rows, HIDDEN, device=device)
            expected = _reference(
                stream, rows, call, world_size, weight, alpha, beta, pre, device
            )
            _check(run(_branch(rows, call, rank, device), stream, weight), expected)
            call += 1

        # Graph replay with fresh data each time; one rank lags so peers
        # wait in the mailbox.
        rows_sequence = (8, 1, 40, 64, 128, 256, 384, 512, 8)
        branches = [
            torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
            for rows in rows_sequence
        ]
        streams = [torch.randn(rows, HIDDEN, device=device) for rows in rows_sequence]
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        weights = [
            post if rows <= MUSE_WEIGHTED_BOUNDARY_MAX_ROWS else None
            for rows in rows_sequence
        ]
        with torch.cuda.graph(graph):
            outputs = [
                run(branch, stream, weight)
                for branch, stream, weight in zip(branches, streams, weights)
            ]
        for replay in range(4):
            calls = [call + index for index in range(len(rows_sequence))]
            for branch, rows, index in zip(branches, rows_sequence, calls):
                branch.copy_(_branch(rows, index, rank, device))
            torch.cuda.synchronize()
            dist.barrier()
            if rank == replay % world_size:
                torch.cuda._sleep(10000)
            graph.replay()
            torch.cuda.synchronize()
            for actual, stream, rows, index, weight in zip(
                outputs, streams, rows_sequence, calls, weights
            ):
                _check(
                    actual,
                    _reference(
                        stream,
                        rows,
                        index,
                        world_size,
                        weight,
                        alpha,
                        beta,
                        pre,
                        device,
                    ),
                )
            call += len(rows_sequence)

        # Rows reach the kernel only through the grid, the sender count and
        # the two-valued peer-rotation bucket: new row counts reuse what ran
        # above.
        with assert_no_triton_compile(iris_fused_lamport_allreduce_muse_attntail):
            for rows, weight in (
                (3, post),
                (7, None),
                (17, post),
                (30, None),
                (60, None),
            ):
                stream = torch.randn(rows, HIDDEN, device=device)
                expected = _reference(
                    stream, rows, call, world_size, weight, alpha, beta, pre, device
                )
                _check(run(_branch(rows, call, rank, device), stream, weight), expected)
                call += 1
        torch.cuda.synchronize()
        dist.barrier()
    except Exception:
        errors[rank] = traceback.format_exc()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [4])
def test_muse_lamport_boundary_matches_unfused_path(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(
        _worker, args=(world_size, _open_port(), errors), nprocs=world_size, join=True
    )
    if errors:
        raise RuntimeError("\n".join(f"rank {r}: {e}" for r, e in errors.items()))


def test_boundary_senders_fill_one_dispatch_wave():
    """Each launch keeps rows * (senders + 1) workgroups within the CUs, with
    the most senders that allow it, else within three times the CUs, else
    takes two senders."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.boundary import (
        boundary_senders,
    )

    assert [boundary_senders(rows, 256) for rows in (1, 26, 28, 29, 51, 52, 64)] == [
        8,
        8,
        8,
        4,
        4,
        2,
        2,
    ]
    # Past one wave: the most senders within three waves.
    assert [boundary_senders(rows, 256) for rows in (65, 85, 86, 153, 154, 256)] == [
        2,
        2,
        4,
        4,
        2,
        2,
    ]
    # Past three waves: two senders, never one.
    assert [boundary_senders(rows, 256) for rows in (257, 320, 512)] == [2, 2, 2]
