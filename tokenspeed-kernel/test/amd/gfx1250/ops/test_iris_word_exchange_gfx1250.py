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

"""gfx1250 Iris word exchange: all-gathers and broadcasts of every bit
pattern, of sizes that grow and shrink between calls, eager and under
CUDA-graph replay."""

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

MAX_WORDS = 4096


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _words(words: int, call: int, rank: int) -> torch.Tensor:
    """Rank-and-call-specific int32 words over the whole range, including
    zero, -1 and INT32_MIN (an empty-looking bit pattern elsewhere)."""
    g = torch.Generator().manual_seed(1000 * call + rank)
    values = torch.randint(-(2**31), 2**31, (words,), generator=g, dtype=torch.int64)
    values[::7] = 0
    values[1::11] = -1
    values[2::13] = -(2**31)
    return values.to(torch.int32)


def _worker(rank, world_size, port, errors):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo", init_method=f"tcp://localhost:{port}", rank=rank, world_size=world_size
    )
    try:
        from tokenspeed_kernel.ops.communication._iris import (
            IrisGroup,
            get_or_create_context,
        )
        from tokenspeed_kernel.ops.communication._iris.word_exchange import (
            IrisWordExchange,
        )

        ctx = get_or_create_context(heap_size=64 << 20)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        exchange = IrisWordExchange(group, MAX_WORDS)
        group.finish_prepare()
        assert exchange.serves(4 * MAX_WORDS)
        assert not exchange.serves(4 * MAX_WORDS + 4)
        assert not exchange.serves(6)

        def gathered(words, call):
            return torch.cat([_words(words, call, r) for r in range(world_size)])

        # Eager: grids that grow and shrink between calls, partial blocks,
        # gathers and broadcasts interleaved, and enough calls to reuse each
        # mailbox many times.
        call = 0
        for words in (1, 256, 4096, 3, 1000, 1, 4095, 64, 64, 2, 300, 4096, 1):
            local = _words(words, call, rank).to(device)
            out = torch.empty(world_size * words, dtype=torch.int32, device=device)
            exchange.all_gather(out, local)
            assert torch.equal(out.cpu(), gathered(words, call)), (words, call)
            # A broadcast in place of a multi-dimensional, wider-typed tensor.
            if words % 2 == 0:
                mine = _words(words, call + 1, rank).to(device).view(torch.int64)
                exchange.broadcast(mine)
                want = _words(words, call + 1, 0).view(torch.int64)
                assert torch.equal(mine.cpu(), want), (words, call)
            call += 2
        torch.cuda.synchronize()

        # Graph replay with fresh data each time, two sizes interleaved.
        small = torch.empty(8, dtype=torch.int32, device=device)
        large = torch.empty(3000, dtype=torch.int32, device=device)
        small_out = torch.empty(world_size * 8, dtype=torch.int32, device=device)
        large_out = torch.empty(world_size * 3000, dtype=torch.int32, device=device)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            exchange.all_gather(small_out, small)
            exchange.all_gather(large_out, large)
            exchange.broadcast(small)
        for replay in range(6):
            small.copy_(_words(8, call, rank))
            large.copy_(_words(3000, call + 1, rank))
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(small_out.cpu(), gathered(8, call)), replay
            assert torch.equal(large_out.cpu(), gathered(3000, call + 1)), replay
            assert torch.equal(small.cpu(), _words(8, call, 0)), replay
            call += 2
        dist.barrier()
    except Exception:
        errors[rank] = traceback.format_exc()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [4, 8])
def test_word_exchange_gathers_and_broadcasts_every_bit(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} GPUs")
    errors = mp.Manager().dict()
    mp.spawn(
        _worker, args=(world_size, _open_port(), errors), nprocs=world_size, join=True
    )
    assert not errors, "\n".join(f"rank {r}: {e}" for r, e in errors.items())


def test_word_exchange_refuses_other_group_sizes():
    from tokenspeed_kernel.ops.communication._iris.word_exchange import (
        IrisWordExchange,
    )

    class _Two:
        world_size = 2

    with pytest.raises(ValueError, match="4 or 8 ranks"):
        IrisWordExchange(_Two(), 16)
