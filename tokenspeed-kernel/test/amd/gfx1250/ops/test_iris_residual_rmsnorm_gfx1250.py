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

"""Row-owned Lamport all-reduce + residual RMSNorm on gfx1250 (wave32): the
residual bitwise and the norm within one BF16 step of the unfused group sum
and norm launch, the mailboxes restored, and launches of changing row counts
reusing them; mock ranks on one GPU, one stream and hardware queue each."""

import traceback

import pytest
import torch
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna5, reason="the wave32 layouts target gfx1250"
)

EPS = 1e-5


class _MockHeap:
    """One mock rank's symmetric heap: buffers at the same offsets as every
    other rank's, in one allocation of the test's single GPU."""

    def __init__(self, nbytes: int, device: torch.device):
        self.storage = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.base = self.storage.data_ptr()
        self.used = 0

    def empty(self, shape, dtype):
        nbytes = dtype.itemsize
        for size in shape:
            nbytes *= size
        view = self.storage[self.used : self.used + nbytes].view(dtype).view(shape)
        self.used += -(-nbytes // 256) * 256
        return view


class _MockPeers:
    """The ``IrisGroup`` fields the fused reduction reads, for mock rank
    ``rank`` of the heaps' world."""

    def __init__(self, heaps: list[_MockHeap], rank: int):
        self.ctx = heaps[rank]
        self.rank = rank
        self.world_size = len(heaps)
        addresses = [heap.base for heap in heaps]
        self.addresses = tuple(addresses + [addresses[-1]] * (8 - len(addresses)))


def _bf16_steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many representable BF16 values lie between a and b, elementwise."""

    def ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def _check_on_one_gpu(world_size: int) -> None:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    device = torch.device("cuda")
    streams = [torch.cuda.Stream() for _ in range(world_size)]

    def on_every_rank(launch):
        torch.cuda.synchronize()
        outputs = []
        for rank in range(world_size):
            with torch.cuda.stream(streams[rank]):
                outputs.append(launch(rank))
        torch.cuda.synchronize()
        return outputs

    g = torch.Generator(device=device).manual_seed(7)
    # The narrowest and widest rows the wave32 layout covers, and Muse
    # Spark's draft hidden size.
    for width in (1024, 4096, 8192):
        assert LamportResidualRMSNorm.supported(world_size, width)
        heaps = [_MockHeap(64 << 20, device) for _ in range(world_size)]
        states = [
            LamportResidualRMSNorm(_MockPeers(heaps, rank), 16, width)
            for rank in range(world_size)
        ]
        weight = torch.randn(width, device=device, generator=g).bfloat16()
        # Fewer rows than ranks, uneven owner blocks, and every owner busy;
        # each launch reuses the mailboxes the previous one restored.
        for rows in (1, 6, 16, 3, 16):
            partials = [
                torch.randn(rows, width, device=device, generator=g).bfloat16()
                for _ in range(world_size)
            ]
            # Negative zero is sent as zero.
            partials[0][:, :7] = -0.0
            residual = torch.randn(rows, width, device=device, generator=g).bfloat16()
            fused = on_every_rank(
                lambda rank: states[rank].run(partials[rank], residual, weight, EPS)
            )
            reduced = partials[0].float()
            for partial in partials[1:]:
                reduced += partial.float()
            expected_norm, expected_residual = rmsnorm(
                reduced.bfloat16(), weight, EPS, residual=residual
            )
            for norm_out, residual_out in fused:
                assert torch.equal(residual_out, expected_residual), (width, rows)
                assert _bf16_steps_apart(norm_out, expected_norm).max() <= 1, (
                    width,
                    rows,
                )
            # Every rank's outputs are the same bits.
            for norm_out, residual_out in fused[1:]:
                assert torch.equal(
                    norm_out.view(torch.int16), fused[0][0].view(torch.int16)
                )
                assert torch.equal(residual_out, fused[0][1])
        for state in states:
            for mailbox in (state.scatter, state.gather):
                assert torch.all(mailbox.view(torch.int32) == -(1 << 31)), width


def _one_gpu_worker(world_size, error_dict):
    try:
        _check_on_one_gpu(world_size)
    except Exception:
        error_dict[0] = traceback.format_exc()


@pytest.mark.parametrize("world_size", [4, 8])
def test_residual_rmsnorm_matches_the_unfused_path_on_one_gpu(world_size, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # A fresh process whose runtime gives every mock rank's stream its own
    # hardware queue: the launches spin on each other.
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", str(2 * world_size))
    context = mp.get_context("spawn")
    error_dict = context.Manager().dict()
    process = context.Process(target=_one_gpu_worker, args=(world_size, error_dict))
    process.start()
    process.join()
    if error_dict:
        raise RuntimeError(error_dict[0])
    assert process.exitcode == 0
