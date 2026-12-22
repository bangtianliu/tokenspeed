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
        if width == 8192:
            from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
                iris_lamport_residual_rmsnorm,
            )
            from utils import assert_no_triton_compile

            # The first reduction starts with a zero residual.
            for count in (8, 1, 16):
                inputs = [p[:count] for p in partials]
                zeros = torch.zeros_like(inputs[0])
                reference = on_every_rank(
                    lambda rank: states[rank].run(inputs[rank], zeros, weight, EPS)
                )

                def project(rank):
                    return states[rank].run_embedding(inputs[rank], weight, EPS)

                if count == 8:
                    on_every_rank(project)
                with assert_no_triton_compile(iris_lamport_residual_rmsnorm):
                    actual = on_every_rank(project)
                for pair, ref in zip(actual, reference, strict=True):
                    for value, expected in zip(pair, ref, strict=True):
                        assert torch.equal(
                            value.view(torch.int16), expected.view(torch.int16)
                        )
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


def _check_grouped_conv_on_one_gpu(world_size: int) -> None:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
        iris_lamport_residual_rmsnorm,
    )
    from tokenspeed_kernel.ops.conv import dflash2_grouped_conv
    from utils import assert_no_triton_compile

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

    g = torch.Generator(device=device).manual_seed(17)
    max_rows = 16
    block_size = 8
    group_size = 128
    taps = 3
    for width in (4096, 8192):
        assert LamportResidualRMSNorm.supported(world_size, width)
        heaps = [_MockHeap(64 << 20, device) for _ in range(world_size)]
        states = [
            LamportResidualRMSNorm(_MockPeers(heaps, rank), max_rows, width)
            for rank in range(world_size)
        ]
        weight = torch.randn(width, device=device, generator=g).bfloat16()
        base = torch.randn(taps, width, device=device, generator=g).bfloat16()
        num_groups = width // group_size

        # Warm up both conv=True and conv=False specializations before checking
        # that varying row counts and strided delta never recompile.
        for rows in (1, max_rows):
            partials = [
                torch.randn(rows, width, device=device, generator=g).bfloat16()
                for _ in range(world_size)
            ]
            delta = torch.randn(
                rows, taps, num_groups, device=device, generator=g
            ).bfloat16()
            residual = torch.randn(rows, width, device=device, generator=g).bfloat16()
            on_every_rank(
                lambda rank: states[rank].run_grouped_conv(
                    partials[rank],
                    delta,
                    base,
                    block_size,
                    group_size,
                    residual,
                    weight,
                    EPS,
                )
            )
            on_every_rank(
                lambda rank: states[rank].run(partials[rank], residual, weight, EPS)
            )

        with assert_no_triton_compile(iris_lamport_residual_rmsnorm):
            for rows in range(1, max_rows + 1):
                partials = [
                    torch.randn(rows, width, device=device, generator=g).bfloat16()
                    for _ in range(world_size)
                ]
                partials[0][:, :7] = -0.0
                if rows % 2 == 0:
                    delta_buf = torch.randn(
                        rows * 2, taps + 1, num_groups, device=device, generator=g
                    ).bfloat16()
                    delta = delta_buf[::2, :taps, :]
                else:
                    delta = torch.randn(
                        rows, taps, num_groups, device=device, generator=g
                    ).bfloat16()
                residual = torch.randn(
                    rows, width, device=device, generator=g
                ).bfloat16()

                fused = on_every_rank(
                    lambda rank: states[rank].run_grouped_conv(
                        partials[rank],
                        delta,
                        base,
                        block_size,
                        group_size,
                        residual,
                        weight,
                        EPS,
                    )
                )
                unfused = on_every_rank(
                    lambda rank: states[rank].run(
                        dflash2_grouped_conv(
                            partials[rank], delta, base, block_size, group_size
                        ),
                        residual,
                        weight,
                        EPS,
                    )
                )
                for rank in range(world_size):
                    assert torch.equal(
                        fused[rank][0].view(torch.int16),
                        unfused[rank][0].view(torch.int16),
                    ), (width, rows, rank, "norm")
                    assert torch.equal(
                        fused[rank][1].view(torch.int16),
                        unfused[rank][1].view(torch.int16),
                    ), (width, rows, rank, "residual")
                plain = on_every_rank(
                    lambda rank: states[rank].run(partials[rank], residual, weight, EPS)
                )
                for norm_out, residual_out in plain[1:]:
                    assert torch.equal(
                        norm_out.view(torch.int16), plain[0][0].view(torch.int16)
                    )
                    assert torch.equal(residual_out, plain[0][1])

        for state in states:
            for mailbox in (state.scatter, state.gather):
                assert torch.all(mailbox.view(torch.int32) == -(1 << 31)), width


def _grouped_conv_worker(world_size, error_dict):
    try:
        _check_grouped_conv_on_one_gpu(world_size)
    except Exception:
        error_dict[0] = traceback.format_exc()


@pytest.mark.parametrize("world_size", [4, 8])
def test_grouped_conv_residual_rmsnorm_bitwise_matches_unfused_on_one_gpu(
    world_size, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", str(2 * world_size))
    context = mp.get_context("spawn")
    error_dict = context.Manager().dict()
    process = context.Process(
        target=_grouped_conv_worker, args=(world_size, error_dict)
    )
    process.start()
    process.join()
    if error_dict:
        raise RuntimeError(error_dict[0])
    assert process.exitcode == 0


def _check_rmsnorm_no_residual_on_one_gpu(world_size: int) -> None:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
        iris_lamport_residual_rmsnorm,
    )
    from tokenspeed_kernel.ops.layernorm import rmsnorm
    from utils import assert_no_triton_compile

    device = torch.device("cuda")
    streams = [torch.cuda.Stream() for _ in range(world_size)]
    max_rows = 16

    def on_every_rank(launch):
        torch.cuda.synchronize()
        outputs = []
        for rank in range(world_size):
            with torch.cuda.stream(streams[rank]):
                outputs.append(launch(rank))
        torch.cuda.synchronize()
        return outputs

    gen = torch.Generator(device=device).manual_seed(2026 + world_size)
    for width in (4096, 8192):
        assert LamportResidualRMSNorm.supported(world_size, width)
        heaps = [_MockHeap(64 << 20, device) for _ in range(world_size)]
        states = [
            LamportResidualRMSNorm(_MockPeers(heaps, rank), max_rows, width)
            for rank in range(world_size)
        ]
        weight = torch.randn(width, dtype=torch.bfloat16, device=device, generator=gen)

        warm = [
            torch.zeros((1, width), dtype=torch.bfloat16, device=device)
            for _ in range(world_size)
        ]
        on_every_rank(lambda rank: states[rank].run_rmsnorm(warm[rank], weight, EPS))
        on_every_rank(
            lambda rank: states[rank].run(warm[rank], warm[rank], weight, EPS)
        )

        with assert_no_triton_compile(iris_lamport_residual_rmsnorm):
            for rows in (1, 2, 8, 16):
                shard = width // world_size
                partials = [
                    torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
                    for _ in range(world_size)
                ]
                for rank in range(world_size):
                    partials[rank][:, rank * shard : (rank + 1) * shard] = torch.randn(
                        (rows, shard),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    )
                outs = on_every_rank(
                    lambda rank: states[rank].run_rmsnorm(partials[rank], weight, EPS)
                )
                zeros = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
                zero_res_outs = on_every_rank(
                    lambda rank: states[rank].run(partials[rank], zeros, weight, EPS)[0]
                )
                gathered = partials[0].float()
                for partial in partials[1:]:
                    gathered += partial.float()
                expected_norm = rmsnorm(gathered.bfloat16(), weight, EPS)
                for rank, out in enumerate(outs):
                    # Order-class vs triton_rmsnorm (same <= 1 BF16 ULP bound as
                    # test_residual_rmsnorm_matches_the_unfused_path_on_one_gpu):
                    # the reduced sum IS rounded to BF16 in the Lamport mailbox
                    # before RMSNorm, only the FP32 sum(x^2) reduction tree differs.
                    assert _bf16_steps_apart(out, expected_norm).max() <= 1, (
                        world_size,
                        width,
                        rows,
                        rank,
                    )
                    # Bitwise identical to run() with zero residual and across ranks.
                    assert torch.equal(
                        out.view(torch.int16), zero_res_outs[rank].view(torch.int16)
                    )
                    assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))

        for state in states:
            for mailbox in (state.scatter, state.gather):
                assert torch.all(mailbox.view(torch.int32) == -(1 << 31)), width


def _rmsnorm_no_residual_worker(world_size, error_dict):
    try:
        _check_rmsnorm_no_residual_on_one_gpu(world_size)
    except Exception:
        error_dict[0] = traceback.format_exc()


@pytest.mark.parametrize("world_size", [4, 8])
def test_lamport_rmsnorm_matches_allreduce_plus_rmsnorm_on_one_gpu(
    world_size, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", str(2 * world_size))
    context = mp.get_context("spawn")
    error_dict = context.Manager().dict()
    process = context.Process(
        target=_rmsnorm_no_residual_worker, args=(world_size, error_dict)
    )
    process.start()
    process.join()
    if error_dict:
        raise RuntimeError(error_dict[0])
    assert process.exitcode == 0
