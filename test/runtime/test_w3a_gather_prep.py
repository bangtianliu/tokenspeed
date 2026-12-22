# Copyright 2025-2026 LightSeek, Inc.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://opensource.org/licenses/MIT
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""W3a tests: fused decode input prep + gather_clamped_decode_inputs."""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch
from tokenspeed_kernel.ops.metadata import gather_clamped_decode_inputs
from tokenspeed_kernel.ops.metadata.dflash_prep import (
    _gather_clamped_decode_inputs_kernel,
)


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "w3a_gather_prep_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("bs", [1, 2, 8, 16])
def test_w3a_gather_clamped_with_pos_seq_bitwise_gpu(width: int, bs: int):
    from tokenspeed.runtime.execution.cache_loc_kernel import fused_decode_input_prep

    input_vocab = 200
    cand_vocab = 120
    gen = torch.Generator(device="cpu").manual_seed(800 + 17 * width + bs)
    fmap = torch.randint(
        -10, 250, (bs + 6, width), generator=gen, dtype=torch.int32
    ).cuda()
    slots = (torch.randperm(bs, generator=gen, dtype=torch.int64) + 1).cuda()
    valid_lens = torch.randint(
        0, 5000, (bs + 7,), generator=gen, dtype=torch.int32
    ).cuda()
    # Include a stopped row whose valid_cache_lengths stays fixed at 0
    valid_lens[slots[0]] = 0

    ref_ids = torch.empty(bs * width, dtype=torch.int32, device="cuda")
    ref_pos = torch.empty(bs * width, dtype=torch.int64, device="cuda")
    ref_seq = torch.empty(bs, dtype=torch.int32, device="cuda")
    gather_clamped_decode_inputs(fmap, slots, ref_ids, input_vocab, cand_vocab)
    fused_decode_input_prep(
        positions_ptr=ref_pos,
        seq_lens_out_ptr=ref_seq,
        req_pool_indices=slots,
        valid_cache_lengths=valid_lens,
        uniform_input_length=width,
    )

    got_ids = torch.empty_like(ref_ids)
    got_pos = torch.empty_like(ref_pos)
    got_seq = torch.empty_like(ref_seq)
    gather_clamped_decode_inputs(
        fmap,
        slots,
        got_ids,
        input_vocab,
        cand_vocab,
        valid_cache_lengths=valid_lens,
        positions_out=got_pos,
        seq_lens_out=got_seq,
    )
    assert torch.equal(got_ids, ref_ids)
    assert torch.equal(got_pos, ref_pos)
    assert torch.equal(got_seq, ref_seq)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_w3a_no_triton_recompile_gpu():
    assert_no_triton_compile = _kernel_test_utils().assert_no_triton_compile

    def _run(bs: int):
        fmap = torch.zeros((bs + 4, 8), dtype=torch.int32, device="cuda")
        slots = torch.arange(1, bs + 1, dtype=torch.int64, device="cuda")
        vlen = torch.zeros((bs + 5,), dtype=torch.int32, device="cuda")
        gather_clamped_decode_inputs(
            fmap,
            slots,
            torch.empty(bs * 8, dtype=torch.int32, device="cuda"),
            200,
            120,
            valid_cache_lengths=vlen,
            positions_out=torch.empty(bs * 8, dtype=torch.int64, device="cuda"),
            seq_lens_out=torch.empty(bs, dtype=torch.int32, device="cuda"),
        )

    _run(1)
    with assert_no_triton_compile(_gather_clamped_decode_inputs_kernel):
        for bs in (2, 8, 16):
            _run(bs)


def test_w3a_partial_pos_seq_args_raises_cpu():
    fmap = torch.zeros((4, 8), dtype=torch.int32)
    slots = torch.tensor([1], dtype=torch.int64)
    out = torch.empty(8, dtype=torch.int32)
    with pytest.raises(ValueError, match="must all be provided together"):
        gather_clamped_decode_inputs(
            fmap,
            slots,
            out,
            200,
            120,
            valid_cache_lengths=torch.zeros(5, dtype=torch.int32),
        )


def test_w3a_skips_fused_gather_when_drafter_has_pending_round_writes():
    """Drafters whose complete_round() may still write future_input_map
    (EagleHarnessDrafter, DeepseekV41DSpark, or any drafter with decode_overlap)
    must report has_pending_round_writes() == True so W3a does not read
    future_input_map early during fill_input_buffers."""
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (
        EagleHarness,
    )

    base_plain = object.__new__(BaseDrafter)
    base_plain.decode_overlap = None
    assert base_plain.has_pending_round_writes() is False

    base_overlap = object.__new__(BaseDrafter)
    base_overlap.decode_overlap = object()
    assert base_overlap.has_pending_round_writes() is True

    eh = object.__new__(EagleHarness)
    eh.decode_overlap = None
    assert eh.has_pending_round_writes() is True

    ds = object.__new__(DeepseekV41DSpark)
    ds.decode_overlap = None
    assert ds.has_pending_round_writes() is True

    for drafter, expected in (
        (None, True),
        (base_plain, True),
        (base_overlap, False),
        (eh, False),
        (ds, False),
    ):
        assert (drafter is None or not drafter.has_pending_round_writes()) is expected
