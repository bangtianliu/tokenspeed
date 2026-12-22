# Copyright (c) 2026 LightSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

from tokenspeed.runtime.execution.runtime_states import RuntimeStates


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "runtime_states_commit_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _build_runtime_states(device: torch.device, width: int = 8) -> RuntimeStates:
    return RuntimeStates(
        req_pool_size=32,
        output_length=width,
        vocab_size=128,
        input_vocab_size=128,
        device=device,
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_runtime_states_commit_drafted_candidates_cpu_unmocked(
    dtype: torch.dtype,
) -> None:
    states = _build_runtime_states(torch.device("cpu"), width=8)
    states.future_input_map.fill_(-7)
    states.spec_candidates_ready.fill_(False)
    ref_map = states.future_input_map.clone()
    ref_ready = states.spec_candidates_ready.clone()

    indices = torch.tensor([11, 2, 19, 5], dtype=torch.int64)
    tokens = torch.arange(32, dtype=dtype).reshape(4, 8)
    states.commit_drafted_candidates(indices, tokens)

    ref_map[indices] = tokens.to(torch.int32)
    ref_ready.index_fill_(0, indices, True)
    assert torch.equal(states.future_input_map, ref_map)
    assert torch.equal(states.spec_candidates_ready, ref_ready)

    # Empty slice is a no-op.
    states.commit_drafted_candidates(
        torch.empty(0, dtype=torch.int64),
        torch.empty((0, 8), dtype=dtype),
    )
    assert torch.equal(states.future_input_map, ref_map)
    assert torch.equal(states.spec_candidates_ready, ref_ready)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_runtime_states_commit_drafted_candidates_gpu_bitwise(
    dtype: torch.dtype,
) -> None:
    from tokenspeed_kernel.ops.metadata.draft_commit import (
        _commit_draft_candidates_kernel,
    )

    device = torch.device("cuda")
    states = _build_runtime_states(device, width=8)
    states.future_input_map.fill_(-1)
    states.spec_candidates_ready.fill_(False)
    ref_map = states.future_input_map.clone()
    ref_ready = states.spec_candidates_ready.clone()

    warm_idx = torch.tensor([0], dtype=torch.int64, device=device)
    warm_tok = torch.zeros((1, 8), dtype=dtype, device=device)
    states.commit_drafted_candidates(warm_idx, warm_tok)
    ref_map[warm_idx] = warm_tok.to(torch.int32)
    ref_ready.index_fill_(0, warm_idx, True)

    with _kernel_test_utils().assert_no_triton_compile(_commit_draft_candidates_kernel):
        for indices_list in ([3, 17, 1, 29], [5, 2]):
            indices = torch.tensor(indices_list, dtype=torch.int64, device=device)
            full_tokens = torch.randint(
                0, 128, (len(indices_list) * 2, 8), dtype=dtype, device=device
            )
            tokens = full_tokens[::2]
            states.commit_drafted_candidates(indices, tokens)
            ref_map[indices] = tokens.to(torch.int32)
            ref_ready.index_fill_(0, indices, True)
            assert torch.equal(states.future_input_map, ref_map)
            assert torch.equal(states.spec_candidates_ready, ref_ready)
