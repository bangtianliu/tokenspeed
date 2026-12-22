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

"""buffer-by-buffer skip vs fresh upload, shared key, and counters."""

from __future__ import annotations

from test.runtime.test_draft_table_refresh import _contract
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.staging_ring import StepStaging, StepStagingLayout
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec


def _make_fop(
    bs: int,
    slots: list[int],
    full_arr: np.ndarray,
    sliding_arr: np.ndarray,
    *,
    num_extends: int = 0,
):
    sp_f = np.array([full_arr.shape[1]] * bs, dtype=np.int32)
    sp_s = np.array([sliding_arr.shape[1]] * bs, dtype=np.int32)
    # C++ ForwardOp cannot be constructed from Python without a full scheduler; stub supplies only read fields.
    return SimpleNamespace(
        num_extends=lambda: num_extends,
        request_pool_indices=list(slots),
        block_table_windows=lambda: {
            "full_attention": (full_arr, full_arr.shape[1]),
            "sliding_window": (sliding_arr, sliding_arr.shape[1]),
        },
        block_table_spans=lambda: {
            "full_attention": sp_f,
            "sliding_window": sp_s,
        },
    )


def test_shared_decode_table_key_covers_all_groups_and_invalidates_cpu():
    """The shared key covers every published target + draft group (including a
    page append in one group only), returns None on state groups or
    validate_page_ids, and releases cached tables on invalidate_decode_prep_cache()."""
    ex = object.__new__(ModelExecutor)
    ex._validate_page_ids = False
    ex._cached_decode_table_key = None
    ex._cached_decode_block_tables = None
    ex.decode_tables_skipped = 0
    ex.decode_tables_uploaded = 0
    ex.draft_attn_backend = None
    ex.input_buffers = None
    ex._cache_runtime_contract = _contract(
        CacheGroupSpec("full_attention", "full_history", 128, 1, replayable=False),
        CacheGroupSpec(
            "sliding_window",
            "sliding_window",
            128,
            1,
            sliding_window_tokens=512,
            replayable=False,
        ),
    )

    f0 = np.array([[10, 20]], dtype=np.int32)
    s0 = np.array([[30, 40]], dtype=np.int32)
    k0 = ex._build_decode_table_key(_make_fop(1, [1], f0, s0), 1)
    assert k0 is not None
    assert ex._build_decode_table_key(_make_fop(1, [1], f0.copy(), s0.copy()), 1) == k0
    # Append in one group only (sliding_window) while full_attention unchanged
    s_app = np.array([[30, 40, 50]], dtype=np.int32)
    assert ex._build_decode_table_key(_make_fop(1, [1], f0, s_app), 1) != k0
    # Append in full_attention only while sliding_window unchanged
    f_app = np.array([[10, 20, 60]], dtype=np.int32)
    assert ex._build_decode_table_key(_make_fop(1, [1], f_app, s0), 1) != k0
    # Swap two pages at same length
    f_swap = np.array([[20, 10]], dtype=np.int32)
    assert ex._build_decode_table_key(_make_fop(1, [1], f_swap, s0), 1) != k0
    assert ex._build_decode_table_key(_make_fop(1, [2], f0, s0), 1) != k0
    assert (
        ex._build_decode_table_key(_make_fop(1, [1], f0, s0, num_extends=1), 1) is None
    )
    ex._validate_page_ids = True
    assert ex._build_decode_table_key(_make_fop(1, [1], f0, s0), 1) is None
    ex._validate_page_ids = False

    ex._cache_runtime_contract = _contract(
        CacheGroupSpec("full_attention", "full_history", 128, 1, replayable=False),
        CacheGroupSpec("linear_state", "state", replayable=False),
    )
    assert ex._build_decode_table_key(_make_fop(1, [1], f0, s0), 1) is None

    ex._cached_decode_table_key = k0
    ex._cached_decode_block_tables = {
        "full_attention": torch.zeros((1, 2), dtype=torch.int32)
    }
    ex.invalidate_decode_prep_cache()
    assert ex._cached_decode_table_key is None
    assert ex._cached_decode_block_tables is None


def test_step_inputs_skip_matches_fresh_upload_all_buffers_cpu(monkeypatch):
    """Compare every buffer written by _upload_step_inputs (row slots,
    state-write rows, input lengths, tape registers) between skipped and fresh
    uploads across steady decode, padding, dummy fill, prefill, capture reset,
    aborted request, and upload exception."""
    monkeypatch.setattr(
        "tokenspeed.runtime.execution.input_buffer.fused_decode_input_prep",
        lambda **kw: None,
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.execution.input_buffer.compute_position_triton",
        lambda **kw: None,
    )

    def _make_ib():
        return InputBuffers(
            max_bs=4,
            max_num_tokens=32,
            state_write_padding_pool_index=4,
            device="cpu",
            reads_state_checkpoints=False,
        )

    ib = _make_ib()
    ref = _make_ib()
    monkeypatch.setattr(
        ib, "_bulk_pinned", lambda *specs: [torch.empty(n, dtype=dt) for n, dt in specs]
    )
    monkeypatch.setattr(
        ref,
        "_bulk_pinned",
        lambda *specs: [torch.empty(n, dtype=dt) for n, dt in specs],
    )
    layout = StepStagingLayout(
        max_bs=4,
        tape_regs=ib.step_inputs_layout.tape_regs,
        output_pack_numel=32,
    )
    staging = StepStaging(slot=0, layout=layout, pin_memory=False)
    staging_ref = StepStaging(slot=1, layout=layout, pin_memory=False)
    rs = RuntimeStates(4, 256, 256, 8, device="cpu")

    def _fop(slots, lens, fresh, num_extends=0):
        # C++ ForwardOp cannot be constructed from Python without a full scheduler; stub supplies only read fields.
        return SimpleNamespace(
            request_ids=list(range(len(slots))),
            num_extends=lambda: num_extends,
            request_pool_indices=list(slots),
            input_lengths=list(lens),
            decode_input_ids=None,
            execution_slots=list(slots),
            execution_slot_fresh=list(fresh),
            extend_prefix_lens=[0] * num_extends,
            extend_replay_lens=[0] * num_extends,
            prefill_lengths=list(lens[:num_extends]),
            input_ids=np.zeros((sum(lens[:num_extends]),), dtype=np.int32),
            shifted_input_ids=np.zeros((sum(lens[:num_extends]),), dtype=np.int32),
        )

    def _assert_all_buffers_equal(fop, total_tokens):
        ref.invalidate_step_inputs_cache()
        ref.fill_input_buffers(fop, rs, total_tokens, staging=staging_ref)
        assert torch.equal(ib.fresh_execution_slots(), ref.fresh_execution_slots())
        assert torch.equal(ib.execution_slots_buf, ref.execution_slots_buf)
        assert torch.equal(ib.req_pool_indices_buf, ref.req_pool_indices_buf)
        assert torch.equal(
            ib.state_write_req_pool_indices_buf, ref.state_write_req_pool_indices_buf
        )
        assert torch.equal(ib.input_lengths_buf, ref.input_lengths_buf)
        # Compare everything past the unused fresh-slots tail of row 0
        row0_bytes = ib.max_bs * 8
        assert torch.equal(ib._step_inputs[row0_bytes:], ref._step_inputs[row0_bytes:])

    # 1. Steady decode: first uploads, second skips; all buffers bit-equal
    f1 = _fop([1], [8], [False])
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 1 and ib.step_inputs_skipped == 0
    _assert_all_buffers_equal(f1, 8)
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 1 and ib.step_inputs_skipped == 1
    _assert_all_buffers_equal(f1, 8)

    # 2. After padding overwrite (invalidates) -> re-uploads & matches fresh
    ib.invalidate_step_inputs_cache()
    ib.req_pool_indices_buf[1] = 4
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 2
    _assert_all_buffers_equal(f1, 8)

    # 3. After dummy fill -> re-uploads & matches fresh
    ib.fill_dummy_decode_buffers(2, 16)
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 3
    _assert_all_buffers_equal(f1, 8)

    # 4. After capture reset (reset_row_slots) -> re-uploads & matches fresh
    ib.reset_row_slots()
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 4
    _assert_all_buffers_equal(f1, 8)

    # 5. Prefill between two decodes -> re-uploads both & matches fresh
    f_ext = _fop([2], [4], [True], num_extends=1)
    ib.fill_input_buffers(f_ext, rs, 4, staging=staging)
    assert ib.step_inputs_uploaded == 5
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 6
    _assert_all_buffers_equal(f1, 8)

    # 6. Aborted request (2 -> 1 rows, slot dropped) -> re-uploads & matches fresh
    f2 = _fop([1, 2], [8, 8], [False, False])
    ib.fill_input_buffers(f2, rs, 16, staging=staging)
    assert ib.step_inputs_uploaded == 7
    ib.fill_input_buffers(f1, rs, 8, staging=staging)
    assert ib.step_inputs_uploaded == 8
    _assert_all_buffers_equal(f1, 8)

    # 7. Upload exception leaves key cleared (never stale)
    orig = ib._upload_step_inputs
    monkeypatch.setattr(
        ib,
        "_upload_step_inputs",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        ib.fill_input_buffers(_fop([3], [8], [False]), rs, 8, staging=staging)
    assert ib._last_step_inputs_key is None
    monkeypatch.setattr(ib, "_upload_step_inputs", orig)
