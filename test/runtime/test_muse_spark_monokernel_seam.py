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

"""The Muse Spark decode monokernel seam: which forwards take the kernels,
and which models the kernels serve. CPU only."""

from __future__ import annotations

import os
import re
import sys

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.muse_spark_config import (  # noqa: E402
    MuseSparkConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention  # noqa: E402
from tokenspeed.runtime.models import muse_spark, muse_spark_monokernel  # noqa: E402
from tokenspeed.runtime.models.muse_spark_monokernel import (  # noqa: E402
    CHAIN_ROWS,
    HIDDEN,
    MAX_ROWS,
    NO_WHOLE_ROWS,
    NOT_ONE_GROUP,
    OTHER_CONSTANTS,
    OTHER_KV,
    OTHER_SHAPES,
    SCALED_KV,
    CompiledLaunches,
    MuseSparkMonokernelState,
    enable_decode_monokernels,
    hands_whole_rows,
    kv_reasons,
    launch_residual,
    launch_rows,
    layer_features,
    model_reasons,
    projection_hand_off,
    reserve_monokernel_heap,
    row_lengths,
    takes_monokernels,
    tree_verify_mask,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402


def _ctx(mode: ForwardMode, bs: int, rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=bs if mode.is_extend() else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
    )


def test_decode_steps_of_up_to_two_requests_take_the_kernels() -> None:
    """A launch computes the rows of one or two requests: a decode token
    each, or a speculative verify's tokens each, 16 rows at most. Prefill,
    more requests and wider verifies keep the regular path."""

    def takes(rows: int, mode: ForwardMode, bs: int) -> bool:
        return takes_monokernels(rows, _ctx(mode, bs, rows), MAX_ROWS)

    assert takes(1, ForwardMode.DECODE, 1)
    assert takes(4, ForwardMode.DECODE, 1)
    assert takes(8, ForwardMode.DECODE, 1)
    # Two requests: two decode rows, or two 8-token verifies.
    assert takes(2, ForwardMode.DECODE, 2)
    assert takes(MAX_ROWS, ForwardMode.DECODE, 2)
    assert not takes(MAX_ROWS + 2, ForwardMode.DECODE, 2)
    assert not takes(3, ForwardMode.DECODE, 3)
    # One request's chain is at most CHAIN_ROWS: 16 rows of one request don't.
    assert not takes(MAX_ROWS, ForwardMode.DECODE, 1)
    assert not takes(1, ForwardMode.EXTEND, 1)
    assert not takes(1, ForwardMode.IDLE, 1)


def test_a_kernel_of_one_requests_rows_leaves_two_verifies_to_the_regular_path() -> (
    None
):
    """Layers packed for launches of one request's rows (a kernel that
    serves up to 8) take one 8-token verify or two decode tokens, while two
    8-token verifies (16 rows) keep the regular path."""

    def takes(rows: int, bs: int) -> bool:
        return takes_monokernels(rows, _ctx(ForwardMode.DECODE, bs, rows), CHAIN_ROWS)

    assert takes(CHAIN_ROWS, 1)
    assert takes(2, 2)
    assert not takes(2 * CHAIN_ROWS, 2)


def test_the_row_bound_is_the_server_args_where_the_kernels_serve_it(
    monkeypatch,
) -> None:
    """--decode-monokernel-max-rows is the rows the layers pack for: one
    request's or two requests' rows, refused where the layer kernel here
    does not serve that many (the kernels' rows traits; this test stands in
    for the GPU's)."""
    monkeypatch.setattr(
        muse_spark_monokernel,
        "muse_spark_layer_rows_supported",
        lambda rows: rows <= 16,
    )
    assert launch_rows(CHAIN_ROWS) == CHAIN_ROWS
    assert launch_rows(MAX_ROWS) == MAX_ROWS
    with pytest.raises(ValueError, match="8 or 16"):
        launch_rows(12)
    monkeypatch.setattr(
        muse_spark_monokernel,
        "muse_spark_layer_rows_supported",
        lambda rows: rows <= 8,
    )
    assert launch_rows(CHAIN_ROWS) == CHAIN_ROWS
    with pytest.raises(ValueError, match="does not serve"):
        launch_rows(MAX_ROWS)


def test_a_bound_of_one_requests_rows_keeps_two_verifies_regular_on_every_layer(
    monkeypatch,
) -> None:
    """Layers packed under --decode-monokernel-max-rows 8 launch one
    request's 8-token verify and two requests' decode steps, and a forward
    of two requests' verifies (16 rows, C2) keeps the regular path on every
    layer: the existing more-rows-than-packed case, no other branch."""
    monkeypatch.setattr(
        muse_spark_monokernel,
        "muse_spark_layer_rows_supported",
        lambda rows: rows <= 16,
    )
    bound = launch_rows(CHAIN_ROWS)
    layers = {i: _fused(frozenset(), max_rows=bound) for i in range(1, 61)}
    for fused in layers.values():
        assert fused.max_rows == CHAIN_ROWS
        assert takes_monokernels(8, _ctx(ForwardMode.DECODE, 1, 8), fused.max_rows)
        assert takes_monokernels(2, _ctx(ForwardMode.DECODE, 2, 2), fused.max_rows)
        assert not takes_monokernels(
            2 * CHAIN_ROWS, _ctx(ForwardMode.DECODE, 2, 2 * CHAIN_ROWS), fused.max_rows
        )


def test_each_request_split_of_the_same_rows_compiles_ahead_once() -> None:
    # 2 rows are two decode requests (chain 1) or one 2-token verify (chain 2),
    # 8 rows one 8-token verify or two 4-token ones: different binaries, each
    # compiled on every rank before its first launch, and only then.
    compiled = CompiledLaunches()
    for rows, chain in ((2, 1), (2, 2), (8, 8), (8, 4)):
        assert compiled.first(5, rows, chain, False, False)
    for rows, chain in ((2, 1), (2, 2), (8, 8), (8, 4)):
        assert not compiled.first(5, rows, chain, False, False)
    assert compiled.first(5, 2, 1, True, False)
    assert compiled.first(6, 2, 1, False, False)


def test_a_launch_that_stores_a_tap_compiles_ahead_once() -> None:
    # Storing a draft's tap is a compile-time argument of the kernel (TAP):
    # the same layer and rows with and without a tap are two binaries, so the
    # tapped one compiles on every rank before its first launch too.
    compiled = CompiledLaunches()
    assert compiled.first(60, 8, 8, False, False)
    assert compiled.first(60, 8, 8, False, True)
    assert not compiled.first(60, 8, 8, False, True)


def test_launches_between_fused_layers_hand_the_projection_on() -> None:
    """Past one row a launch whose next layer is fused writes that layer's
    q | k | v projection into the copy the next launch reads, and a launch
    after a fused layer reads its own there: layers 1 and 60 border the
    regular layers 0 and 61. One row keeps every projection in its launch."""
    fused = set(range(1, 61))
    proj = torch.arange(2 * 8 * 4, dtype=torch.int32).view(2, 8, 4)
    first_in, first_out = projection_hand_off(1, 8, fused, proj)
    assert first_in is None and first_out.data_ptr() == proj[0].data_ptr()
    mid_in, mid_out = projection_hand_off(2, 8, fused, proj)
    assert mid_in.data_ptr() == proj[0].data_ptr()
    assert mid_out.data_ptr() == proj[1].data_ptr()
    last_in, last_out = projection_hand_off(60, 8, fused, proj)
    assert last_in.data_ptr() == proj[0].data_ptr() and last_out is None
    # Every launch reads the copy the launch before it wrote.
    for i in range(2, 61):
        assert projection_hand_off(i, 8, fused, proj)[0].data_ptr() == (
            projection_hand_off(i - 1, 8, fused, proj)[1].data_ptr()
        )
    assert projection_hand_off(30, 1, fused, proj) == (None, None)


def test_a_launch_hands_whole_rows_where_the_model_reads_them() -> None:
    """Between two launches the residual stays owned columns; a launch
    gathers whole rows before a regular layer, and before a layer that a
    draft taps unless the launches store the taps themselves."""
    served = set(range(1, 61))
    assert not hands_whole_rows(5, served, frozenset(), False)
    assert hands_whole_rows(60, served, frozenset(), False)
    # A tapped layer whose taps the model captures (the launches store none,
    # for example because another tapped layer follows layer 0).
    assert hands_whole_rows(5, served, frozenset({1, 6}), False)
    assert not hands_whole_rows(5, served, frozenset({1, 6}), True)


def test_a_launch_reads_the_residual_in_its_kernels_form() -> None:
    """A whole_residual kernel reads whole rows, from a regular layer or a
    launch alike; another reads its owned columns: the previous launch's,
    or its slice of a regular layer's whole rows."""
    rows = torch.arange(3 * 16, dtype=torch.float32).view(3, 16)
    carried = torch.full((3, 4), -1.0)
    assert launch_residual(rows, 2, 4, None, True) is rows
    assert launch_residual(rows, 2, 4, carried, True) is rows
    assert launch_residual(rows, 2, 4, carried, False) is carried
    assert torch.equal(launch_residual(rows, 2, 4, None, False), rows[:, 8:12])


def test_the_served_drafts_taps_are_stored_by_the_launches() -> None:
    """Muse Spark's DFlash2 draft names target layer outputs 1, 16, 30, 44
    and 59; the target captures the residual entering the next layer, so it
    taps layers 2, 17, 31, 45 and 60. Each follows a launching layer, so the
    launches store all five taps (one slot each, in layer order) and the
    launches before them keep the owned-columns hand-off."""
    fused = {i: _fused(_GFX950_FEATURES) for i in range(1, 61)}
    taps = [2, 17, 31, 45, 60]
    slots = MuseSparkMonokernelState.store_tap_slots(fused, taps)
    assert slots == {2: 0, 17: 1, 31: 2, 45: 3, 60: 4}
    served, tapped = set(fused), frozenset(taps)
    for before in (1, 16, 30, 44, 59):
        assert not hands_whole_rows(before, served, tapped, True)
    # Layer 60's output enters regular layer 61: whole rows either way.
    assert hands_whole_rows(60, served, tapped, True)


def test_a_tap_after_a_regular_layer_leaves_every_tap_to_the_capture() -> None:
    """Layer 1's entering residual comes from regular layer 0, which no launch
    stores: then the model's regular capture serves every tap, and the
    launches before the other tapped layers gather whole rows for it."""
    fused = {i: _fused(_GFX950_FEATURES) for i in range(1, 61)}
    taps = [1, 17, 31]
    assert MuseSparkMonokernelState.store_tap_slots(fused, taps) == {}
    assert hands_whole_rows(16, set(fused), frozenset(taps), False)


def test_a_verify_step_gives_each_row_its_token_length() -> None:
    """Verify metadata holds each request's length after the step; row t of
    a request's rows is its token at position seq - chain + t."""
    offsets = torch.arange(1 - MAX_ROWS, 1, dtype=torch.int32)
    seq_lens = torch.tensor([100, 7], dtype=torch.int32)
    assert row_lengths(seq_lens, offsets, 1, 8).tolist() == list(range(93, 101))
    # Two requests: each request's rows end at its own length.
    assert row_lengths(seq_lens, offsets, 2, 3).tolist() == [98, 99, 100, 5, 6, 7]
    # One decode row a request reads the metadata as is.
    assert row_lengths(seq_lens, offsets, 2, 1).tolist() == [100, 7]


class _TreeInputs:
    """The attention leaf's bound tree (``TreeVerifyInputs``'s fields)."""

    def __init__(self, num_nodes: int, max_bs: int = 2) -> None:
        self.num_nodes = num_nodes
        chain = [(1 << (i + 1)) - 1 for i in range(num_nodes)]
        self.mask = torch.tensor(chain * max_bs, dtype=torch.int64)


def test_a_tree_verify_step_launches_with_ancestor_masks() -> None:
    """With a token tree bound (DFlash2 under TOKENSPEED_DFLASH_TREE=1), a
    launch whose requests are the tree's nodes takes their ancestor masks;
    chained rows (no tree, a decode row, other widths) take none."""
    tree = _TreeInputs(8)
    assert torch.equal(tree_verify_mask(tree, 8, 16), tree.mask[:16])
    assert tree_verify_mask(tree, 8, 8).shape == (8,)
    assert tree_verify_mask(None, 8, 8) is None
    assert tree_verify_mask(tree, 1, 2) is None
    assert tree_verify_mask(tree, 4, 8) is None


def test_a_tree_verify_step_gives_each_row_its_position() -> None:
    """A tree row sits at vc + depth (``TreeSpec.load_step``'s positions): its
    length is its position plus one, once a step."""
    state = MuseSparkMonokernelState.__new__(MuseSparkMonokernelState)
    state.seq_lens = {}
    positions = torch.tensor([92, 93, 93, 94, 94, 94, 95, 95], dtype=torch.int64)
    lengths = state.tree_row_lengths(positions, 8)
    assert lengths.dtype == torch.int32
    assert lengths.tolist() == [93, 94, 94, 95, 95, 95, 96, 96]
    assert state.tree_row_lengths(positions, 8) is lengths


def _text_config(**overrides) -> dict:
    """Muse Spark Open's decoder (four of its 62 layers)."""
    layer_types = ["sliding_attention", "full_attention"] * 2
    config = {
        "vocab_size": 202048,
        "hidden_size": 8192,
        "head_dim": 64,
        "num_attention_heads": 128,
        "num_key_value_heads": 16,
        "num_hidden_layers": len(layer_types),
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": 5.4730064863875,
        "output_multiplier": 0.17677669529663687,
        "residual_gate_temperature": 0.3,
        "sliding_window": 2048,
        "layer_types": layer_types,
        "layer_rope_theta": [
            0.0 if t == "full_attention" else 500000.0 for t in layer_types
        ],
        "mlp_layer_types": ["sparse"] * len(layer_types),
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "moe_hidden_size": 4096,
        "moe_intermediate_size": 4096,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "num_shared_experts": 0,
        "routed_scaling_factor": 1.0,
    }
    config.update(overrides)
    return config


def _config(**overrides) -> MuseSparkConfig:
    return MuseSparkConfig(
        text_config=_text_config(**overrides),
        vision_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "layer_types": ["full_attention"],
            "layer_norm_eps": 1e-5,
            "merge_size": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
            "max_position_embeddings": 4,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
            "hidden_act": "gelu",
        },
        audio_config={},
        image_token_id=200,
        video_token_id=201,
        audio_token_id=202,
        out_hidden_size=128,
        projector_hidden_size=64,
        projector_hidden_act="gelu",
    )


def _mapping(moe_tp: int, moe_ep: int, tp: int = 8) -> Mapping:
    return Mapping(
        rank=0,
        world_size=tp,
        attn_tp_size=tp,
        attn_dp_size=1,
        dense_tp_size=tp,
        dense_dp_size=1,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=tp,
        linear_attn_tp_size=tp,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=tp,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


@pytest.mark.parametrize("tp", [8, 4])
def test_muse_spark_open_at_tp_ep1_has_monokernels(tp) -> None:
    """MoE TP / EP1 over the attention group is served at TP8 (gfx950) and
    TP4 (gfx1250); which group sizes a platform's kernel serves is the kernel
    boundary's to refuse."""
    assert model_reasons(_config(), _mapping(tp, 1, tp)) == []


@pytest.mark.parametrize("moe_tp, moe_ep", [(1, 8), (4, 2), (2, 4)])
def test_other_moe_splits_keep_the_regular_path(moe_tp, moe_ep) -> None:
    """Only MoE TP / EP1 over the attention group is served: on a TP1 / EP8
    server a rank holds whole experts, not the slice of every expert that the
    kernel reads."""
    assert model_reasons(_config(), _mapping(moe_tp, moe_ep)) == [NOT_ONE_GROUP]


# The optional operands each platform's layer kernel registers.
_GFX950_FEATURES = frozenset(
    {"whole_rows", "draft_tap", "projection_hand_off", "warm_next"}
)
_GFX1250_FEATURES = frozenset({"whole_rows", "whole_residual", "projection_hand_off"})


def _fused(
    features: frozenset[str], scratch_pairs: int = 4096, max_rows: int = MAX_ROWS
):
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import FusedDecodeLayer

    return FusedDecodeLayer(
        decode=None,
        weights=None,
        scratch_pairs=scratch_pairs,
        late_weights=None,
        features=features,
        max_rows=max_rows,
        proj_words=2560,
    )


def test_the_launches_store_the_taps_only_where_the_kernel_does() -> None:
    """A kernel without the draft tap (gfx1250) leaves every tap to the
    regular capture, which reads the whole rows the launch before each
    tapped layer stores."""
    fused = {i: _fused(_GFX950_FEATURES) for i in range(1, 61)}
    taps = [2, 31, 58]
    assert MuseSparkMonokernelState.store_tap_slots(fused, taps) == {
        2: 0,
        31: 1,
        58: 2,
    }
    fused = {i: _fused(_GFX1250_FEATURES) for i in range(1, 61)}
    assert MuseSparkMonokernelState.store_tap_slots(fused, taps) == {}
    assert layer_features(fused) == _GFX1250_FEATURES
    # The owned-columns rule (a whole_residual kernel hands whole rows
    # everywhere, see launch_residual): owned columns between two launches;
    # whole rows before tapped layer 31 and before the regular layer 61.
    assert not hands_whole_rows(29, fused, frozenset(taps), store_taps=False)
    assert hands_whole_rows(30, fused, frozenset(taps), store_taps=False)
    assert hands_whole_rows(60, fused, frozenset(taps), store_taps=False)


@pytest.mark.parametrize("features", [_GFX1250_FEATURES, frozenset()])
def test_a_layer_kernel_must_hand_whole_rows_to_the_regular_layer(
    monkeypatch, features
) -> None:
    """The regular last layer (BF16 experts, which this kernel does not
    take) reads the whole residual rows of the last launch: a layer kernel
    that cannot store them fails startup, naming the layers; one that can is
    served (TP4)."""
    from tokenspeed_kernel.ops.communication import _iris

    from tokenspeed.runtime.models import muse_spark_monokernel

    model = torch.nn.Module()
    model.config = _config()
    model.mapping = _mapping(4, 1, 4)
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(4))

    def prepare(model, index):
        if index in (0, len(model.layers) - 1):
            return [muse_spark_monokernel.BF16_EXPERTS_UNSERVED]
        return _fused(features)

    monkeypatch.setattr(muse_spark_monokernel, "prepare_layer", prepare)
    monkeypatch.setattr(_iris, "_reserved", {})
    if "whole_rows" not in features:
        with pytest.raises(
            ValueError, match=re.escape(f"{NO_WHOLE_ROWS}: layers 1, 2")
        ):
            enable_decode_monokernels(model)
        return
    enable_decode_monokernels(model)
    assert [layer.fused is not None for layer in model.layers] == [
        False,
        True,
        True,
        False,
    ]
    assert "muse_spark_monokernel" in _iris._reserved


class _UnpackedLayer(torch.nn.Module):
    """What enable_decode_monokernels touches of a monokernel decoder layer:
    its launch."""

    def __init__(self) -> None:
        super().__init__()
        self.fused = None


def test_a_model_the_kernels_cannot_pack_fails_startup() -> None:
    """--decode-monokernel never serves a layer without its kernel: on a
    split the kernels do not serve, loading fails and names every layer
    with the reason (docs/design/monokernel.md)."""
    model = torch.nn.Module()
    model.config = _config()
    model.mapping = _mapping(4, 2)
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(4))
    with pytest.raises(
        ValueError, match=re.escape(f"{NOT_ONE_GROUP}: layers 0, 1, 2, 3")
    ):
        enable_decode_monokernels(model)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="the stuck-poll record is a gfx950 kernel's",
)
@pytest.mark.parametrize(
    "taps, stored",
    [([], 0), ([2, 31, 58], 3), ([1, 31], 0)],
    ids=["no-draft", "launches-store-taps", "a-tap-after-layer-0"],
)
@pytest.mark.parametrize("max_rows", [CHAIN_ROWS, MAX_ROWS])
def test_the_state_allocates_what_it_reserved_on_the_iris_heap(
    monkeypatch, taps, stored, max_rows
) -> None:
    """The model reserves its state's Iris heap buffers before the heap
    exists, and the heap is created with only those bytes on top of the
    communication buffers: what the state allocates once it exists is
    exactly what was reserved, with and without the draft's taps. The taps
    are each rank's own (no peer writes or reads them), so they stay off the
    heap."""
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import FusedDecodeLayer

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(62))
    # Sliding and full layers' plans differ in size; the largest serves all.
    for index in range(1, 61):
        model.layers[index].fused = FusedDecodeLayer(
            decode=None,
            weights=None,
            scratch_pairs=4096 + index,
            late_weights=None,
            features=_GFX950_FEATURES,
            max_rows=max_rows,
            proj_words=2560,
        )
    model.layers_to_capture = taps
    monkeypatch.setattr(_iris, "_reserved", {})
    reserve_monokernel_heap(model)
    reserved = _iris._reserved["muse_spark_monokernel"]

    # A heap that records each allocation at the Torch allocator's alignment.
    allocated: list[int] = []

    class Heap:
        def zeros(self, shape, dtype):
            allocated.append(_iris.allocation_bytes(tuple(shape), dtype))
            return torch.zeros(shape, dtype=dtype, device="cuda")

    class Group:
        def __init__(self, ctx, group=None, rank=0, device=None):
            self.bases = torch.zeros(8, dtype=torch.int64)

        def finish_prepare(self) -> None:
            pass

    monkeypatch.setattr(_iris, "existing_context", Heap)
    monkeypatch.setattr(_iris, "IrisGroup", Group)
    monkeypatch.setitem(global_server_args_dict, "monokernel_stuck_record_dir", None)
    fused = {i: layer.fused for i, layer in enumerate(model.layers) if layer.fused}
    state = MuseSparkMonokernelState(fused, None, None, 0, taps)
    assert state.max_rows == max_rows
    assert state.scratch.numel() == 4096 + 60
    assert len(state.tap_slots) == stored
    assert sum(allocated) == reserved
    assert allocated == [_iris.allocation_bytes((4096 + 60,), torch.int64)]
    # The projection hand-off buffers take the kernel's own row layout.
    assert state.proj.shape == (2, MAX_ROWS, 2560)
    if stored:
        assert state.taps.shape == (MAX_ROWS, stored, HIDDEN)
        assert state.taps.device.type == "cuda"
    else:
        assert state.taps is None


def test_an_fp8_kv_cache_takes_the_kernels(monkeypatch) -> None:
    """The kernels read and write the regular path's unit-scale FP8 e4m3."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "fp8_e4m3")
    assert model_reasons(_config(), _mapping(8, 1)) == []


def test_an_mxfp8_kv_cache_keeps_the_regular_path(monkeypatch) -> None:
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "mxfp8")
    assert model_reasons(_config(), _mapping(8, 1)) == [OTHER_KV]


def _attention() -> PagedAttention:
    """One Muse Spark rank's attention: 16 q heads, 2 KV heads of 64."""
    return PagedAttention(16, 64, 0.125, 2, 1, rotary_emb=None, qk_norm=None)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "auto"])
def test_a_layer_with_fp8_kv_scales_keeps_the_regular_path_on_an_fp8_cache(
    monkeypatch, kv_cache_dtype
) -> None:
    """A checkpoint's k_scale applies to an FP8 cache, and the kernels apply
    none; a BF16 cache ignores the scales."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", kv_cache_dtype)
    attention = _attention()
    assert kv_reasons(attention) == []
    attention.load_kv_cache_scale("model.layers.1.self_attn.k_scale", torch.tensor(2.0))
    want = [SCALED_KV] if kv_cache_dtype == "fp8_e4m3" else []
    assert kv_reasons(attention) == want


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"output_multiplier": 0.125}, OTHER_CONSTANTS),
        ({"qk_scale_factor": 4.0}, OTHER_CONSTANTS),
        ({"num_local_experts": 128}, OTHER_SHAPES),
        ({"moe_hidden_size": 2048}, OTHER_SHAPES),
    ],
)
def test_other_baked_in_values_keep_the_regular_path(override, reason) -> None:
    """The kernel bakes Muse Spark Open's dimensions and constants in: a
    checkpoint with other values has no monokernel."""
    assert model_reasons(_config(**override), _mapping(8, 1)) == [reason]


def _fp8_projection(enabled: bool) -> muse_spark._DenseFp8Weight:
    """A QKV projection's FP8 copy (--dense-fp8-small-m qkv). Preparing runs the FP8 GEMM, so on the host a placeholder
    copy stands in for the converted weight: the launches only ask the
    window predicate."""
    fp8 = muse_spark._DenseFp8Weight(
        "qkv_proj",
        enabled,
        muse_spark._DENSE_FP8_QKV_MIN_ROWS,
        muse_spark._DENSE_FP8_MAX_ROWS,
    )
    if enabled:
        fp8.weight = torch.empty(0, dtype=torch.float8_e4m3fn)
        fp8.scale = torch.empty(0)
    return fp8


def test_no_launch_has_rows_that_the_dense_fp8_projections_take() -> None:
    """The launches run every dense projection in BF16, so they must never
    take the rows that the regular layer projects in FP8: every decode or
    verify step that takes the kernels (at most 2 requests of at most 8
    rows) is below the FP8 window, which starts at 33 rows, the start the
    load-time refusal compares against."""
    assert muse_spark.MONOKERNEL_MAX_ROWS < muse_spark._DENSE_FP8_QKV_MIN_ROWS
    fp8 = _fp8_projection(True)
    assert fp8.applies(33) and not fp8.applies(32)
    for bs in range(1, 5):
        for rows in range(bs, 300, bs):
            ctx = _ctx(ForwardMode.DECODE, bs, rows)
            assert not (takes_monokernels(rows, ctx, MAX_ROWS) and fp8.applies(rows)), (
                bs,
                rows,
            )


def test_a_launch_refuses_an_fp8_copy_of_its_input_rows() -> None:
    """A launch projects in BF16: an FP8 copy of its input rows handed to it
    fails the step instead of being dropped. The refusal comes before the
    launch reads any packed state."""
    layer = muse_spark.MuseSparkMonokernelDecoderLayer.__new__(
        muse_spark.MuseSparkMonokernelDecoderLayer
    )
    torch.nn.Module.__init__(layer)
    layer.layer_id = 1
    rows = torch.zeros(1, HIDDEN)
    with pytest.raises(RuntimeError, match="layer 1 got an FP8 copy"):
        layer._decode(
            1,
            positions=torch.zeros(1, dtype=torch.int64),
            hidden_states=rows,
            ctx=None,
            attention_input=rows.to(torch.bfloat16),
            attention_input_fp8=(rows.to(torch.float8_e4m3fn), torch.ones(1)),
            next_input_layernorm=None,
            owned_global_rows=None,
        )
