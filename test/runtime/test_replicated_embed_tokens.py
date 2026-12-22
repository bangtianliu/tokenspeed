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

"""CPU tests for --replicate-embed-tokens bit-exactness and DFlash wiring."""

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig, Qwen3Config

from tokenspeed.runtime.configs.device_config import DeviceConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.loader import (
    LoadConfig,
    LoadFormat,
    ShardedStateLoader,
)
from tokenspeed.runtime.models.dflash import DFlashDraftModel
from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs


def _load_weight(layer: VocabParallelEmbedding, full_weight: torch.Tensor) -> None:
    layer.weight_loader(layer.weight, full_weight)


def test_replicated_embedding_matches_sharded_sum_bitwise_across_all_shards_and_padding():
    """Replicated VocabParallelEmbedding (tp_size=1) matches the FP32 sum of
    8-way sharded lookups bit-for-bit across every shard boundary, padding/OOB
    token ids, and -0.0 BF16 weight entries."""
    tp_size = 8
    vocab_size = 1024  # 128 tokens per shard
    shard_size = vocab_size // tp_size
    hidden = 32

    gen = torch.Generator().manual_seed(42)
    full_weight = torch.randn((vocab_size, hidden), generator=gen, dtype=torch.bfloat16)
    # Plant -0.0 entries across several shards to verify canonicalization to +0.0.
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16)
    for r in range(tp_size):
        full_weight[r * shard_size, 0] = neg_zero
        full_weight[(r + 1) * shard_size - 1, -1] = neg_zero

    replicated = VocabParallelEmbedding(
        vocab_size,
        hidden,
        params_dtype=torch.bfloat16,
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
        replicated_for_tp=True,
    )
    _load_weight(replicated, full_weight)

    sharded = []
    for r in range(tp_size):
        layer = VocabParallelEmbedding(
            vocab_size,
            hidden,
            params_dtype=torch.bfloat16,
            tp_rank=r,
            tp_size=tp_size,
            tp_group=tuple(range(tp_size)),
        )
        _load_weight(layer, full_weight)
        sharded.append(layer)

    # First id, middle id, and last id of every shard, plus negative and >= vocab padding ids.
    token_ids = []
    for r in range(tp_size):
        token_ids.extend(
            [r * shard_size, r * shard_size + 57, (r + 1) * shard_size - 1]
        )
    token_ids.extend([-1, -7, vocab_size, vocab_size + 19])
    ids = torch.tensor(token_ids, dtype=torch.int64)

    got = replicated(ids, reduce_results=True)
    # Sum shard partials in FP32 and round once to BF16 (matching Iris all-reduce).
    partials = [layer._partial_lookup(ids) for layer in sharded]
    expected = sum(p.float() for p in partials).to(torch.bfloat16)

    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    # Confirm padding rows are all +0.0 (0x0000).
    assert (got[-4:].view(torch.int16) == 0).all()


def _draft_model(model_cls, mapping):
    config = PretrainedConfig(
        hidden_size=16,
        num_hidden_layers=0,
        vocab_size=1024,
        rms_norm_eps=1e-6,
        decode_monokernel=False,
        dflash_config={
            "target_layer_ids": [1],
            "block_size": 8,
            "mask_token_id": 2,
            "selector_rank": 16,
            "selector_top_k": 16,
        },
    )
    return model_cls(config, mapping)


def _forward(model, mode, embeds):
    rows = 0 if embeds is None else embeds.shape[0]
    bs = int(rows > 0)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, bs, 8),
    )
    return model(
        ctx=ctx,
        input_ids=torch.arange(rows),
        positions=torch.arange(rows),
        input_embeds=embeds,
        input_embeds_reduced=embeds is not None,
    ).hidden_states


@pytest.mark.parametrize("model_cls", [DFlashDraftModel, DFlash2DraftModel])
def test_idle_and_replicated_forward(model_cls):
    model = _draft_model(model_cls, Mapping(rank=3, world_size=8, attn_tp_size=8))
    # The runtime's norm kernel requires a GPU.
    model.norm = torch.nn.RMSNorm(16)
    assert _forward(model, ForwardMode.IDLE, None).shape == (0, 16)
    x = torch.arange(8 * 16, dtype=model.fc.weight.dtype).reshape(8, 16)
    # With no decoder layers the only operation is the final norm. A second
    # TP reduction here would need the process group and change the input.
    assert torch.equal(_forward(model, ForwardMode.DECODE, x), model.norm(x))


def _drafter(model, server_args):
    # ModelRunner normally loads the checkpoint on an accelerator. Supply
    # the tiny CPU draft directly, retaining real mapping and input buffers.
    runner = ModelRunner.__new__(ModelRunner)
    runner.model = model
    runner.device = "cpu"
    runner.mapping = model.mapping
    server_args.speculative_draft_model_path = server_args.model
    runner.server_args = server_args
    backend = CacheGroupRouter(
        leaf_factory=None,
        is_draft=True,
        spec_num_tokens=8,
        device="cpu",
        consumed_group_ids=(),
    )
    pool = make_mha_pool_for_groups(
        (CacheGroupSpec("kv", "full_history", 16, 1, replayable=False),), device="cpu"
    )
    return DFlash(
        spec_num_tokens=8,
        spec_num_steps=7,
        draft_model_runner=runner,
        attn_backend=backend,
        token_to_kv_pool=pool,
        input_buffers=InputBuffers(
            max_bs=1, max_num_tokens=8, state_write_padding_pool_index=2, device="cpu"
        ),
    )


@pytest.mark.parametrize("replicated", [False, True])
def test_tp8_nonleader_embedding(server_args, replicated):
    mapping = Mapping(rank=3, world_size=8, attn_tp_size=8)
    draft = _drafter(_draft_model(DFlash2DraftModel, mapping), server_args)
    embed = VocabParallelEmbedding(
        1024,
        16,
        params_dtype=torch.bfloat16,
        tp_rank=0,
        tp_size=1,
        tp_group=(3,),
        replicated_for_tp=replicated,
    )
    embed.weight_loader(embed.weight, torch.ones((1024, 16), dtype=torch.bfloat16))
    draft.embed_tokens = embed
    draft._first_layer_input = draft._first_layer_input_mode()
    assert draft._first_layer_input == ("replicated" if replicated else "first_rank")
    ids = torch.tensor([0, 1023])
    expected = torch.full((2, 16), float(replicated), dtype=torch.bfloat16)
    assert torch.equal(draft._first_layer_embeds(ids), expected)


def test_dense_tp1_keeps_remote_rows(server_args):
    draft = _drafter(
        _draft_model(DFlashDraftModel, Mapping(rank=0, world_size=1)), server_args
    )
    ids = torch.tensor([0, 999])
    weight = torch.arange(1024 * 16, dtype=torch.float32).reshape(1024, 16)
    shards = [
        VocabParallelEmbedding(
            1024, 16, params_dtype=weight.dtype, tp_rank=r, tp_size=2, tp_group=(0, 1)
        )
        for r in range(2)
    ]
    for layer in shards:
        layer.weight_loader(layer.weight, weight)
    draft.embed_tokens = shards[0]
    draft._first_layer_input = draft._first_layer_input_mode()
    remote = shards[1](ids, reduce_results=False)
    # Only the process group is absent. Both partial lookups are real.
    with patch(
        "tokenspeed.runtime.layers.vocab_parallel_embedding.all_reduce",
        new=lambda local, group: local + remote,
    ):
        assert torch.equal(draft._first_layer_embeds(ids), weight[ids])


@pytest.fixture
def server_args(tmp_path):
    config = Qwen3Config(
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        architectures=["Qwen3ForCausalLM"],
    )
    config.save_pretrained(tmp_path)
    with patch(
        "tokenspeed.runtime.utils.server_args.get_amdgpu_memory_capacity",
        return_value=None,
    ), patch(
        "tokenspeed.runtime.utils.server_args.get_nvgpu_memory_capacity",
        return_value=None,
    ):
        args = ServerArgs(
            model=str(tmp_path),
            device="cpu",
            dtype="bfloat16",
            trust_remote_code=False,
            max_model_len=256,
            world_size=1,
            max_num_seqs=2,
            chunked_prefill_size=128,
            enforce_eager=True,
            disable_prefill_graph=True,
            replicate_embed_tokens=True,
        )
    args.mapping.rank = 0
    return args


@pytest.mark.parametrize("rows", [128, 1024])
def test_sharded_state_needs_the_whole_embedding(tmp_path, server_args, rows):
    """Load real rank checkpoints and require every embedding row."""
    args = server_args
    model_config = ModelConfig(
        model_path=args.model,
        trust_remote_code=False,
        model_override_args="{}",
        server_args=args,
        dtype=args.dtype,
        context_length=args.max_model_len,
    )
    weight = torch.ones((rows, 64), dtype=torch.bfloat16)
    weight[0, 0] = -0.0
    save_file(
        {
            "model.embed_tokens.weight": weight,
            "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros((1024, 64), dtype=torch.bfloat16),
        },
        str(tmp_path / "model-rank-0-part-0.safetensors"),
    )
    loader = ShardedStateLoader(LoadConfig(load_format=LoadFormat.SHARDED_STATE))
    # The runtime device configuration admits accelerators only.
    device = DeviceConfig("cuda")
    device.device = torch.device("cpu")
    with patch.dict(
        global_server_args_dict, replicate_embed_tokens=args.replicate_embed_tokens
    ):
        if rows < 1024:
            with pytest.raises(
                ValueError, match="replicate-embed-tokens requires at least 1024"
            ):
                loader.load_model(model_config=model_config, device_config=device)
        else:
            model = loader.load_model(model_config=model_config, device_config=device)
            got = model.get_input_embeddings(torch.tensor([0, 1023]))
            assert torch.equal(
                got.view(torch.int16), (weight[[0, 1023]] + 0.0).view(torch.int16)
            )


def test_tied_target_refuses_replication():
    from tokenspeed.runtime.models.base.transformer_model import BaseTransformerModel

    config = PretrainedConfig(
        vocab_size=1024,
        hidden_size=16,
        num_hidden_layers=0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    with patch.dict(global_server_args_dict, replicate_embed_tokens=True):
        with pytest.raises(ValueError, match="tied word embeddings"):
            BaseTransformerModel(config, Mapping(rank=3, world_size=8, attn_tp_size=8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires gfx950")
def test_packed_idle_forward_and_replication_guard(server_args):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("DFlash2 draft monokernels require gfx950")

    from test.runtime.test_muse_spark_dflash2_monokernel_seam import _packed_draft

    model = _packed_draft()
    idle = torch.empty(0, device="cuda", dtype=torch.int64)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=0,
        num_extends=0,
        input_num_tokens=0,
        forward_mode=ForwardMode.IDLE,
        output_layout=ForwardOutputLayout(0, 0, 0, 8),
    )
    output = model(ctx=ctx, input_ids=idle, positions=idle, input_embeds=None)
    assert output.hidden_states.shape == (0, model.config.hidden_size)

    draft = _drafter(_draft_model(DFlash2DraftModel, model.mapping), server_args)
    draft.model = model
    draft.embed_tokens = VocabParallelEmbedding(
        1024,
        model.config.hidden_size,
        tp_rank=0,
        tp_size=1,
        tp_group=(model.mapping.rank,),
        replicated_for_tp=True,
    )
    with pytest.raises(ValueError, match="packed DFlash2 draft monokernels"):
        draft._first_layer_input_mode()
