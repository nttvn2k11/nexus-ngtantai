r"""Regression tests verifying hardening fixes across model, inference, training, and tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from evaluation.long_context import evaluate_repository_analysis
from evaluation.perplexity import evaluate_perplexity
from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from inference.kv_cache import KVQuantizedCache, PagedKVCache
from inference.lookahead import LookaheadConfig, LookaheadDecoder, LookaheadUnsupported
from inference.quantization import Int4Linear, Int8WeightLinear
from inference.speculative import SpeculativeConfig, SpeculativeDecoder
from model.attention import AttentionBlock, LensAttention, MultiHeadLatentAttention
from model.config import (
    AttentionConfig,
    CEDConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
    TrainingConfig,
    nexusConfig,
)
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer
from model.loading import _nexus_moe_load_plan, load_hf_nexus_moe_safetensors
from model.moe.moe import MoEMLP
from model.mtp import MultiTokenPredictionHead
from model.multimodal import ImageConfig, MultimodalConfig, MultimodalEncoder
from model.multimodal.encoder import _placeholder_widths
from model.normalization import RMSNormOffset
from model.sampling import _sample_from_probabilities, sample_next_token_tensor
from model.sparse import (
    BlockIndexer,
    block_sparse_attention,
    dense_causal_reference,
    indexer_objective,
)
from model.ssm import StateSpaceBlock
from tools.attention_lens_gguf import render_prompt
from tools.benchmark_engine import _parse_args, run_benchmark
from tools.kv_cache_eval import memory_table
from tools.port_hf_checkpoint import _split_fused_qkv, build_config
from tools.surgery_ced import inject_ced_checkpoint
from tools.surgery_moe import _source_header
from tools.surgery_mtp import inject_mtp_checkpoint
from tools.surgery_next import inject_next_checkpoint
from training.accelerator.compilation import accelerate
from training.accelerator.runtime import enable_fast_optimizer
from training.cache import CachedPackedDataset, build_packed_cache
from training.checkpoint import save_checkpoint
from training.checkpoint_metadata import _resolve_checkpoint
from training.dataset import (
    FileTokenRecords,
    collate_packed_sequences,
    pack_sequences,
    render_chat_record,
)
from training.distributed import enable_activation_checkpointing
from training.trainer.trainer import Trainer


def _small_model_config(**overrides: Any) -> ModelConfig:
    defaults: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 16,
        "num_layers": 2,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 4,
        "intermediate_size": 32,
        "max_context_length": 64,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_mla_kv_b_proj_receives_gradients_during_training() -> None:
    cfg = _small_model_config(
        shared_kv_heads=1,
        attention_bias=True,
        attention=AttentionConfig(latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=2),
        recency=RecencyConfig(mode="log_distance"),
    )
    layer = MultiHeadLatentAttention(cfg, 0).train()
    x = torch.randn(2, 6, cfg.hidden_size, requires_grad=True)
    out, _ = layer(x)
    out.sum().backward()
    assert layer.kv_b_proj.weight.grad is not None
    assert float(layer.kv_b_proj.weight.grad.abs().sum()) > 0.0
    assert layer.kv_b_proj.bias is not None and layer.kv_b_proj.bias.grad is not None


def test_lens_rope_cached_decode_matches_prefill_without_position_ids() -> None:
    cfg = _small_model_config(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(layer_position_pattern="rope"),
    )
    torch.manual_seed(0)
    layer = LensAttention(cfg, 0).eval()
    x = torch.randn(1, 6, cfg.hidden_size)
    with torch.no_grad():
        full_out, _ = layer(x)
        _, past = layer(x[:, :4], use_cache=True)
        step4, past = layer(x[:, 4:5], past_key_value=past, use_cache=True)
        step5, _ = layer(x[:, 5:6], past_key_value=past, use_cache=True)
    torch.testing.assert_close(step4, full_out[:, 4:5], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(step5, full_out[:, 5:6], rtol=1e-5, atol=1e-5)


def test_loading_plan_supports_output_gate_and_ced_value_lens() -> None:
    cfg = _small_model_config(
        attention_bias=False,
        attention=AttentionConfig(output_gate=True),
        ced=CEDConfig(enabled=True, encoder_layers=1, value_lens=True),
    )
    model = nexusForCausalLM(cfg)
    plan, _ = _nexus_moe_load_plan(model)
    targets = {target for target, _ in plan}
    assert "transformer.layers.0.attention.attention.output_gate.bias" in targets
    assert "transformer.layers.1.attention.attention.ced_value_lens" in targets


def test_sparse_attention_gathered_matches_dense_and_bf16_indexer_loss() -> None:
    cfg = _small_model_config(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=4,
            sparse_local_window=4,
            sparse_tile_budget=512,
        ),
    )
    torch.manual_seed(1)
    indexer = BlockIndexer(cfg)
    q = torch.randn(2, 4, 16, 4)
    k = torch.randn(2, 2, 16, 4)
    v = torch.randn(2, 2, 16, 4)
    # 1D position_ids with batch > 1 and broadcastable 4D mask across tiles.
    pos_1d = torch.arange(16)
    mask_4d = torch.ones(2, 1, 1, 16, dtype=torch.bool)
    out = block_sparse_attention(
        cfg, indexer, q, k, v, mask_4d, 0.5, 0.0, repetitions=2, position_ids=pos_1d
    )
    ref = dense_causal_reference(q, k, v, mask_4d, 0.5, 0.0, repetitions=2)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    # bf16 indexer_objective must not crash with dtype mismatch.
    indexer_bf16 = BlockIndexer(cfg).to(dtype=torch.bfloat16)
    loss = indexer_objective(
        cfg,
        indexer_bf16,
        q.to(dtype=torch.bfloat16),
        k.to(dtype=torch.bfloat16),
        0.5,
        repetitions=2,
    )
    assert torch.isfinite(loss)


def test_manual_attention_empty_row_has_finite_gradients() -> None:
    cfg = _small_model_config(
        attention=AttentionConfig(use_flash_attention=False),
        recency=RecencyConfig(mode="log_distance"),
    )
    layer = LensAttention(cfg, 0).train()
    x = torch.randn(1, 4, cfg.hidden_size, requires_grad=True)
    mask = torch.tensor([[0, 1, 1, 1]], dtype=torch.bool)
    out, _ = layer(x, attention_mask=mask)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_tile_keep_window_applied_over_512_queries() -> None:
    cfg = _small_model_config(
        max_context_length=600,
        recency=RecencyConfig(mode="log_distance"),
    )
    layer = LensAttention(cfg, 0).eval()
    full_mask = torch.ones(1, 1, 600, 600, dtype=torch.bool).tril()
    keep, first, last = layer._tile_keep(
        full_mask,
        query_start=512,
        query_stop=600,
        query_length=600,
        key_length=600,
        key_offset=0,
        window_applied=True,
        device=torch.device("cpu"),
    )
    assert keep.shape == (1, 1, 88, 600)
    assert (first, last) == (0, 600)

    singleton_mask = torch.ones(1, 1, 1, 600, dtype=torch.bool)
    keep_s, _, _ = layer._tile_keep(
        singleton_mask,
        query_start=512,
        query_stop=600,
        query_length=600,
        key_length=600,
        key_offset=0,
        window_applied=True,
        device=torch.device("cpu"),
    )
    assert keep_s.shape == (1, 1, 1, 600)


def test_post_init_preserves_shared_gate_bias_init() -> None:
    cfg = _small_model_config(
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            shared_expert=True,
            shared_expert_gate=True,
            shared_expert_gate_init=2.5,
        )
    )
    model = nexusForCausalLM(cfg)
    mlp = model.transformer.layers[0].mlp
    assert isinstance(mlp, MoEMLP) and mlp.shared_gate is not None
    assert torch.count_nonzero(mlp.shared_gate.weight) == 0
    assert float(mlp.shared_gate.bias.detach()[0]) == pytest.approx(2.5)


def test_moe_stacked_cache_flag_dense_equiv_clear_4d_mask_and_group_limited() -> None:
    # group_limited must validate against num_groups (num_experts // group_size).
    MoEConfig(num_experts=16, num_experts_per_tok=4, route_mode="group_limited", group_size=2)
    with pytest.raises(ValueError, match="num_groups"):
        MoEConfig(num_experts=8, num_experts_per_tok=5, route_mode="group_limited", group_size=2)

    # _stacked_path_allowed must stay False across repeated calls when bias=True.
    mlp_bias = MoEMLP(8, 16, 4, num_experts_per_tok=2, bias=True).eval()
    assert mlp_bias._stacked_path_allowed(4) is False
    assert mlp_bias._stacked_path_allowed(4) is False

    # clear_inference_caches must clear _dense_equivalent_cache.
    mlp = MoEMLP(
        8,
        16,
        2,
        num_experts_per_tok=2,
        dense_equivalent_fast_path=True,
        dense_equivalent_min_tokens=1,
    ).eval()
    with torch.no_grad():
        mlp(torch.randn(2, 4, 8))
    assert mlp._dense_equivalent_cache is not None
    mlp.clear_inference_caches()
    assert mlp._dense_equivalent_cache is None and mlp._dense_equivalent_key is None

    # 4D mask must exclude padding tokens in _load_and_importance.
    mlp_rb = MoEMLP(8, 16, 4, num_experts_per_tok=2, route_bias_enable=True).train()
    probs = torch.full((4, 4), 0.25)
    mask_4d = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask_4d[0, 0, :2, :2] = True
    _, valid, valid_count = mlp_rb._load_and_importance(probs, mask_4d, token_count=4)
    assert valid is not None and int(valid_count) == 2


def test_rmsnorm_offset_preserves_small_bf16_offset() -> None:
    norm = RMSNormOffset(8).to(dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.fill_(0.002)
    x = torch.ones(1, 2, 8, dtype=torch.float32)
    y_offset = norm(x)
    with torch.no_grad():
        norm.weight.zero_()
    y_zero = norm(x)
    assert not torch.equal(y_offset, y_zero)
    assert float(y_offset.detach()[0, 0, 0]) == pytest.approx(
        1.0 + float(torch.tensor(0.002, dtype=torch.bfloat16)), rel=1e-4
    )


def test_ssm_clamps_extreme_log_state_matrix_and_respects_use_cache() -> None:
    cfg = _small_model_config(ssm_layer_step=2, moe=MoEConfig(dense_layers=()))
    block = StateSpaceBlock(cfg).eval()
    with torch.no_grad():
        block.mixer.log_state_matrix.fill_(100.0)
        x = torch.randn(1, 4, cfg.hidden_size)
        out, cache_none = block(x, use_cache=False)
        _, cache_some = block(x, use_cache=True)
    assert torch.isfinite(out).all()
    assert cache_none is None
    assert cache_some is not None


def test_sampling_skips_zero_prob_on_zero_draw_and_handles_1d_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "rand", lambda shape, **kw: torch.zeros(shape, **kw))
    probs = torch.tensor([[0.0, 0.0, 0.3, 0.7, 0.0]])
    picked = _sample_from_probabilities(probs)
    assert int(picked[0]) == 2

    logits_1d = torch.tensor([-10.0, 5.0, -10.0])
    sampled = sample_next_token_tensor(logits_1d, temperature=1.0, top_p=1.0)
    assert sampled.shape == (1,)


def test_decoder_layer_and_attention_block_fast_attrs_stay_in_sync() -> None:
    cfg = _small_model_config()
    layer = DecoderLayer(cfg, 0)
    replacement = nn.Identity()
    layer.mlp = replacement
    assert layer._fast_mlp is replacement
    block = AttentionBlock(cfg, 0)
    block.input_norm = replacement
    assert block._fast_input_norm is replacement


def test_mtp_isolates_packed_documents_and_ignores_masked_labels() -> None:
    cfg = _small_model_config(num_layers=3, mtp_num_layers=1)
    torch.manual_seed(0)
    model = nexusForCausalLM(cfg).eval()
    ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    ids_b = torch.tensor([[9, 10, 11, 12, 5, 6, 7, 8]])
    seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        out_a = model(ids_a, labels=ids_a, segment_ids=seg)
        out_b = model(ids_b, labels=ids_b, segment_ids=seg)
    assert out_a.mtp_logits is not None and out_b.mtp_logits is not None
    # Document 1 starts at index 4; mutating document 0 must not change doc 1 MTP logits.
    torch.testing.assert_close(
        out_a.mtp_logits[0][:, 4:], out_b.mtp_logits[0][:, 4:], rtol=1e-5, atol=1e-5
    )

    logits = (torch.randn(1, 3, 8),)
    labels = torch.tensor([[1, 2, -100, -100, 3]])
    loss_default = MultiTokenPredictionHead.loss(logits, labels)
    expected = nn.functional.cross_entropy(logits[0][0, 2:3].float(), torch.tensor([3]))
    assert loss_default is not None
    torch.testing.assert_close(loss_default, expected, rtol=1e-5, atol=1e-5)


def test_multimodal_placeholder_widths_skips_absent_video() -> None:
    encoder = MultimodalEncoder(
        MultimodalConfig(image=ImageConfig(image_height=8, image_width=8, patch_size=4)),
        hidden_size=16,
        video=None,
    )
    row = torch.tensor([1, 2, 99, 3], dtype=torch.long)
    _, _, counts, _ = _placeholder_widths(encoder, row, {99: "image", 98: "video"})
    assert counts == {"image": 1}


def test_prefix_cache_multi_group_eviction_does_not_corrupt_generations() -> None:
    cfg = _small_model_config(num_layers=2, max_context_length=64)
    torch.manual_seed(0)
    model = nexusForCausalLM(cfg).eval()
    inf_cfg = InferenceConfig(
        block_size=4,
        prefix_cache_enable=True,
        prefix_cache_max_entries=1,
        prefill_length_ratio=1.2,
    )
    engine = InferenceEngine(cfg, inf_cfg, model=model, device="cpu", max_cache_blocks=64)
    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    p2 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    p3 = [1, 2, 3, 4, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]
    # Warm prefix cache with p1 so p3 matches p1's prefix before group 0 evicts it.
    engine.generate_batch([GenerationRequest("warm", p1, max_new_tokens=1, temperature=0.0)])
    ref_p3 = InferenceEngine(
        cfg, InferenceConfig(block_size=4, prefix_cache_enable=False), model=model, device="cpu"
    ).generate_batch([GenerationRequest("ref", p3, max_new_tokens=4, temperature=0.0)])[0]
    batched = engine.generate_batch(
        [
            GenerationRequest("r1", p2, max_new_tokens=4, temperature=0.0),
            GenerationRequest("r2", p3, max_new_tokens=4, temperature=0.0),
        ]
    )
    assert batched[1].generated_ids == ref_p3.generated_ids


def test_mla_engine_preserves_distinct_layer_latents() -> None:
    cfg = _small_model_config(
        num_layers=3,
        shared_kv_heads=1,
        attention=AttentionConfig(latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=2),
    )
    torch.manual_seed(0)
    engine = InferenceEngine(cfg, InferenceConfig(block_size=4), device="cpu")
    assert engine.cache.num_groups == 3
    engine.generate_batch(
        [GenerationRequest("r0", [1, 2, 3, 4, 5, 6], max_new_tokens=2, temperature=0.0)]
    )


def test_non_uniform_decode_with_layer_window_pattern_matches_solo() -> None:
    cfg = _small_model_config(
        num_layers=2,
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full",
            layer_position_pattern="rope,none",
        ),
    )
    torch.manual_seed(4)
    model = nexusForCausalLM(cfg).eval()
    engine = InferenceEngine(
        cfg,
        InferenceConfig(block_size=4, prefix_cache_enable=False),
        model=model,
        device="cpu",
    )
    short_prompt = [1, 2, 3, 4, 5, 6]
    long_prompt = list(range(1, 20))
    solo = engine.generate_batch(
        [GenerationRequest("solo", short_prompt, max_new_tokens=4, temperature=0.0)]
    )[0]
    mixed = engine.generate_batch(
        [
            GenerationRequest("short", short_prompt, max_new_tokens=4, temperature=0.0),
            GenerationRequest("long", long_prompt, max_new_tokens=4, temperature=0.0),
        ]
    )
    assert mixed[0].generated_ids == solo.generated_ids


def test_sparse_chunked_prefill_unequal_lengths_succeeds() -> None:
    cfg = _small_model_config(
        num_layers=2,
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sparse_enable=True, sparse_block_size=4, sparse_topk_blocks=2, sparse_local_window=4
        ),
    )
    engine = InferenceEngine(
        cfg,
        InferenceConfig(block_size=4, chunked_prefill_tokens=8, prefix_cache_enable=False),
        device="cpu",
    )
    results = engine.generate_batch(
        [
            GenerationRequest("a", list(range(1, 11)), max_new_tokens=2, temperature=0.0),
            GenerationRequest("b", list(range(1, 13)), max_new_tokens=2, temperature=0.0),
        ]
    )
    assert len(results[0].generated_ids) == 2 and len(results[1].generated_ids) == 2


def test_quantized_latent_cache_sliding_window_clear_and_small_scale() -> None:
    cache = KVQuantizedCache(
        num_layers=2,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        quantization="int8",
        latent_width=6,
        decoupled_width=2,
    )
    cache.sliding_window = 4
    cache.allocate(1)
    comp = torch.full((1, 12, 6), 1e-6)
    rope = torch.full((1, 12, 2), 1e-6)
    for layer in range(2):
        cache.append(0, layer, (comp, rope))
    evicted = cache.evict_sliding_window(0)
    assert evicted > 0

    cache.clear()
    assert cache._latent_cache is None
    cache.allocate(1)
    cache.append(0, 0, (torch.full((1, 4, 6), 1e-6), torch.full((1, 4, 2), 1e-6)))
    got_comp, _ = cache.get(0, 0)
    assert torch.isfinite(got_comp).all()
    assert float(got_comp.abs().max()) < 1e-4


def test_paged_attention_exact_max_blocks_budget() -> None:
    cache = PagedKVCache(num_layers=1, num_kv_heads=2, head_dimension=4, block_size=4, max_blocks=1)
    cache.allocate(1)
    cache.append(0, 0, torch.randn(2, 4, 4), torch.randn(2, 4, 4))
    out = cache.paged_attention_batch(torch.randn(1, 4, 1, 4), [0], 0)
    assert out.shape == (1, 4, 1, 4)


def test_speculative_decoder_near_context_boundary_does_not_overflow() -> None:
    cfg = _small_model_config(max_context_length=12)
    model = nexusForCausalLM(cfg).eval()
    decoder = SpeculativeDecoder(model, SpeculativeConfig(num_steps=4, max_candidates=4))
    prompt = torch.randint(0, cfg.vocab_size, (1, 10))
    out = decoder.generate(model, prompt, max_new_tokens=2, max_length=12)
    assert out.shape == (1, 12)


def test_lookahead_rejects_ssm_and_caps_plan_to_remaining() -> None:
    ssm_cfg = _small_model_config(ssm_layer_step=2, moe=MoEConfig(dense_layers=()))
    ssm_model = nexusForCausalLM(ssm_cfg).eval()
    decoder = LookaheadDecoder(ssm_model, LookaheadConfig(max_candidates=4))
    with pytest.raises(LookaheadUnsupported):
        decoder.generate([1, 2, 3], max_new_tokens=2)

    # _paged_past must locate PagedKVView even when layer 0 is SSM.
    cache = PagedKVCache(num_layers=2, num_kv_heads=2, head_dimension=4, block_size=4)
    cache.allocate(1)
    views = cache.layer_views([0], history_lengths=[0])
    hybrid_past: list[Any] = [(torch.zeros(1), torch.zeros(1)), views[1]]
    assert nexusForCausalLM._paged_past(hybrid_past) is views[1]

    attn_model = nexusForCausalLM(_small_model_config()).eval()
    attn_decoder = LookaheadDecoder(attn_model, LookaheadConfig(max_candidates=4))
    assert attn_decoder._plan(remaining_new_tokens=1) == 0
    assert attn_decoder._plan(remaining_new_tokens=3) == 2


def test_int4_and_int8_linear_cast_bias_to_input_dtype() -> None:
    base = nn.Linear(8, 8, bias=True)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    out4 = Int4Linear(base)(x)
    out8 = Int8WeightLinear(base)(x)
    assert out4.dtype == torch.bfloat16 and out8.dtype == torch.bfloat16


def test_wait_for_result_after_completion_and_scheduler_lookahead() -> None:
    cfg = _small_model_config()
    engine = InferenceEngine(
        cfg,
        InferenceConfig(block_size=4),
        device="cpu",
        lookahead=LookaheadConfig(max_candidates=2),
    )
    try:
        fut = engine.submit(
            GenerationRequest("fast-1", [1, 2, 3, 4], max_new_tokens=2, temperature=0.0)
        )
        res_fut = fut.result(timeout=15)
        assert res_fut.metadata.get("lookahead") is True
        res_wait = engine.wait_for_result("fast-1", timeout=5)
        assert res_wait.generated_ids == res_fut.generated_ids
    finally:
        engine.stop_scheduler()


def test_chat_sft_assistant_attends_to_user_prompt_and_cache_preserves_loss_mask(
    tmp_path: Path,
) -> None:
    class _Tok:
        _special = {"<bos>": 2, "<|im_start|>": 3, "<|im_end|>": 4}
        _words = {"cat": 10, "dog": 11, "yes": 12, "user": 13, "assistant": 14, "model": 15}

        def token_to_id(self, token: str) -> int | None:
            return self._special.get(token)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            pieces = text.replace("<", " <").replace(">", "> ").split()
            return [self._special[p] if p in self._special else self._words[p] for p in pieces]

    tok = _Tok()
    rec_a = render_chat_record(
        [{"role": "user", "content": "cat"}, {"role": "assistant", "content": "yes"}], tok
    )
    rec_b = render_chat_record(
        [{"role": "user", "content": "dog"}, {"role": "assistant", "content": "yes"}], tok
    )
    packed_a = list(pack_sequences([rec_a], 16, eos_token_id=1, pad_token_id=0))[0]
    packed_b = list(pack_sequences([rec_b], 16, eos_token_id=1, pad_token_id=0))[0]
    batch_a = collate_packed_sequences([packed_a])
    batch_b = collate_packed_sequences([packed_b])

    torch.manual_seed(0)
    model = nexusForCausalLM(_small_model_config()).eval()
    with torch.no_grad():
        logits_a = model(batch_a["input_ids"], attention_mask=batch_a.get("attention_mask")).logits
        logits_b = model(batch_b["input_ids"], attention_mask=batch_b.get("attention_mask")).logits
    yes_pos = packed_a.input_ids.index(12)
    assert not torch.allclose(logits_a[:, yes_pos], logits_b[:, yes_pos])
    assert packed_a.labels[packed_a.input_ids.index(10)] == -100
    assert packed_a.labels[yes_pos] == 12

    # Packed cache must also preserve loss_mask separately from attention_mask.
    cache_dir = tmp_path / "chat-cache"
    build_packed_cache(
        [rec_a, rec_b], cache_dir, sequence_length=len(rec_a.input_ids), tokenizer=tok
    )
    cached = CachedPackedDataset(cache_dir)
    row = cached[0]
    assert row.attention_mask is None
    assert int(row.labels[0]) == -100
    assert int(row.labels[yes_pos]) == 12

    # FileTokenRecords must honor explicit empty chat_role_labels={}.
    src = tmp_path / "c.jsonl"
    src.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "cat"},
                    {"role": "assistant", "content": "yes"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = list(FileTokenRecords([src], tok, chat_role_labels={}).records_for([src]))
    assert 14 in records[0].input_ids and 15 not in records[0].input_ids


def test_prepare_gradients_scales_and_clips_large_finite_gradients(tmp_path: Path) -> None:
    cfg = nexusConfig(
        model=_small_model_config(),
        training=TrainingConfig(checkpoint_dir=str(tmp_path), clip_grad_norm=1.0),
    )
    trainer = Trainer(nexusForCausalLM(cfg.model), cfg, device="cpu")
    for p in trainer.model.parameters():
        p.grad = torch.full_like(p, 1e20)
    norm, finite = trainer._prepare_gradients(window_tokens=1000.0, maximum=1.0)
    assert finite is True
    assert norm > 1.0
    after = float(trainer._gradient_norm(trainer._gradient_tensors()))
    assert after <= 1.0 + 1e-4


def test_train_resume_reset_step_ignores_old_anchor_and_rebuild_preserves_warmup_lr(
    tmp_path: Path,
) -> None:
    cfg = nexusConfig(
        model=_small_model_config(),
        training=TrainingConfig(
            checkpoint_dir=str(tmp_path / "ckpt"),
            learning_rate=1e-3,
            warmup_steps=10,
            max_steps=20,
            batch_size=1,
            sequence_length=8,
            save_every_steps=0,
            save_final_checkpoint=True,
        ),
    )
    data = [{"input_ids": torch.randint(0, 64, (8,))} for _ in range(4)]
    trainer = Trainer(nexusForCausalLM(cfg.model), cfg, device="cpu")
    # Step 4 times (still in warmup), then extend horizon -> LR must not be clobbered to step-0.
    trainer.train(data, max_steps=4)
    lr_before = trainer.learning_rate
    trainer._rebuild_schedule(30)
    assert trainer.learning_rate == pytest.approx(lr_before, rel=1e-5)

    # Save a checkpoint with an old anchor, then resume with reset_step=True.
    trainer._schedule_anchor = (4, 0.25)
    trainer._rebuild_schedule(30)
    trainer.save_checkpoint()

    new_cfg = nexusConfig(
        model=_small_model_config(),
        training=TrainingConfig(
            checkpoint_dir=str(tmp_path / "ckpt"),
            learning_rate=5e-4,
            warmup_steps=4,
            max_steps=8,
            batch_size=1,
            sequence_length=8,
            save_every_steps=0,
            save_final_checkpoint=False,
        ),
    )
    resumed = Trainer(nexusForCausalLM(new_cfg.model), new_cfg, device="cpu")
    resumed.train(data, max_steps=4, resume=True, reset_step=True)
    assert resumed._schedule_anchor is None
    assert resumed.learning_rate == pytest.approx(5e-4, rel=1e-3)


def test_activation_checkpointing_does_not_double_count_moe_route_load() -> None:
    cfg = _small_model_config(
        moe=MoEConfig(num_experts=4, num_experts_per_tok=2, route_bias_enable=True)
    )
    torch.manual_seed(0)
    plain = nexusForCausalLM(cfg).train()
    ckpt = nexusForCausalLM(cfg).train()
    ckpt.load_state_dict(plain.state_dict())
    enable_activation_checkpointing(ckpt)

    ids = torch.randint(0, 64, (2, 8))
    plain(ids, labels=ids).loss.backward()
    ckpt(ids, labels=ids).loss.backward()

    plain_mlp = plain.transformer.layers[0].mlp
    ckpt_mlp = ckpt.transformer.layers[0].mlp
    assert isinstance(plain_mlp, MoEMLP) and isinstance(ckpt_mlp, MoEMLP)
    assert plain_mlp._pending_tokens is not None and ckpt_mlp._pending_tokens is not None
    assert float(ckpt_mlp._pending_tokens) == pytest.approx(float(plain_mlp._pending_tokens))


def test_collate_tensor_segment_ids_and_resolve_checkpoint_ignores_hidden_tmp(
    tmp_path: Path,
) -> None:
    batch = collate_packed_sequences(
        [
            {"input_ids": torch.tensor([1, 2, 3]), "segment_ids": torch.tensor([0, 0, 1])},
            {"input_ids": torch.tensor([4, 5]), "segment_ids": torch.tensor([0, 0])},
        ]
    )
    assert batch["segment_ids"].tolist() == [[0, 0, 1], [0, 0, -1]]

    model = nexusForCausalLM(_small_model_config())
    real_dir = save_checkpoint(model, checkpoint_dir=tmp_path / "checkpoint-00000001", step=1)
    (tmp_path / "LATEST").unlink()
    orphan = tmp_path / ".checkpoint-00000002.tmp"
    orphan.mkdir()
    (orphan / "metadata.json").write_text("{}", encoding="utf-8")
    assert _resolve_checkpoint(tmp_path) == real_dir


def test_accelerate_sets_compile_pending_and_optimizer_mutual_exclusion(tmp_path: Path) -> None:
    cfg = nexusConfig(
        model=_small_model_config(),
        training=TrainingConfig(
            checkpoint_dir=str(tmp_path), autotune_batch=True, compile_model=False
        ),
    )
    trainer = Trainer(nexusForCausalLM(cfg.model), cfg, device="cpu")
    accelerate(trainer, compile_model=True)
    assert trainer.compile_status == "deferred:autotune"
    assert trainer._compile_pending is True

    opt = torch.optim.AdamW(trainer.model.parameters(), lr=1e-3)
    mode = enable_fast_optimizer(opt, device="cpu", fused=True)
    assert mode == "foreach"
    for group in opt.param_groups:
        assert not (group.get("fused") and group.get("foreach"))


def test_surgery_next_default_strict_load_and_same_dir_guards_and_mtp_overlay(
    tmp_path: Path,
) -> None:
    cfg = _small_model_config(
        num_layers=4,
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=4,
            moe_intermediate_size=8,
            dense_layers=(0, 1),
            shared_expert=False,
        ),
    )
    model = nexusForCausalLM(cfg)
    plan, _ = _nexus_moe_load_plan(model)
    state = model.state_dict()
    hf_tensors: dict[str, torch.Tensor] = {}
    q_w = cfg.num_attention_heads * cfg.head_dimension
    kv_w = cfg.kv_dimension
    for target, sources in plan:
        if len(sources) == 1:
            hf_tensors[sources[0]] = state[target].detach().clone()
        else:
            parts = state[target].detach().split([q_w, kv_w, kv_w], dim=0)
            for src, part in zip(sources, parts, strict=True):
                hf_tensors[src] = part.clone()
    src_dir = tmp_path / "base"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    save_file(hf_tensors, str(src_dir / "model.safetensors"))

    # CED and MTP must refuse source == target without touching model.safetensors.
    with pytest.raises(ValueError, match="differ"):
        inject_ced_checkpoint(src_dir, src_dir, encoder_layers=2)
    with pytest.raises(ValueError, match="differ"):
        inject_mtp_checkpoint(src_dir, src_dir, depth=1)
    assert (src_dir / "model.safetensors").is_file()

    # Default Nexus-Next (shared_expert=False) must strict-load cleanly.
    next_dir = tmp_path / "next"
    inject_next_checkpoint(src_dir, next_dir, top_k=2, shared_expert=False)
    next_cfg = ModelConfig.from_json(next_dir / "config.json")
    load_hf_nexus_moe_safetensors(nexusForCausalLM(next_cfg), next_dir, strict=True)

    # Stacking MTP on top of Nexus-Next must preserve next_moe.safetensors and strict-load.
    mtp_dir = tmp_path / "next_mtp"
    inject_mtp_checkpoint(next_dir, mtp_dir, depth=1)
    assert (mtp_dir / "next_moe.safetensors").exists()
    mtp_cfg = ModelConfig.from_json(mtp_dir / "config.json")
    load_hf_nexus_moe_safetensors(nexusForCausalLM(mtp_cfg), mtp_dir, strict=True)

    # _source_header parses header cleanly without full read_bytes.
    tensors, _, _, _ = _source_header(src_dir / "model.safetensors")
    assert "model.embed_tokens.weight" in tensors


def test_tools_and_eval_fixes() -> None:
    # kv_cache_eval must not multiply bytes_per_block by num_layers twice.
    rows = memory_table()
    bf16_row = next(row for row in rows if row["mode"] == "bf16")
    assert bf16_row["bytes_per_token_per_layer"] == pytest.approx(1024.0)
    assert bf16_row["bytes_per_token_all_layers"] == pytest.approx(8192.0)

    # render_prompt must not leak quoted identifiers from real Jinja2 templates.
    class _JinjaReader:
        fields = {
            "tokenizer.chat_template": "{% if messages[0]['role'] != 'system' %}hi{% endif %}"
        }

    rendered = render_prompt(_JinjaReader(), "hello", "Be concise")
    assert not rendered.startswith("role")
    assert "<|im_start|>system\nBe concise<|im_end|>\n" in rendered

    # port_hf_checkpoint preserves RoPE on full_attention for Qwen/non-Cohere2 and splits qkv bias.
    qwen_hf = {
        "model_type": "qwen2",
        "vocab_size": 64,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "intermediate_size": 32,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "attention_bias": True,
        "sliding_window": 4,
        "layer_types": ["sliding_attention", "full_attention"],
    }
    ported = build_config(qwen_hf)
    assert ported.attention.layer_position_pattern == "rope"
    fused = {
        "model.layers.0.self_attn.qkv_proj.weight": torch.randn(32, 16),
        "model.layers.0.self_attn.qkv_proj.bias": torch.randn(32),
    }
    split = _split_fused_qkv(fused, ported)
    assert split["model.layers.0.self_attn.q_proj.bias"].shape == (16,)
    assert split["model.layers.0.self_attn.k_proj.bias"].shape == (8,)
    assert split["model.layers.0.self_attn.v_proj.bias"].shape == (8,)

    # benchmark_engine command must parse cleanly with _parse_args.
    args = _parse_args(
        [
            "--device=cpu",
            "--prompt-tokens=8",
            "--new-tokens=2",
            "--batch=1",
            "--repeats=1",
            "--hidden=16",
            "--layers=1",
            "--heads=2",
            "--kv-heads=1",
            "--head-dim=8",
            "--intermediate=16",
            "--vocab=32",
            "--context=32",
        ]
    )
    report = run_benchmark(args)
    repro_tokens = report["command"].split()[3:]
    reparsed = _parse_args(repro_tokens)
    assert reparsed.prompt_tokens == 8 and reparsed.new_tokens == 2

    # perplexity respects list labels containing -100.
    model = nexusForCausalLM(_small_model_config()).eval()
    ppl = evaluate_perplexity(
        model,
        [{"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": [[-100, -100, 3, 4]]}],
    )
    assert ppl.status == "BENCHMARKED" and ppl.tokens == 2

    # long_context restores .training mode and catches bad generation shapes.
    class _BadGenModel(nn.Module):
        def generate(self, *_args: Any, **_kwargs: Any) -> torch.Tensor:
            return torch.empty(0, 0, dtype=torch.long)

    class _SimpleTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3]

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "ok"

    bad = _BadGenModel().train()
    res = evaluate_repository_analysis(bad, _SimpleTok(), [{"id": "1", "prompt": "hi"}])
    assert bad.training is True
    assert res["failed"] == 1
