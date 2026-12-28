from __future__ import annotations

import pytest
import torch

from model.config import AttentionConfig, CEDConfig, ModelConfig
from model.core.model import nexusForCausalLM
from training.fast_tune import (
    FastLoRALinear,
    FastTuneConfig,
    FastTuneEngine,
    PackedSequenceDataset,
    inject_fast_lora,
    merge_and_fold_all,
)


def _tiny_ced_model(scoring: str = "lens_dot") -> nexusForCausalLM:
    torch.manual_seed(123)
    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=4,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=32,
        attention=AttentionConfig(
            scoring=scoring,
            key_lens=True,
            lens_gate=True,
            lens_ortho_coef=0.01,
            sliding_window=8,
            layer_window_pattern="local,full,local,full",
            layer_position_pattern="rope,rope,rope,rope",
        ),
        ced=CEDConfig(enabled=True, encoder_layers=2, share_global_kv=True, value_lens=True),
    )
    return nexusForCausalLM(config)


def test_packed_sequence_dataset_eliminates_padding_and_preserves_masks() -> None:
    samples = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [5, 6, 7, 8, 9], "labels": [-100, 6, 7, 8, 9]},
        {"input_ids": [10, 11, 12], "labels": [10, 11, 12]},
    ]
    ds = PackedSequenceDataset(samples, seq_len=6, eos_token_id=0)
    assert len(ds) == 2
    b0 = ds[0]
    assert b0["input_ids"].tolist() == [1, 2, 3, 4, 0, 5]
    assert b0["labels"].tolist() == [-100, -100, 3, 4, 0, -100]


def test_fast_lora_and_lens_merge_is_mathematically_exact() -> None:
    model = _tiny_ced_model(scoring="lens_dot").eval()
    replaced = inject_fast_lora(model, rank=4, alpha=8.0)
    assert replaced > 0

    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, FastLoRALinear):
                m.lora_b.add_(torch.randn_like(m.lora_b) * 0.1)

    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        before = model(input_ids=ids).logits

    stats = merge_and_fold_all(model)
    assert stats["lora_merged"] == replaced
    assert stats["q_folded"] == 4
    assert stats["v_folded"] == 1
    assert not any(isinstance(m, FastLoRALinear) for m in model.modules())

    with torch.no_grad():
        after = model(input_ids=ids).logits
    torch.testing.assert_close(after, before, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize("mode", ["lens_ced", "lora_lens_ced"])
def test_fast_tune_engine_trains_reduces_loss_and_merges(mode: str) -> None:
    model = _tiny_ced_model(scoring="lens_dot")
    raw_samples = [[(j % 16) + 1 for j in range(16)] for _ in range(16)]
    dataset = PackedSequenceDataset(raw_samples, seq_len=16)

    cfg = FastTuneConfig(
        mode=mode,
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=5e-3,
        warmup_steps=2,
        max_steps=12,
        micro_batch_size=4,
        grad_accum_steps=1,
        precision="fp32",
        merge_on_finish=True,
        device="cpu",
    )
    engine = FastTuneEngine(model, cfg)
    result = engine.train(dataset)

    assert result.steps == 12
    assert result.tokens_seen == 12 * 4 * 16
    assert result.trainable_params < result.total_params
    assert result.final_loss < result.initial_loss
    assert result.merged["q_folded"] == 4
    assert result.merged["v_folded"] == 1
    assert not any(isinstance(m, FastLoRALinear) for m in model.modules())


def test_packed_document_mode_isolates_segments_positions_and_attention() -> None:
    samples = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [5, 6, 7, 8, 9], "labels": [-100, -100, 7, 8, 9]},
    ]
    ds = PackedSequenceDataset(
        samples,
        seq_len=12,
        eos_token_id=0,
        pad_token_id=63,
        pack_mode="document",
    )
    assert len(ds) == 1
    b = ds[0]
    assert b["input_ids"].tolist() == [5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 0, 63]
    assert b["labels"].tolist() == [-100, -100, 7, 8, 9, 0, -100, -100, 3, 4, 0, -100]
    assert b["segment_ids"].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2]
    assert b["position_ids"].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0]
    assert b["attention_mask"].tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]

    model = _tiny_ced_model(scoring="lens_dot").eval()
    ids_a = b["input_ids"].unsqueeze(0)
    ids_b = ids_a.clone()
    ids_b[0, :6] = torch.tensor([11, 12, 13, 14, 15, 16])
    seg = b["segment_ids"].unsqueeze(0)
    pos = b["position_ids"].unsqueeze(0)
    mask = b["attention_mask"].unsqueeze(0)
    with torch.no_grad():
        logits_a = model(
            input_ids=ids_a, attention_mask=mask, position_ids=pos, segment_ids=seg
        ).logits
        logits_b = model(
            input_ids=ids_b, attention_mask=mask, position_ids=pos, segment_ids=seg
        ).logits
    torch.testing.assert_close(logits_a[:, 6:11, :], logits_b[:, 6:11, :], rtol=0.0, atol=1e-5)


def test_packed_document_no_double_eos_when_sample_already_ends_with_eos() -> None:
    eos_id = 99
    pad_id = 98
    ids = [1, 2, eos_id, 3, 4, eos_id, 5, 6, 10, 7, 10, 8, 10, eos_id]
    labs = [-100, -100, -100, -100, -100, -100, 5, 6, 10, 7, 10, 8, 10, eos_id]

    ds = PackedSequenceDataset(
        [{"input_ids": ids, "labels": labs}],
        seq_len=len(ids) + 4,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        pack_mode="document",
    )
    b = ds[0]
    pairs = zip(b["input_ids"].tolist(), b["attention_mask"].tolist(), strict=False)
    eos_count = sum(1 for t, m in pairs if m == 1 and t == eos_id)
    assert eos_count == 3
    sup_eos = sum(1 for lab in b["labels"].tolist() if lab == eos_id)
    assert sup_eos == 1
    sup_newlines = sum(1 for lab in b["labels"].tolist() if lab == 10)
    assert sup_newlines == 3


def test_fast_tune_engine_document_packing_and_eval() -> None:
    model = _tiny_ced_model(scoring="lens_dot")
    raw_samples = [
        {"input_ids": [1, 2, 3, 4, 5, 6, 7], "labels": [-100, -100, -100, 4, 5, 6, 7]}
        for _ in range(16)
    ]
    train_ds = PackedSequenceDataset(
        raw_samples[:12], seq_len=16, eos_token_id=0, pad_token_id=63, pack_mode="document"
    )
    eval_ds = PackedSequenceDataset(
        raw_samples[12:], seq_len=16, eos_token_id=0, pad_token_id=63, pack_mode="document"
    )
    cfg = FastTuneConfig(
        mode="lora_lens_ced",
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=5e-3,
        warmup_steps=2,
        max_steps=8,
        micro_batch_size=2,
        grad_accum_steps=1,
        precision="fp32",
        merge_on_finish=False,
        isolate_documents=True,
        use_chunked_loss=True,
        device="cpu",
    )
    engine = FastTuneEngine(model, cfg)
    result = engine.train(train_ds, eval_dataset=eval_ds, eval_every=4, eval_batches=4)
    assert result.steps == 8
    assert result.final_loss < result.initial_loss
    assert len(result.eval_history) == 2
    assert result.eval_history[-1][1] < result.eval_history[0][1] + 0.5


def test_fp16_frozen_base_fp32_trainable_and_padded_blocks_no_nan() -> None:
    model = _tiny_ced_model(scoring="lens_dot").to(dtype=torch.float16)
    raw_samples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]} for _ in range(4)]
    ds = PackedSequenceDataset(
        raw_samples, seq_len=12, eos_token_id=0, pad_token_id=63, pack_mode="document"
    )
    cfg = FastTuneConfig(
        mode="lora_lens_ced",
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=1e-3,
        warmup_steps=1,
        max_steps=3,
        micro_batch_size=1,
        grad_accum_steps=2,
        precision="fp16",
        activation_checkpointing=True,
        merge_on_finish=False,
        isolate_documents=True,
        use_chunked_loss=True,
        device="cpu",
    )
    engine = FastTuneEngine(model, cfg)
    for p in engine.model.parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32
    batch = ds[0]
    fwd = engine._forward_kwargs({k: v.unsqueeze(0) for k, v in batch.items()})
    assert "segment_ids" in fwd and "attention_mask" not in fwd
    out = engine.model(**fwd)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for name, p in engine.model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
