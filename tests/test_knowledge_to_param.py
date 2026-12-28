from __future__ import annotations

import pytest
import torch

from model.config import AttentionConfig, ModelConfig, MoEConfig
from model.core.model import nexusForCausalLM
from training.fast_tune import inject_fast_lora, merge_and_fold_all
from training.knowledge_to_param import (
    AlphaEditConfig,
    AlphaEditMapper,
    KnowledgeFact,
    NullSpaceLoRAProjector,
    compute_nullspace_projector,
    k2p_context_distillation_loss,
)


def _tiny_model(*, use_moe: bool = False) -> nexusForCausalLM:
    torch.manual_seed(42)
    moe = (
        MoEConfig(
            num_experts=4,
            num_experts_per_tok=4,
            moe_intermediate_size=16,
            dense_layers=(0,),
            normalize_expert_weights=True,
        )
        if use_moe
        else MoEConfig(num_experts=2, dense_layers=(0, 1, 2, 3))
    )
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=4,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=48,
        attention=AttentionConfig(scoring="lens_dot", key_lens=True, lens_gate=True),
        moe=moe,
    )
    model = nexusForCausalLM(cfg)
    with torch.no_grad():
        model.embed_tokens.weight.mul_(8.0)
    return model


def test_nullspace_projector_is_idempotent_and_orthogonal_to_background() -> None:
    torch.manual_seed(7)
    basis = torch.randn(24, 4, dtype=torch.float64)
    k0 = basis @ torch.randn(4, 32, dtype=torch.float64)
    cov = (k0 @ k0.T) / 32.0

    proj, stats = compute_nullspace_projector(
        cov, null_threshold=1e-6, min_null_ratio=0.25, max_null_ratio=0.9
    )
    assert stats.null_dim == 20
    assert stats.preserved_energy_ratio > 0.999999
    assert stats.null_leak_ratio < 1e-10
    torch.testing.assert_close(proj @ proj, proj, atol=1e-10, rtol=0.0)
    assert float((proj @ k0).norm().item()) < 1e-10


@pytest.mark.parametrize("use_moe", [False, True])
def test_alphaedit_closed_form_injects_fact_with_near_zero_preserved_drift(use_moe: bool) -> None:
    model = _tiny_model(use_moe=use_moe).eval()
    preserved = [
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.long),
    ]
    facts = [
        KnowledgeFact(prompt_ids=[20, 21, 22, 23], target_ids=[45], label="fact_1"),
        KnowledgeFact(prompt_ids=[30, 31, 32, 33], target_ids=[52], label="fact_2"),
    ]

    cfg = AlphaEditConfig(
        edit_layers=(1, 2),
        v_steps=40,
        v_lr=0.3,
        clamp_norm_factor=4.0,
        ridge_lambda=1e-3,
        null_threshold=1e-4,
        min_null_ratio=0.05,
        max_null_ratio=0.90,
    )
    mapper = AlphaEditMapper(model, cfg)
    report = mapper.apply(facts, preserved)

    assert report.num_facts == 2
    assert report.mean_prob_after > report.mean_prob_before + 0.15
    assert report.mean_logprob_gain > 1.0
    assert report.max_preserved_drift < 0.05


def test_k2p_context_distillation_with_nullspace_lora_projection() -> None:
    model = _tiny_model(use_moe=True)
    replaced = inject_fast_lora(model, rank=4, alpha=8.0, target_suffixes=("down_proj", "o_proj"))
    assert replaced > 0

    preserved = [
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.long),
    ]
    projector = NullSpaceLoRAProjector(
        model,
        preserved,
        target_suffixes=("down_proj", "o_proj"),
        null_threshold=1e-4,
        min_null_ratio=0.05,
        max_null_ratio=0.90,
    )

    doc_tokens = [40, 41, 42, 43, 44, 45]
    q_tokens = [20, 21, 22]
    a_tokens = [50, 51, 52, 53]
    teacher_ids = torch.tensor([doc_tokens + q_tokens + a_tokens], dtype=torch.long)
    student_ids = torch.tensor([q_tokens + a_tokens], dtype=torch.long)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad()
        loss, metrics = k2p_context_distillation_loss(
            model,
            teacher_input_ids=teacher_ids,
            teacher_answer_start=len(doc_tokens) + len(q_tokens),
            student_input_ids=student_ids,
            student_answer_start=len(q_tokens),
            answer_len=len(a_tokens),
            kl_weight=0.5,
            temperature=1.5,
        )
        loss.backward()
        projector.project_grads()
        opt.step()
        projector.project_weights()
        losses.append(metrics["total_loss"])

    assert losses[-1] < losses[0] * 0.65
    assert projector.max_preserved_drift() < 1e-3

    model.eval()
    with torch.no_grad():
        before_merge = model(input_ids=student_ids).logits
    merge_and_fold_all(model)
    with torch.no_grad():
        after_merge = model(input_ids=student_ids).logits
    torch.testing.assert_close(after_merge, before_merge, atol=1e-4, rtol=0.0)


def test_alphaedit_multi_token_targets_pure_closed_form() -> None:
    model = _tiny_model(use_moe=True).eval()
    preserved = [
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.long),
    ]
    facts = [
        KnowledgeFact(prompt_ids=[20, 21, 22, 23], target_ids=[45, 46, 47], label="multi_1"),
        KnowledgeFact(prompt_ids=[30, 31, 32, 33], target_ids=[52, 53], label="multi_2"),
    ]
    cfg = AlphaEditConfig(
        edit_layers=(1, 2),
        v_steps=40,
        v_lr=0.3,
        clamp_norm_factor=4.0,
        ridge_lambda=1e-3,
        null_threshold=1e-4,
        progress_every=0,
    )
    rep = AlphaEditMapper(model, cfg).apply(facts, preserved)
    assert rep.num_facts == 2
    assert rep.mean_prob_after > rep.mean_prob_before * 5.0
    assert rep.mean_logprob_gain > 1.5
    assert rep.max_preserved_drift < 0.05


def test_layer_scoped_lora_and_cpu_projector_preserve_untouched_layers() -> None:
    model = _tiny_model(use_moe=True)
    replaced = inject_fast_lora(
        model,
        rank=4,
        alpha=8.0,
        target_suffixes=("down_proj", "o_proj"),
        layer_indices=(1, 2),
    )
    assert replaced == 10
    from training.fast_tune import FastLoRALinear

    for idx, layer in enumerate(model.transformer.layers):
        has_lora = any(isinstance(m, FastLoRALinear) for m in layer.modules())
        assert has_lora == (idx in (1, 2))

    preserved = [
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.long),
    ]
    projector = NullSpaceLoRAProjector(
        model,
        preserved,
        target_suffixes=("down_proj", "o_proj"),
        null_threshold=1e-4,
        min_null_ratio=0.05,
        max_null_ratio=0.90,
        projector_device="cpu",
    )
    assert len(projector.projectors) == 10

    doc_tokens = [40, 41, 42, 43, 44, 45]
    q_tokens = [20, 21, 22]
    a_tokens = [50, 51, 52, 53]
    teacher_ids = torch.tensor([doc_tokens + q_tokens + a_tokens], dtype=torch.long)
    student_ids = torch.tensor([q_tokens + a_tokens], dtype=torch.long)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
    first_loss = 0.0
    last_loss = 0.0
    for step in range(8):
        opt.zero_grad()
        loss, metrics = k2p_context_distillation_loss(
            model,
            teacher_input_ids=teacher_ids,
            teacher_answer_start=len(doc_tokens) + len(q_tokens),
            student_input_ids=student_ids,
            student_answer_start=len(q_tokens),
            answer_len=len(a_tokens),
        )
        loss.backward()
        projector.project_grads()
        opt.step()
        projector.project_weights()
        if step == 0:
            first_loss = metrics["total_loss"]
        last_loss = metrics["total_loss"]

    assert last_loss < first_loss * 0.75
    assert projector.max_preserved_drift() < 1e-3
