r"""MTP surgery on a checkpoint overlay (base + CED + MTP)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from model.config import AttentionConfig, CEDConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from model.loading import inspect_hf_nexus_moe_safetensors, load_hf_nexus_moe_safetensors
from tools.surgery_ced import inject_ced_checkpoint
from tools.surgery_mtp import inject_mtp_checkpoint


def _source_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        tie_embeddings=False,
        norm_style="plain",
        residual_scale=False,
        attention_bias=True,
        attention=AttentionConfig(
            layer_position_pattern="rope,rope,rope,rope",
            scoring="lens_dot",
            lens_gate=True,
            key_lens=True,
        ),
        recency=RecencyConfig(mode="none"),
        ced=CEDConfig(),
        moe=MoEConfig(num_experts=2, dense_layers=(0, 1, 2, 3)),
    )


def _portable_state(model: object, config: ModelConfig) -> dict[str, torch.Tensor]:
    r"""Convert a native state dict to the separate q/k/v schema that the loader reads."""
    state = model.state_dict()  # type: ignore[attr-defined]
    out: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": state["embed_tokens.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    if not config.tie_embeddings:
        out["lm_head.weight"] = state["lm_head.weight"]
    q_rows = config.num_attention_heads * config.head_dimension
    kv_rows = config.shared_kv_heads * config.head_dimension
    for index in range(config.num_layers):
        native = f"transformer.layers.{index}."
        target = f"model.layers.{index}."
        out[f"{target}input_layernorm.weight"] = state[f"{native}attention.input_norm.weight"]
        out[f"{target}post_attention_layernorm.weight"] = state[
            f"{native}post_attention_norm.weight"
        ]
        qkv_weight = state[f"{native}attention.attention.qkv_proj.weight"]
        out[f"{target}self_attn.q_proj.weight"] = qkv_weight[:q_rows].contiguous().clone()
        out[f"{target}self_attn.k_proj.weight"] = qkv_weight[q_rows : q_rows + kv_rows].clone()
        out[f"{target}self_attn.v_proj.weight"] = qkv_weight[
            q_rows + kv_rows : q_rows + 2 * kv_rows
        ].clone()
        out[f"{target}self_attn.o_proj.weight"] = state[
            f"{native}attention.attention.o_proj.weight"
        ]
        if config.attention_bias:
            qkv_bias = state[f"{native}attention.attention.qkv_proj.bias"]
            out[f"{target}self_attn.q_proj.bias"] = qkv_bias[:q_rows].contiguous().clone()
            out[f"{target}self_attn.k_proj.bias"] = qkv_bias[q_rows : q_rows + kv_rows].clone()
            out[f"{target}self_attn.v_proj.bias"] = qkv_bias[
                q_rows + kv_rows : q_rows + 2 * kv_rows
            ].clone()
            out[f"{target}self_attn.o_proj.bias"] = state[
                f"{native}attention.attention.o_proj.bias"
            ]
        out[f"{target}self_attn.key_lens"] = state[f"{native}attention.attention.key_lens"]
        out[f"{target}self_attn.log_temperature"] = state[
            f"{native}attention.attention.log_temperature"
        ]
        out[f"{target}self_attn.lens_gate"] = state[f"{native}attention.attention.lens_gate"]
        for projection in ("gate_proj", "up_proj", "down_proj"):
            out[f"{target}mlp.{projection}.weight"] = state[f"{native}mlp.{projection}.weight"]
    return out


@pytest.mark.parametrize("with_ced", [False, True])
def test_mtp_surgery_overlay_loads_and_runs(tmp_path: Path, with_ced: bool) -> None:
    source = tmp_path / "src"
    source.mkdir()
    config = _source_config()
    (source / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    source_model = nexusForCausalLM(config)
    save_file(_portable_state(source_model, config), str(source / "model.safetensors"))
    if with_ced:
        ced_dir = tmp_path / "ced"
        inject_ced_checkpoint(source, ced_dir, encoder_layers=2)
        source = ced_dir
        config = ModelConfig.from_json(source / "config.json")

    target = tmp_path / "dst"
    summary = inject_mtp_checkpoint(source, target, depth=1)
    assert summary["patch_tensors"] > 0
    target_config = ModelConfig.from_json(target / "config.json")
    assert target_config.mtp_num_layers == 1
    if with_ced:
        assert target_config.ced.enabled

    model = nexusForCausalLM(target_config)
    inspection = inspect_hf_nexus_moe_safetensors(model, target)
    assert inspection.is_compatible, (
        inspection.missing_keys,
        inspection.unexpected_keys,
        inspection.shape_mismatches,
        inspection.dtype_mismatches,
    )
    load_hf_nexus_moe_safetensors(model, target)
    assert model.mtp_head is not None
    assert model.mtp_head.layers is not None

    assert torch.equal(
        model.mtp_head.layers[0].mlp.gate_proj.weight,
        source_model.transformer.layers[-1].mlp.gate_proj.weight,
    )

    ids = torch.randint(0, target_config.vocab_size, (1, 6))
    output = model(input_ids=ids, labels=ids)
    assert output.loss is not None and torch.isfinite(output.loss).all()
    assert output.mtp_loss is not None and torch.isfinite(output.mtp_loss).all()
    assert output.mtp_logits is not None and len(output.mtp_logits) == 1
