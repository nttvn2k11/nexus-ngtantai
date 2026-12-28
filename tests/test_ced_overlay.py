r"""CED overlay: create patches, merge base + patch, and keep the original checkpoint intact."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from model.config import (
    AttentionConfig,
    CEDConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)
from model.loading import (
    _F32_SOURCE_EXCEPTION,
    _MergedSafetensors,
    _open_hf_safetensors,
)
from tools.surgery_ced import inject_ced_checkpoint


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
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


def _write_source(directory: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {"model.embed_tokens.weight": torch.randn(64, 16)}
    for layer in range(4):
        prefix = f"model.layers.{layer}.self_attn."
        state[f"{prefix}k_proj.weight"] = torch.randn(8, 16)
        state[f"{prefix}v_proj.weight"] = torch.randn(8, 16)
        state[f"{prefix}k_proj.bias"] = torch.randn(8)
        state[f"{prefix}v_proj.bias"] = torch.randn(8)
    save_file(state, str(directory / "model.safetensors"))
    return state


def _prepare(tmp_path: Path) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    source = tmp_path / "src"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(_tiny_config().to_dict()), encoding="utf-8")
    state = _write_source(source)
    return source, tmp_path / "dst", state


def test_inject_ced_checkpoint_creates_overlay_patch(tmp_path: Path) -> None:
    source, target, state = _prepare(tmp_path)
    summary = inject_ced_checkpoint(source, target, encoder_layers=2)

    assert summary["kv_layers"] == [2, 3]
    restored = ModelConfig.from_json(target / "config.json")
    assert restored.ced.enabled is True
    assert restored.ced.encoder_layers == 2
    assert restored.ced.share_global_kv is False

    patch = load_file(str(target / "ced_kv_proj.safetensors"))
    for layer in (2, 3):
        prefix = f"model.layers.{layer}.self_attn."
        assert torch.equal(
            patch[f"{prefix}ced_kv_proj.weight"],
            torch.cat((state[f"{prefix}k_proj.weight"], state[f"{prefix}v_proj.weight"]), 0),
        )
        assert torch.equal(
            patch[f"{prefix}ced_kv_proj.bias"],
            torch.cat((state[f"{prefix}k_proj.bias"], state[f"{prefix}v_proj.bias"]), 0),
        )

    assert (target / "model.safetensors").is_file()
    assert (target / "manifest.json").is_file()
    assert not (source / "ced_kv_proj.safetensors").exists()


def test_inject_ced_checkpoint_share_global_kv(tmp_path: Path) -> None:
    source, target, state = _prepare(tmp_path)
    inject_ced_checkpoint(source, target, encoder_layers=2, share_global_kv=True)

    patch = load_file(str(target / "ced_kv_proj.safetensors"))
    prefix = "model.layers.2.self_attn."
    assert torch.equal(
        patch["model.ced_kv_proj.weight"],
        torch.cat((state[f"{prefix}k_proj.weight"], state[f"{prefix}v_proj.weight"]), 0),
    )
    assert torch.equal(
        patch["model.ced_kv_proj.bias"],
        torch.cat((state[f"{prefix}k_proj.bias"], state[f"{prefix}v_proj.bias"]), 0),
    )


def test_merged_safetensors_prefers_patch_keys(tmp_path: Path) -> None:
    base_path = tmp_path / "base.safetensors"
    patch_path = tmp_path / "patch.safetensors"
    save_file({"a": torch.ones(2), "b": torch.ones(3)}, str(base_path))
    save_file({"b": torch.zeros(3), "c": torch.ones(4)}, str(patch_path))

    with _open_hf_safetensors(base_path) as base, _open_hf_safetensors(patch_path) as patch:
        merged = _MergedSafetensors(base, [patch])
        assert set(merged.keys()) == {"a", "b", "c"}
        assert torch.equal(merged.get_tensor("a"), torch.ones(2))
        assert torch.equal(merged.get_tensor("b"), torch.zeros(3))
        assert torch.equal(merged.get_tensor("c"), torch.ones(4))


def test_f32_exception_covers_ced_bias() -> None:
    assert _F32_SOURCE_EXCEPTION.match("model.ced_kv_proj.bias")
    assert _F32_SOURCE_EXCEPTION.match("model.layers.2.self_attn.ced_kv_proj.bias")
    assert not _F32_SOURCE_EXCEPTION.match("model.layers.2.self_attn.ced_kv_proj.weight")


def _portable_state(model: object, config: ModelConfig) -> dict[str, torch.Tensor]:
    r"""Convert a native state dict to the separate q/k/v schema the loader reads."""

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
        out[f"{target}self_attn.k_proj.weight"] = qkv_weight[q_rows : q_rows + kv_rows]
        out[f"{target}self_attn.v_proj.weight"] = qkv_weight[
            q_rows + kv_rows : q_rows + 2 * kv_rows
        ]
        out[f"{target}self_attn.o_proj.weight"] = state[
            f"{native}attention.attention.o_proj.weight"
        ]
        if config.attention_bias:
            qkv_bias = state[f"{native}attention.attention.qkv_proj.bias"]
            out[f"{target}self_attn.q_proj.bias"] = qkv_bias[:q_rows].contiguous().clone()
            out[f"{target}self_attn.k_proj.bias"] = qkv_bias[q_rows : q_rows + kv_rows]
            out[f"{target}self_attn.v_proj.bias"] = qkv_bias[
                q_rows + kv_rows : q_rows + 2 * kv_rows
            ]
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


def test_overlay_checkpoint_loads_and_runs(tmp_path: Path) -> None:
    r"""Load base + patch through the merged loader and run a CED forward on CPU."""

    source = tmp_path / "src"
    source.mkdir()
    source_config = ModelConfig(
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
    (source / "config.json").write_text(json.dumps(source_config.to_dict()), encoding="utf-8")

    from model.core.model import nexusForCausalLM
    from model.loading import load_hf_nexus_moe_safetensors

    source_model = nexusForCausalLM(source_config)
    portable = _portable_state(source_model, source_config)
    save_file(portable, str(source / "model.safetensors"))

    target = tmp_path / "dst"
    inject_ced_checkpoint(source, target, encoder_layers=2)
    target_config = ModelConfig.from_json(target / "config.json")
    model = nexusForCausalLM(target_config)
    load_hf_nexus_moe_safetensors(model, target)

    ids = torch.randint(0, target_config.vocab_size, (1, 6))
    output = model(input_ids=ids, labels=ids)
    assert output.loss is not None
    assert torch.isfinite(output.loss).all()

    layer = 2
    prefix = f"model.layers.{layer}.self_attn."
    projection = model.transformer.layers[layer].attention.attention.ced_kv_proj
    assert projection is not None
    assert torch.equal(
        projection.weight,
        torch.cat((portable[f"{prefix}k_proj.weight"], portable[f"{prefix}v_proj.weight"]), 0),
    )
    assert torch.equal(
        projection.bias,
        torch.cat((portable[f"{prefix}k_proj.bias"], portable[f"{prefix}v_proj.bias"]), 0),
    )
