r"""
Dense -> MoE surgery: clone full-width, zero-init the shared expert, byte-stream write.

The tests pin four properties that ``tools/surgery_moe.py`` promises:

1. each expert gets an **intact** dense SwiGLU (channels not cut when
   ``moe_intermediate_size == intermediate_size``), and it is a *byte copy* --
   the tester re-reads the written safetensors and compares every byte instead
   of trusting RAM;
2. the shared expert exists but ``down_proj`` is all zero at init, so its
   contribution to the output is exactly 0;
3. the written checkpoint loads ``strict`` into the matching MoE model
   (both schemas match exactly) and at init the output equals the original dense MLP;
4. the dense layers (``dense_layers``) stay bit-identical.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from model.config import AttentionConfig, CEDConfig, ModelConfig, MoEConfig
from model.core.model import nexusForCausalLM
from model.moe.moe import MoEMLP
from tools.surgery_moe import (
    _moe_config,
    _moe_layer_indices,
    _plan_additions,
    _smoke_report,
    _source_header,
    _strided_columns,
    _write_safetensors,
)


def _tiny_dense_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        norm_style="plain",
        norm_offset=True,
        normalized_residual_stream=True,
        scaled_embeddings=True,
        residual_scale=False,
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full,local,full",
            layer_position_pattern="rope,rope,rope,rope",
        ),
        ced=CEDConfig(enabled=True, encoder_layers=2),
        moe=MoEConfig(dense_layers=[0, 1, 2, 3]),
    )


def _to_ported_schema(
    state: dict[str, torch.Tensor], config: ModelConfig
) -> dict[str, torch.Tensor]:
    r"""
    Map tiny native module names to the checkpoint (ported) schema.

    Used only in the test fixture: the repo's real checkpoint uses exactly this schema
    (e.g. ck-native/model.safetensors).

    """

    q_rows = config.num_attention_heads * config.head_dimension
    kv_rows = config.shared_kv_heads * config.head_dimension
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        k = key
        if k == "embed_tokens.weight":
            out["model.embed_tokens.weight"] = value
            continue
        if k == "norm.weight":
            out["model.norm.weight"] = value
            continue
        if k == "lm_head.weight":
            out[k] = value
            continue
        k = k.replace("transformer.layers.", "model.layers.", 1)
        k = k.replace(".attention.attention.", ".self_attn.", 1)
        k = k.replace(".attention.input_norm.weight", ".input_layernorm.weight", 1)
        k = k.replace(".post_attention_norm.weight", ".post_attention_layernorm.weight", 1)
        k = k.replace(".pre_mlp_norm.weight", ".pre_feedforward_layernorm.weight", 1)
        k = k.replace(".post_mlp_norm.weight", ".post_feedforward_layernorm.weight", 1)
        if ".self_attn.qkv_proj.weight" in k:
            prefix = k.replace(".qkv_proj.weight", "")
            q, k_proj, v = value.split([q_rows, kv_rows, kv_rows], dim=0)
            out[f"{prefix}.q_proj.weight"] = q
            out[f"{prefix}.k_proj.weight"] = k_proj
            out[f"{prefix}.v_proj.weight"] = v
            continue
        out[k] = value
    return out


def _write_tiny_source(path: Path) -> ModelConfig:
    config = _tiny_dense_config()
    model = nexusForCausalLM(config)
    save_file(_to_ported_schema(model.state_dict(), config), str(path))
    return config


def _moe_target_config(**overrides) -> ModelConfig:
    source = _tiny_dense_config()
    moe = dict(
        num_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        expert_layer_step=1,
        dense_layers=[0, 1],
        normalize_expert_weights=True,
        shared_expert=True,
        shared_expert_intermediate_size=16,
        route_bias_enable=True,
    )
    moe.update(overrides)
    return ModelConfig(
        vocab_size=source.vocab_size,
        hidden_size=source.hidden_size,
        num_layers=source.num_layers,
        num_attention_heads=source.num_attention_heads,
        shared_kv_heads=source.shared_kv_heads,
        head_dimension=source.head_dimension,
        intermediate_size=source.intermediate_size,
        max_context_length=source.max_context_length,
        norm_style=source.norm_style,
        norm_offset=source.norm_offset,
        normalized_residual_stream=source.normalized_residual_stream,
        scaled_embeddings=source.scaled_embeddings,
        residual_scale=source.residual_scale,
        attention=source.attention,
        ced=source.ced,
        moe=MoEConfig(**moe),
    )


def test_moe_layer_indices_respect_dense_layers() -> None:
    config = _tiny_dense_config()
    moe_config = _moe_target_config(dense_layers=[0, 1])
    assert _moe_layer_indices(moe_config) == (2, 3)
    assert _moe_layer_indices(config) == ()


def test_plan_full_width_clones_are_whole_byte_ranges(tmp_path: Path) -> None:
    src = tmp_path / "src.safetensors"
    _write_tiny_source(src)
    tensors, _, _, _ = _source_header(src)
    adds, dropped = _plan_additions(
        tensors,
        src,
        (2, 3),
        num_experts=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=None,
        route_bias_enable=True,
    )
    expert_keys = [a.key for a in adds if ".experts." in a.key]
    assert len(expert_keys) == 2 * 3 * 2
    expert = next(a for a in adds if a.key == "model.layers.2.mlp.experts.0.gate_proj.weight")
    assert expert.source_key == "model.layers.2.mlp.gate_proj.weight"
    lo, hi = tensors[expert.source_key]["data_offsets"]
    assert expert.byte_range == (0, hi - lo)
    assert set(dropped) == {
        "model.layers.2.mlp.gate_proj.weight",
        "model.layers.2.mlp.up_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.layers.3.mlp.gate_proj.weight",
        "model.layers.3.mlp.up_proj.weight",
        "model.layers.3.mlp.down_proj.weight",
    }


def test_strided_columns_match_torch_slices(tmp_path: Path) -> None:
    src = tmp_path / "src.safetensors"
    config = _tiny_dense_config()
    model = nexusForCausalLM(config)
    save_file(_to_ported_schema(model.state_dict(), config), str(src))
    tensors, _, _, _ = _source_header(src)
    dense = model.transformer.layers[2].mlp.down_proj.weight  # type: ignore[union-attr]
    payload = _strided_columns(src, tensors, "model.layers.2.mlp.down_proj.weight", 8)
    assert payload == dense[:, :8].contiguous().view(torch.uint8).numpy().tobytes()


def test_write_safetensors_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src.safetensors"
    _write_tiny_source(src)
    target = tmp_path / "out.safetensors"
    tensors, _, _, _ = _source_header(src)
    adds, dropped = _plan_additions(
        tensors,
        src,
        (2, 3),
        num_experts=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=16,
        route_bias_enable=True,
    )
    _write_safetensors(src, target, dropped, adds)
    loaded = load_file(str(target))
    assert "model.layers.2.mlp.gate_proj.weight" not in loaded
    original = load_file(str(src))
    assert torch.equal(
        loaded["model.layers.0.mlp.gate_proj.weight"],
        original["model.layers.0.mlp.gate_proj.weight"],
    )
    for expert in (0, 1):
        assert torch.equal(
            loaded[f"model.layers.2.mlp.experts.{expert}.gate_proj.weight"],
            original["model.layers.2.mlp.gate_proj.weight"],
        )
        assert torch.equal(
            loaded[f"model.layers.2.mlp.experts.{expert}.down_proj.weight"],
            original["model.layers.2.mlp.down_proj.weight"],
        )
    assert torch.equal(
        loaded["model.layers.2.mlp.shared_expert.gate_proj.weight"],
        original["model.layers.2.mlp.gate_proj.weight"][:16],
    )
    assert torch.all(loaded["model.layers.2.mlp.shared_expert.down_proj.weight"] == 0)
    assert loaded["model.layers.2.mlp.route_bias"].dtype == torch.float32
    assert torch.all(loaded["model.layers.2.mlp.route_bias"] == 0)
    assert loaded["model.layers.2.mlp.expert_prototypes"].shape == (2, 16)


def test_surgery_output_loads_and_matches_dense_init(tmp_path: Path) -> None:
    src_config = _tiny_dense_config()
    src_model = nexusForCausalLM(src_config).eval()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(src_config.to_dict()))
    save_file(
        _to_ported_schema(src_model.state_dict(), src_config),
        str(src_dir / "model.safetensors"),
    )

    target_config = _moe_target_config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tensors, _, _, _ = _source_header(src_dir / "model.safetensors")
    adds, dropped = _plan_additions(
        tensors,
        src_dir / "model.safetensors",
        (2, 3),
        num_experts=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=16,
        route_bias_enable=True,
    )
    _write_safetensors(src_dir / "model.safetensors", out_dir / "model.safetensors", dropped, adds)
    (out_dir / "config.json").write_text(json.dumps(target_config.to_dict()))

    from model.core.model import nexusForCausalLM as _load

    moe = _load.from_checkpoint(out_dir, dtype="float32", map_location="cpu").eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        reference = src_model(input_ids=ids).logits
        actual = moe(input_ids=ids).logits
    assert torch.allclose(reference, actual, atol=1e-4, rtol=1e-4)


def test_moe_config_section_written_readers_agree() -> None:
    source = _tiny_dense_config().to_dict()
    target = _moe_config(
        source,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=1408,
        dense_layers=(0, 1),
        route_bias_enable=True,
        shared_expert_intermediate_size=704,
        encode_active_fraction=0.25,
        decode_active_fraction=0.25,
    )
    assert target["moe"]["num_experts"] == 4
    assert target["moe"]["moe_intermediate_size"] == 1408
    assert target["moe"]["dense_layers"] == [0, 1]
    assert target["moe"]["shared_expert"] is True
    assert target["moe"]["shared_expert_intermediate_size"] == 704
    assert target["moe"]["route_bias_enable"] is True
    assert target["ced"] == source["ced"]
    restored = ModelConfig.from_dict(target)
    assert restored.moe.num_experts == 4
    assert restored.moe.dense_layers == (0, 1)
    assert restored.moe.shared_expert is True
    assert restored.is_sparse_layer(2) and not restored.is_sparse_layer(0)


def test_moe_mlp_output_at_init_equals_dense_with_cloned_experts() -> None:
    torch.manual_seed(0)
    hidden, width, experts = 16, 8, 2
    mlp = MoEMLP(
        hidden,
        width,
        experts,
        num_experts_per_tok=2,
        normalize_expert_weights=True,
        activation="silu",
        route_bias_enable=False,
        shared_expert=True,
        shared_expert_intermediate_size=4,
    )
    assert mlp.shared_expert is not None
    gate = torch.randn(width, hidden)
    up = torch.randn(width, hidden)
    down = torch.randn(hidden, width)
    shared_gate = torch.randn(4, hidden)
    shared_up = torch.randn(4, hidden)
    with torch.no_grad():
        for expert in mlp.experts:
            expert.gate_proj.weight.copy_(gate)
            expert.up_proj.weight.copy_(up)
            expert.down_proj.weight.copy_(down)
        mlp.shared_expert.gate_proj.weight.copy_(shared_gate)
        mlp.shared_expert.up_proj.weight.copy_(shared_up)
        mlp.shared_expert.down_proj.weight.zero_()
    x = torch.randn(2, 3, hidden)
    expected = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
    with torch.no_grad():
        actual = mlp(x)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_smoke_report_checks_zero_init_shared_expert(tmp_path: Path) -> None:
    src_config = _tiny_dense_config()
    src_model = nexusForCausalLM(src_config).eval()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(src_config.to_dict()))
    save_file(
        _to_ported_schema(src_model.state_dict(), src_config),
        str(src_dir / "model.safetensors"),
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = _moe_target_config()
    tensors, _, _, _ = _source_header(src_dir / "model.safetensors")
    adds, dropped = _plan_additions(
        tensors,
        src_dir / "model.safetensors",
        (2, 3),
        num_experts=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=16,
        route_bias_enable=True,
    )
    _write_safetensors(src_dir / "model.safetensors", out_dir / "model.safetensors", dropped, adds)
    (out_dir / "config.json").write_text(json.dumps(target.to_dict()))

    report = _smoke_report(out_dir)
    assert report["ok"] is True
    assert all(item["shared_down_proj_zero_at_init"] for item in report["moe_layers"])
    assert all(item["route_bias_present"] for item in report["moe_layers"])
