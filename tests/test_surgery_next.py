r"""
Nexus-Next: shared expert gate + sparse MoE + prototype router.

The tests pin four properties of the architecture:

1. the shared expert of each layer is the **average** of the routed experts,
the prototype router is non-zero, gain is 0, and the shared gate (weight 0,
bias init) sits in the right place;
2. the sigmoid gate lies in (0, 1) and can **skip** the shared expert at
inference when it exceeds the threshold;
3. the dense-equivalent path (top_k == num_experts) gives the same result as
the per-expert path;
4. ``inject_next_checkpoint`` writes an overlay (config + patch + symlink)
without touching the original checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from model.config import AttentionConfig, ModelConfig, MoEConfig
from model.core.model import nexusForCausalLM
from model.moe.moe import MoEMLP
from tools.surgery_next import (
    _NEXT_PATCH_FILENAME,
    _build_next_patch,
    _next_config,
    _prototype_direction,
    inject_next_checkpoint,
)


def _tiny_config(
    *, shared_expert: bool = True, top_k: int = 2, shared_expert_gate: bool = True
) -> ModelConfig:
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
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=top_k,
            moe_intermediate_size=8,
            dense_layers=[0, 1],
            shared_expert=shared_expert,
            shared_expert_intermediate_size=8,
            shared_expert_gate=shared_expert_gate,
        ),
    )


def _write_source_checkpoint(directory: Path, config: ModelConfig) -> None:
    r"""Write a minimal safetensors: embed + expert weights of the MoE layers."""

    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros(config.vocab_size, config.hidden_size)
    }
    for layer in range(config.num_layers):
        if not config.is_sparse_layer(layer):
            continue
        for expert in range(config.moe.num_experts):
            for projection, shape in (
                ("gate_proj", (config.moe.moe_intermediate_size, config.hidden_size)),
                ("up_proj", (config.moe.moe_intermediate_size, config.hidden_size)),
                ("down_proj", (config.hidden_size, config.moe.moe_intermediate_size)),
            ):
                tensors[f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"] = (
                    torch.randn(shape)
                )
    save_file(tensors, str(directory / "model.safetensors"))


def test_next_config_sets_shared_expert_gate_and_top_k() -> None:
    source = _tiny_config(shared_expert=False, top_k=4, shared_expert_gate=False).to_dict()
    target = _next_config(
        source,
        top_k=2,
        shared_expert=True,
        shared_expert_gate=True,
        shared_expert_gate_init=2.0,
    )
    assert target["moe"]["num_experts_per_tok"] == 2
    assert target["moe"]["shared_expert"] is True
    assert target["moe"]["shared_expert_gate"] is True
    restored = ModelConfig.from_dict(target)
    assert restored.moe.shared_expert_gate is True
    assert restored.moe.shared_expert_gate_init == 2.0


def test_config_rejects_gate_without_shared_expert() -> None:
    import pytest

    with pytest.raises(ValueError):
        MoEConfig(num_experts=4, shared_expert=False, shared_expert_gate=True)
    with pytest.raises(ValueError):
        MoEConfig(
            num_experts=4,
            shared_expert=True,
            shared_expert_gate=True,
            shared_expert_skip_threshold=0.5,
            shared_expert_gate_init=float("nan"),
        )


def test_prototype_direction_is_unit_and_nonzero() -> None:
    weight = torch.randn(8, 16)
    direction = _prototype_direction(weight)
    assert direction.shape == (16,)
    assert torch.isfinite(direction).all()
    assert abs(float(direction.norm()) - 1.0) < 1e-4
    assert float(_prototype_direction(torch.zeros(8, 16)).norm()) == 0.0


def test_build_next_patch_averages_experts_and_adds_gate(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    source_config = _tiny_config(shared_expert=False, top_k=4, shared_expert_gate=False)
    _write_source_checkpoint(tmp_path, source_config)
    target_config = ModelConfig.from_dict(
        _next_config(source_config.to_dict(), top_k=2, shared_expert=True, shared_expert_gate=True)
    )

    patch = _build_next_patch(tmp_path, source_config, target_config)
    base = load_file(str(tmp_path / "model.safetensors"))
    for layer in (2, 3):
        prefix = f"model.layers.{layer}.mlp."
        for projection in ("gate_proj", "up_proj", "down_proj"):
            expected = torch.stack(
                [base[f"{prefix}experts.{expert}.{projection}.weight"] for expert in range(4)]
            ).mean(dim=0)
            assert torch.allclose(patch[f"{prefix}shared_expert.{projection}.weight"], expected)
        prototypes = patch[f"{prefix}expert_prototypes"]
        assert prototypes.shape == (4, source_config.hidden_size)
        assert float(prototypes.norm(dim=-1).min()) > 0.0
        assert torch.count_nonzero(patch[f"{prefix}expert_gain"]) == 0
        assert patch[f"{prefix}shared_gate.weight"].shape == (1, source_config.hidden_size)
        assert torch.count_nonzero(patch[f"{prefix}shared_gate.weight"]) == 0
        assert float(patch[f"{prefix}shared_gate.bias"][0]) == 2.0


def test_shared_gate_forward_and_skip() -> None:
    torch.manual_seed(0)
    mlp = MoEMLP(
        16,
        8,
        4,
        num_experts_per_tok=2,
        shared_expert=True,
        shared_expert_intermediate_size=8,
        shared_expert_gate=True,
        shared_expert_gate_init=2.0,
        shared_expert_skip_threshold=0.9,
    ).eval()
    with torch.no_grad():
        mlp.shared_gate.weight.zero_()
        mlp.shared_gate.bias.fill_(2.0)
    x = torch.randn(6, 16)
    with torch.no_grad():
        gate = torch.sigmoid(mlp.shared_gate(x))
        routed = mlp._routed_output(x)
        assert float(gate.max()) < 0.9
        assert torch.allclose(mlp(x), routed, atol=1e-6)
        mlp.shared_gate.bias.fill_(10.0)
        active = mlp(x)
        assert float(torch.sigmoid(mlp.shared_gate(x)).min()) > 0.9
        assert not torch.allclose(active, routed, atol=1e-5)


def test_dense_equivalent_fast_path_matches_per_expert() -> None:
    torch.manual_seed(0)
    mlp = MoEMLP(
        16,
        8,
        4,
        num_experts_per_tok=4,
        dense_equivalent_fast_path=True,
        dense_equivalent_min_tokens=1,
    ).eval()
    x = torch.randn(8, 16)
    with torch.no_grad():
        fast = mlp._routed_output(x)
        mlp.dense_equivalent_fast_path = False
        slow = mlp._routed_output(x)
    torch.testing.assert_close(fast, slow, atol=1e-4, rtol=1e-3)


def test_shared_expert_gate_load_plan_and_num_parameters() -> None:
    config = _tiny_config(shared_expert=True, top_k=2, shared_expert_gate=True)
    model = nexusForCausalLM(config)
    keys = set(model.state_dict())
    assert any("shared_gate.weight" in key for key in keys)
    assert any("shared_gate.bias" in key for key in keys)
    assert sum(param.numel() for param in model.parameters()) == config.num_parameters


def _make_mlp(**kwargs: object) -> MoEMLP:
    values: dict[str, object] = dict(
        hidden_size=16,
        intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=4,
        dense_equivalent_fast_path=True,
        dense_equivalent_min_tokens=1,
    )
    values.update(kwargs)
    return MoEMLP(
        int(values.pop("hidden_size")),
        int(values.pop("intermediate_size")),
        int(values.pop("num_experts")),
        **values,  # type: ignore[arg-type]
    )


def test_dense_equivalent_not_used_for_expert_choice() -> None:
    torch.manual_seed(0)
    mlp = _make_mlp(route_mode="expert_choice", expert_choice_capacity_factor=4.0)
    x = torch.randn(8, 16)
    with torch.no_grad():
        fast = mlp._routed_output(x)
        mlp.dense_equivalent_fast_path = False
        slow = mlp._routed_output(x)
    torch.testing.assert_close(fast, slow, atol=1e-4, rtol=1e-3)


def test_dense_equivalent_not_used_for_group_limited() -> None:
    torch.manual_seed(0)
    mlp = _make_mlp(route_mode="group_limited", group_size=2, num_experts_per_tok=2)
    x = torch.randn(8, 16)
    with torch.no_grad():
        fast = mlp._routed_output(x)
        mlp.dense_equivalent_fast_path = False
        slow = mlp._routed_output(x)
    torch.testing.assert_close(fast, slow, atol=1e-4, rtol=1e-3)


def test_next_config_rejects_gate_without_shared_expert() -> None:
    import pytest

    with pytest.raises(ValueError):
        _next_config({}, top_k=2, shared_expert=False, shared_expert_gate=True)
    with pytest.raises(ValueError):
        _next_config(
            {},
            top_k=2,
            shared_expert=True,
            shared_expert_gate=False,
            shared_expert_skip_threshold=0.5,
        )


def test_next_patch_loaded_without_shared_expert(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from model.loading import _open_hf_safetensors_merged

    save_file(
        {"model.embed_tokens.weight": torch.zeros(8, 16)},
        str(tmp_path / "model.safetensors"),
    )
    proto = torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16)
    save_file(
        {"model.layers.2.mlp.expert_prototypes": proto},
        str(tmp_path / "next_moe.safetensors"),
    )
    cfg = ModelConfig(
        vocab_size=8,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=8,
        max_context_length=16,
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            dense_layers=[0, 1],
            shared_expert=False,
        ),
    )
    path = (tmp_path / "model.safetensors").resolve()
    with _open_hf_safetensors_merged(path, cfg) as merged:
        got = merged.get_tensor("model.layers.2.mlp.expert_prototypes")
    assert torch.equal(got, proto)
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "next"
    source_config = _tiny_config(shared_expert=False, top_k=4, shared_expert_gate=False)
    _write_source_checkpoint(source_dir, source_config)
    (source_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    patch_path = inject_next_checkpoint(
        source_dir, target_dir, top_k=2, shared_expert=True, shared_expert_gate=True
    )
    assert patch_path == target_dir / _NEXT_PATCH_FILENAME
    assert patch_path.is_file()

    target_config = ModelConfig.from_json(target_dir / "config.json")
    assert target_config.moe.shared_expert is True
    assert target_config.moe.shared_expert_gate is True
    assert target_config.moe.num_experts_per_tok == 2
    assert (target_dir / "model.safetensors").is_file()
    assert (target_dir / "tokenizer.json").is_file()
    manifest = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["patch"] == _NEXT_PATCH_FILENAME
    assert manifest["next"]["top_k"] == 2

    neutral_dir = tmp_path / "neutral"
    inject_next_checkpoint(source_dir, neutral_dir, top_k=2)
    neutral = ModelConfig.from_json(neutral_dir / "config.json")
    assert neutral.moe.shared_expert is False
    assert neutral.moe.shared_expert_gate is False

    assert ModelConfig.from_json(source_dir / "config.json") == source_config


def test_dense_equivalent_mixed_dtype() -> None:
    torch.manual_seed(0)
    mlp = MoEMLP(16, 8, 4, num_experts_per_tok=4, dense_equivalent_min_tokens=1)
    mlp = mlp.to(torch.bfloat16).eval()
    x = torch.randn(8, 16)
    with torch.no_grad():
        out = mlp._routed_output(x)
    assert out.dtype == torch.float32


def test_shared_gate_skip_mixed_dtype() -> None:
    torch.manual_seed(0)
    mlp = MoEMLP(
        16,
        8,
        4,
        num_experts_per_tok=2,
        shared_expert=True,
        shared_expert_intermediate_size=8,
        shared_expert_gate=True,
        shared_expert_skip_threshold=0.9,
    )
    mlp = mlp.to(torch.bfloat16).eval()
    with torch.no_grad():
        mlp.shared_gate.weight.zero_()
        mlp.shared_gate.bias.fill_(2.0)
    x = torch.randn(6, 16)
    with torch.no_grad():
        out = mlp(x)
    assert out.dtype == torch.float32
    assert out.shape == x.shape


def test_shared_gate_skip_3d() -> None:
    torch.manual_seed(0)
    mlp = MoEMLP(
        16,
        8,
        4,
        num_experts_per_tok=2,
        shared_expert=True,
        shared_expert_intermediate_size=8,
        shared_expert_gate=True,
        shared_expert_skip_threshold=0.9,
    ).eval()
    with torch.no_grad():
        mlp.shared_gate.weight.zero_()
        mlp.shared_gate.bias.fill_(2.0)
    x = torch.randn(2, 3, 16)
    with torch.no_grad():
        out = mlp(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
