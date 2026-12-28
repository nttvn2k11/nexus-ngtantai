r"""Tests for saving, loading, resolving, and converting checkpoints."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn

from model.attention import LensAttention
from model.config import ModelConfig, MoEConfig
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer
from model.loading import (
    HFSafetensorsInspection,
    inspect_hf_nexus_moe_safetensors,
    load_hf_nexus_moe_safetensors,
)
from training import checkpoint as checkpoint_module
from training.checkpoint import (
    CheckpointManager,
    CheckpointMetadata,
    _resolve_checkpoint,
    convert_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from training.checkpoint_metadata import _model_config
from training.trainer.trainer import build_scheduler


def _first_layer_qkv_weight(model: nexusForCausalLM) -> torch.Tensor:
    layer = cast(DecoderLayer, model.transformer.layers[0])
    attention = cast(LensAttention, layer.attention.attention)
    return attention.qkv_proj.weight


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=128,
        moe=MoEConfig(num_experts=4),
    )


def _nexus_tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=16,
        hidden_size=8,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=4,
        intermediate_size=16,
        max_context_length=64,
        tie_embeddings=False,
        moe=MoEConfig(
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            expert_layer_step=1,
            dense_layers=(0,),
        ),
    )


def _nexus_schema_config() -> dict[str, object]:
    r"""A nexus-schema config that a checkpoint directory ships alongside its weights."""

    return {
        "vocab_size": 16,
        "hidden_size": 8,
        "num_layers": 2,
        "num_attention_heads": 2,
        "shared_kv_heads": 1,
        "head_dimension": 4,
        "intermediate_size": 16,
        "max_context_length": 64,
        "tie_embeddings": False,
        "recency": {"mode": "log_distance", "rate_init": 0.5, "rate_max": 32.0},
        "moe": {
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 8,
            "expert_layer_step": 1,
            "dense_layers": [0],
            "normalize_expert_weights": True,
            "prototype_repulsion_coef": 0.001,
        },
    }


def _write_nexus_safetensors(
    path: Path,
    config: ModelConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    from safetensors.torch import save_file

    source = nexusForCausalLM(config).to(dtype=torch.bfloat16).state_dict()
    tensors: dict[str, torch.Tensor] = {
        "lm_head.weight": source["lm_head.weight"].clone(),
        "model.embed_tokens.weight": source["embed_tokens.weight"].clone(),
        "model.norm.weight": source["norm.weight"].clone(),
    }
    expected = {
        "lm_head.weight": source["lm_head.weight"].clone(),
        "embed_tokens.weight": source["embed_tokens.weight"].clone(),
        "norm.weight": source["norm.weight"].clone(),
    }
    for layer_index in range(config.num_layers):
        source_prefix = f"model.layers.{layer_index}"
        target_prefix = f"transformer.layers.{layer_index}"
        direct_tensors = [
            ("input_layernorm.weight", "attention.input_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_norm.weight"),
            ("self_attn.o_proj.weight", "attention.attention.o_proj.weight"),
            ("self_attn.key_lens", "attention.attention.key_lens"),
            ("self_attn.lens_gate", "attention.attention.lens_gate"),
            ("self_attn.log_temperature", "attention.attention.log_temperature"),
            ("self_attn.recency.rate", "attention.attention.recency.rate"),
            ("attention_residual_scale.scale", "attention.residual_scale.scale"),
            ("ffn_residual_scale.scale", "ffn_residual_scale.scale"),
        ]
        if config.attention_bias:
            direct_tensors.append(("self_attn.o_proj.bias", "attention.attention.o_proj.bias"))
        for source_name, target_name in direct_tensors:
            source_key = f"{source_prefix}.{source_name}"
            target_key = f"{target_prefix}.{target_name}"
            if target_key not in source:
                continue
            tensors[source_key] = source[target_key].clone()
            expected[target_key] = source[target_key].clone()
        query_width = config.num_attention_heads * config.head_dimension
        kv_width = config.kv_dimension
        attention_components = ["weight", "bias"] if config.attention_bias else ["weight"]
        for component in attention_components:
            qkv = source[f"{target_prefix}.attention.attention.qkv_proj.{component}"]
            q = qkv[:query_width]
            k = qkv[query_width : query_width + kv_width]
            v = qkv[query_width + kv_width :]
            for projection, value in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
                tensors[f"{source_prefix}.self_attn.{projection}.{component}"] = value.clone()
            expected[f"{target_prefix}.attention.attention.qkv_proj.{component}"] = qkv.clone()
        mlp_components = ["weight", "bias"] if config.mlp_bias else ["weight"]
        if config.is_sparse_layer(layer_index):
            tensors[f"{source_prefix}.mlp.expert_prototypes"] = source[
                f"{target_prefix}.mlp.expert_prototypes"
            ].clone()
            tensors[f"{source_prefix}.mlp.expert_gain"] = source[
                f"{target_prefix}.mlp.expert_gain"
            ].clone()
            expected[f"{target_prefix}.mlp.expert_prototypes"] = source[
                f"{target_prefix}.mlp.expert_prototypes"
            ].clone()
            expected[f"{target_prefix}.mlp.expert_gain"] = source[
                f"{target_prefix}.mlp.expert_gain"
            ].clone()
            for expert_index in range(config.moe.num_experts):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    for component in mlp_components:
                        target_key = (
                            f"{target_prefix}.mlp.experts.{expert_index}.{projection}.{component}"
                        )
                        source_key = (
                            f"{source_prefix}.mlp.experts.{expert_index}.{projection}.{component}"
                        )
                        tensors[source_key] = source[target_key].clone()
                        expected[target_key] = source[target_key].clone()
        else:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for component in mlp_components:
                    target_key = f"{target_prefix}.mlp.{projection}.{component}"
                    source_key = f"{source_prefix}.mlp.{projection}.{component}"
                    tensors[source_key] = source[target_key].clone()
                    expected[target_key] = source[target_key].clone()
    save_file(tensors, str(path), metadata={"format": "pt"})
    return tensors, expected


def test_checkpoint_save_and_load(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    assert path.exists()
    restored = nexusForCausalLM(_tiny_config())
    result = load_checkpoint(restored, path=path)
    assert result.metadata.step == 1
    assert restored.parameter_count() == model.parameter_count()


def test_checkpoint_manager_save_and_load(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    manager = CheckpointManager(tmp_path)
    path = manager.save(model, step=2)
    assert path.exists()
    restored = nexusForCausalLM(_tiny_config())
    result = manager.load(restored, path=path)
    assert result.metadata.step == 2


def test_load_checkpoint_rejects_a_mismatched_architecture(tmp_path: Path) -> None:
    r"""Same tensor shapes, different routing configuration: ``strict=True`` doesn't catch it."""

    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    mismatched = replace(_tiny_config(), moe=MoEConfig(num_experts=4, prototype_repulsion_coef=0.5))
    with pytest.raises(ValueError, match="does not match the model it was loaded into"):
        load_checkpoint(nexusForCausalLM(mismatched), path=path)


def test_checkpoint_metadata_extra() -> None:
    meta = CheckpointMetadata(step=2, epoch=1.0, tokens_seen=100, extra={"key": "value"})
    assert meta.extra == {"key": "value"}


def test_resolve_checkpoint_accepts_file(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    assert _resolve_checkpoint(path) == path


def test_resolve_checkpoint_accepts_directory(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    assert _resolve_checkpoint(tmp_path) == path


def test_resolve_checkpoint_no_match(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _resolve_checkpoint(tmp_path / "missing")


def test_convert_pytorch(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    out = tmp_path / "out.pt"
    result = convert_checkpoint(path, out, target_format="pytorch")
    assert out.exists()
    assert result["format"] == "pytorch"


def test_load_checkpoint_function(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    restored = nexusForCausalLM(_tiny_config())
    result = load_checkpoint(restored, path=path)
    assert result.metadata.step == 1
    assert restored.parameter_count() == model.parameter_count()


def test_load_checkpoint_targets_the_model_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A resume must not serially restore the state onto the device of the saver.

    ``torch.load`` defaults to the device recorded in the file. When resuming on
    multiple GPUs, those devices are cuda:0 for every rank, so rank 1 writes the
    weights and optimizer state into the wrong allocator and never returns the
    memory; rank 0 then runs out of memory mid-run.
    """

    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    restored = nexusForCausalLM(_tiny_config())
    seen: list[Any] = []
    real_load = checkpoint_module._torch_load

    def spy(load_path: Any, map_location: Any = None, *, trusted: bool = False) -> Any:
        seen.append(map_location)
        return real_load(load_path, map_location=map_location, trusted=trusted)

    monkeypatch.setattr(checkpoint_module, "_torch_load", spy)
    load_checkpoint(restored, path=path)

    expected = next(restored.parameters()).device
    assert seen, "no checkpoint file was loaded"
    assert all(location == expected for location in seen), seen

    seen.clear()
    load_checkpoint(restored, path=path, map_location="cpu")
    assert seen and all(location == "cpu" for location in seen), seen


def test_load_checkpoint_drops_legacy_fast_aliases(tmp_path: Path) -> None:
    config = _tiny_config()
    source = nexusForCausalLM(config).state_dict()
    legacy = dict(source)
    legacy.update(
        {
            "transformer.layers.0.attention._fast_input_norm.weight": source[
                "transformer.layers.0.attention.input_norm.weight"
            ],
            "transformer.layers.0.attention._fast_attention.qkv_proj.weight": source[
                "transformer.layers.0.attention.attention.qkv_proj.weight"
            ],
            "transformer.layers.0._fast_post_norm.weight": source[
                "transformer.layers.0.post_attention_norm.weight"
            ],
            "transformer.layers.0._fast_mlp.expert_prototypes": source[
                "transformer.layers.0.mlp.expert_prototypes"
            ],
            "transformer.layers.1._fast_mlp.expert_prototypes": source[
                "transformer.layers.1.mlp.expert_prototypes"
            ],
        }
    )
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model": legacy}, checkpoint)
    restored = nexusForCausalLM(config)
    load_checkpoint(restored, path=checkpoint)
    for key, value in source.items():
        torch.testing.assert_close(restored.state_dict()[key], value)


def test_convert_checkpoint_to_safetensors_has_no_alias_storage(tmp_path: Path) -> None:
    from safetensors import safe_open

    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    output = tmp_path / "converted.safetensors"
    result = convert_checkpoint(path, output, target_format="safetensors")
    assert result["format"] == "safetensors"
    with safe_open(output, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
    assert not any("_fast_" in key for key in keys)


def test_load_hf_nexus_moe_safetensors(tmp_path: Path) -> None:
    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors, expected = _write_nexus_safetensors(checkpoint, config)
    model = nexusForCausalLM(config)
    qkv_parameter = _first_layer_qkv_weight(model)
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert inspection.is_compatible
    assert set(inspection.target_keys) == set(model.state_dict())
    assert set(inspection.source_keys) == set(tensors)
    result = load_hf_nexus_moe_safetensors(model, checkpoint)
    assert _first_layer_qkv_weight(model) is qkv_parameter
    assert qkv_parameter.dtype == torch.float32
    assert len(result.loaded_target_keys) == len(inspection.target_keys)
    assert result.metadata == {"format": "pt"}
    state = model.state_dict()
    for key, value in expected.items():
        torch.testing.assert_close(state[key], value.to(dtype=state[key].dtype))
    assert not any("_fast_" in key for key in state)
    output = model(torch.tensor([[1, 2, 3]]), output_router_logits=True)
    assert output.logits.shape == (1, 3, config.vocab_size)
    assert output.router_logits is not None


def test_hf_nexus_moe_loader_tolerates_a_checkpoint_without_a_route_bias(
    tmp_path: Path,
) -> None:
    r"""
    The router bias is a buffer, so its source is optional.

    Balancing without aux-loss keeps a persistent bias buffer per expert. An
    external checkpoint doesn't carry it, and a plan that treats it as a required
    source has been rejecting checkpoints outright -- i.e. every MoE model with
    route bias enabled, which is every released MoE configuration. The buffer then
    keeps whatever value ``route_bias_init`` gave it.
    """

    from safetensors.torch import save_file

    config = replace(
        _nexus_tiny_config(),
        moe=MoEConfig(
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            expert_layer_step=1,
            dense_layers=(0,),
            route_bias_enable=True,
        ),
    )
    checkpoint = tmp_path / "model.safetensors"
    tensors, _ = _write_nexus_safetensors(checkpoint, config)
    assert "model.layers.1.mlp.route_bias" not in tensors
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})

    model = nexusForCausalLM(config)
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert inspection.is_compatible
    result = load_hf_nexus_moe_safetensors(model, checkpoint)
    assert "transformer.layers.1.mlp.route_bias" not in result.loaded_target_keys
    torch.testing.assert_close(
        model.state_dict()["transformer.layers.1.mlp.route_bias"],
        torch.zeros(config.moe.num_experts, dtype=torch.float32),
    )


def test_hf_nexus_moe_loader_restores_a_route_bias_buffer(tmp_path: Path) -> None:
    r"""A checkpoint that carries bias restores it into the buffer."""

    from safetensors.torch import save_file

    config = replace(
        _nexus_tiny_config(),
        moe=MoEConfig(
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            expert_layer_step=1,
            dense_layers=(0,),
            route_bias_enable=True,
        ),
    )
    checkpoint = tmp_path / "model.safetensors"
    tensors, _ = _write_nexus_safetensors(checkpoint, config)
    bias = torch.tensor([0.25, -0.5], dtype=torch.float32)
    tensors["model.layers.1.mlp.route_bias"] = bias
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})

    model = nexusForCausalLM(config)
    load_hf_nexus_moe_safetensors(model, checkpoint)
    restored = model.state_dict()["transformer.layers.1.mlp.route_bias"]
    assert restored.dtype == torch.float32
    torch.testing.assert_close(restored, bias)


def test_hf_nexus_moe_inspection_reads_a_checkpoint_without_metadata(tmp_path: Path) -> None:
    r"""A safetensors file written without metadata reads back as ``None``."""

    from safetensors.torch import save_file

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors, _ = _write_nexus_safetensors(checkpoint, config)
    save_file(tensors, str(checkpoint))
    model = nexusForCausalLM(config)
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert inspection.metadata == {}
    assert inspection.is_compatible
    load_hf_nexus_moe_safetensors(model, checkpoint)


def test_nexus_model_from_checkpoint(tmp_path: Path) -> None:
    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    _, expected = _write_nexus_safetensors(checkpoint, config)
    (tmp_path / "config.json").write_text(
        json.dumps(_nexus_schema_config()),
        encoding="utf-8",
    )
    model = nexusForCausalLM.from_checkpoint(tmp_path)
    assert next(model.parameters()).dtype == torch.bfloat16
    state = model.state_dict()
    for key, value in expected.items():
        torch.testing.assert_close(state[key], value.to(dtype=state[key].dtype))
    output = model(torch.tensor([[1, 2, 3]]), output_router_logits=True)
    assert output.logits.shape == (1, 3, config.vocab_size)


def test_hf_nexus_moe_loader_validates_keys_before_mutation(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors, _ = _write_nexus_safetensors(checkpoint, config)
    missing_key = "model.layers.1.mlp.experts.1.up_proj.weight"
    tensors.pop(missing_key)
    tensors["model.unknown"] = torch.zeros(1, dtype=torch.bfloat16)
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})
    model = nexusForCausalLM(config)
    before = _first_layer_qkv_weight(model).detach().clone()
    with pytest.raises(ValueError, match="key mismatch"):
        load_hf_nexus_moe_safetensors(model, checkpoint)
    torch.testing.assert_close(_first_layer_qkv_weight(model), before)


def test_hf_nexus_moe_loader_fuses_qkv_biases(tmp_path: Path) -> None:
    config = replace(
        _nexus_tiny_config(),
        attention_bias=True,
        mlp_bias=True,
    )
    checkpoint = tmp_path / "model.safetensors"
    _, expected = _write_nexus_safetensors(checkpoint, config)
    model = nexusForCausalLM(config)
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert inspection.is_compatible
    load_hf_nexus_moe_safetensors(model, checkpoint)
    for key, value in expected.items():
        torch.testing.assert_close(
            model.state_dict()[key],
            value.to(dtype=model.state_dict()[key].dtype),
        )


def test_hf_nexus_moe_loader_rejects_mixed_dtypes(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors, _ = _write_nexus_safetensors(checkpoint, config)
    tensors["model.layers.1.mlp.experts.1.up_proj.weight"] = tensors[
        "model.layers.1.mlp.experts.1.up_proj.weight"
    ].float()
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})
    model = nexusForCausalLM(config)
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_hf_nexus_moe_safetensors(model, checkpoint)


def test_hf_nexus_moe_loader_detects_checkpoint_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from safetensors.torch import save_file

    import model.loading as loading_module

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    _, _ = _write_nexus_safetensors(checkpoint, config)
    replacement_tensors, _ = _write_nexus_safetensors(replacement, config)
    replacement_tensors["model.norm.weight"] = replacement_tensors["model.norm.weight"].float()
    replacement_tensors["replacement.marker"] = torch.zeros(1024, dtype=torch.bfloat16)
    save_file(replacement_tensors, str(replacement), metadata={"format": "pt"})
    original_inspection = loading_module.inspect_hf_nexus_moe_safetensors

    def inspect_then_replace(
        model: nexusForCausalLM,
        path: Path,
    ) -> HFSafetensorsInspection:
        inspection = original_inspection(model, path)
        replacement.replace(checkpoint)
        return inspection

    monkeypatch.setattr(
        loading_module,
        "inspect_hf_nexus_moe_safetensors",
        inspect_then_replace,
    )
    model = nexusForCausalLM(config)
    before = _first_layer_qkv_weight(model).detach().clone()
    with pytest.raises(RuntimeError, match="changed after preflight"):
        load_hf_nexus_moe_safetensors(model, checkpoint)
    torch.testing.assert_close(_first_layer_qkv_weight(model), before)


def test_from_checkpoint_rejects_invalid_dtype_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported model dtype"):
        nexusForCausalLM.from_checkpoint(
            tmp_path / "missing.safetensors",
            dtype="not-a-dtype",
        )


def test_from_checkpoint_reads_a_written_nexus_checkpoint(tmp_path: Path) -> None:
    r"""A checkpoint directory round-trips correctly: the config and the weights, and both of them,
    match."""

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    _, expected = _write_nexus_safetensors(checkpoint, config)
    (tmp_path / "config.json").write_text(
        json.dumps(_nexus_schema_config()),
        encoding="utf-8",
    )
    with torch.device("meta"):
        model = nexusForCausalLM(ModelConfig.from_json(tmp_path / "config.json"))
    inspection = inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert inspection.is_compatible
    assert set(inspection.target_keys) == set(expected)


class _WrapperModule(nn.Module):
    r"""Mimics DDP: the wrapped module is hidden and attributes are not forwarded."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)


def test_model_config_survives_wrapper(tmp_path: Path) -> None:
    config = _tiny_config()
    model = nexusForCausalLM(config)
    assert _model_config(_WrapperModule(model)) == config.to_dict()
    path = save_checkpoint(_WrapperModule(model), checkpoint_dir=tmp_path, step=1)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_config"]["vocab_size"] == config.vocab_size


def test_save_checkpoint_records_epoch_and_tokens(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(
        model,
        checkpoint_dir=tmp_path,
        step=7,
        epoch=3,
        tokens_seen=4096,
        extra={"global_step": 7},
    )
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["step"] == 7
    assert metadata["epoch"] == 3.0
    assert metadata["tokens_seen"] == 4096
    assert metadata["extra"] == {"global_step": 7}


def test_save_checkpoint_keeps_explicit_metadata_counters(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(
        model,
        checkpoint_dir=tmp_path,
        step=2,
        epoch=1,
        tokens_seen=10,
        metadata=CheckpointMetadata(epoch=1.5, tokens_seen=99),
    )
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["epoch"] == 1.5
    assert metadata["tokens_seen"] == 99


def test_load_checkpoint_round_trips_native_artifacts(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_scheduler(optimizer, max_steps=10, warmup_steps=1)
    model(torch.tensor([[1, 2, 3]])).logits.sum().backward()
    optimizer.step()
    scheduler.step()
    path = save_checkpoint(
        model,
        checkpoint_dir=tmp_path,
        step=1,
        optimizer=optimizer,
        scheduler=scheduler,
        sequence_length=8,
        seed=11,
    )
    restored = nexusForCausalLM(_tiny_config())
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    restored_scheduler = build_scheduler(restored_optimizer, max_steps=10, warmup_steps=1)
    result = load_checkpoint(
        restored,
        path=path,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
    )
    assert result.optimizer_state_dict is not None
    assert result.scheduler_state_dict is not None
    assert restored_scheduler.last_epoch == scheduler.last_epoch
    assert result.metadata.seed == 11
    assert result.metadata.sequence_length == 8
    for key, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)


def test_checkpoint_round_trips_training_state(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng_state = torch.get_rng_state().clone()
    path = save_checkpoint(
        model,
        checkpoint_dir=tmp_path,
        step=3,
        optimizer=optimizer,
        training_state={"torch_rng_state": rng_state, "total_loss": 12.5, "total_tokens": 10},
        extra={"batches_in_epoch": 7},
    )
    assert (path / "training_state.pt").exists()
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["extra"]["training_state_file"] == "training_state.pt"
    assert metadata["extra"]["batches_in_epoch"] == 7

    restored = nexusForCausalLM(_tiny_config())
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    result = load_checkpoint(restored, path=path, optimizer=restored_optimizer)
    assert result.training_state is not None
    assert torch.equal(result.training_state["torch_rng_state"], rng_state)
    assert result.training_state["total_loss"] == 12.5
    assert result.training_state["total_tokens"] == 10
    assert load_checkpoint(restored, path=path, load_training_state=False).training_state is None


def test_file_checkpoint_round_trips_training_state(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    rng_state = torch.get_rng_state().clone()
    path = save_checkpoint(
        model,
        path=tmp_path / "model.pt",
        step=1,
        training_state={"torch_rng_state": rng_state},
    )
    result = load_checkpoint(nexusForCausalLM(_tiny_config()), path=path)
    assert result.training_state is not None
    assert torch.equal(result.training_state["torch_rng_state"], rng_state)


def test_checkpoint_without_training_state_loads_cleanly(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    path = save_checkpoint(model, checkpoint_dir=tmp_path, step=1)
    assert not (path / "training_state.pt").exists()
    result = load_checkpoint(nexusForCausalLM(_tiny_config()), path=path)
    assert result.training_state is None


class _Unpicklable:
    r"""Only a trustworthy load may rebuild this object."""

    def __init__(self, value: int) -> None:
        self.value = value


def test_load_checkpoint_refuses_unsafe_pickle_by_default(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    checkpoint = tmp_path / "payload.pt"
    torch.save({"model": model.state_dict(), "extra": _Unpicklable(7)}, checkpoint)
    restored = nexusForCausalLM(_tiny_config())
    with pytest.raises(RuntimeError, match="could not be loaded with weights_only"):
        load_checkpoint(restored, path=checkpoint)


def test_load_checkpoint_allows_explicitly_trusted_pickle(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    checkpoint = tmp_path / "payload.pt"
    torch.save({"model": model.state_dict(), "extra": _Unpicklable(7)}, checkpoint)
    restored = nexusForCausalLM(_tiny_config())
    result = load_checkpoint(restored, path=checkpoint, trusted=True)
    assert cast(Any, result.model_state_dict) is not None
    for key, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)


def test_manager_load_accepts_trusted_flag(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_config())
    manager = CheckpointManager(tmp_path)
    path = manager.save(model, step=1, epoch=1, tokens_seen=8)
    restored = nexusForCausalLM(_tiny_config())
    result = manager.load(restored, path=path, trusted=True)
    assert result.metadata.epoch == 1.0
    assert result.metadata.tokens_seen == 8


def test_prune_keeps_real_checkpoints_and_ignores_interrupted_saves(tmp_path: Path) -> None:
    r"""
    An interrupted save's staging directory is not a checkpoint.

    The orphan has a ``metadata.json`` because the crash happened after the
    metadata was written, and it is newer than every real checkpoint. Counting it
    in would let the unpublished directory delete a real checkpoint to free up
    space for it -- retention broken exactly in the crash case it exists to protect.
    """
    manager = CheckpointManager(tmp_path, keep_last_n=2)
    for index in range(1, 4):
        target = tmp_path / f"checkpoint-{index:08d}"
        target.mkdir(parents=True)
        (target / "metadata.json").write_text("{}", encoding="utf-8")
    orphan = tmp_path / ".checkpoint-00000004.abc123"
    orphan.mkdir()
    (orphan / "metadata.json").write_text("{}", encoding="utf-8")
    backup = tmp_path / ".checkpoint-00000003.old-99"
    backup.mkdir()
    (backup / "metadata.json").write_text("{}", encoding="utf-8")

    manager.prune()

    surviving = sorted(item.name for item in tmp_path.iterdir())
    assert surviving == [
        ".checkpoint-00000003.old-99",
        ".checkpoint-00000004.abc123",
        "checkpoint-00000002",
        "checkpoint-00000003",
    ]


def test_non_main_ranks_do_not_leave_staging_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Only the writing side needs somewhere to stage."""
    import training.checkpoint as checkpoint_module

    monkeypatch.setattr(checkpoint_module, "is_main_process", lambda: False)
    manager = CheckpointManager(tmp_path / "run", keep_last_n=1)
    manager.save(nn.Linear(2, 2), step=1)
    assert not (tmp_path / "run").exists() or list((tmp_path / "run").iterdir()) == []
