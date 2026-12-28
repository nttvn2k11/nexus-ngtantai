from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    RecencyConfig,
    TrainingConfig,
    load_config,
    nexusConfig,
)
from model.core.model import nexusForCausalLM


def test_colab_pilot_sample_config_loads_and_builds() -> None:
    root = Path(__file__).parents[1]
    config = load_config(root / "configs" / "colab-pilot.yaml")
    assert config.model.num_layers == 8
    assert config.model.moe.dense_layers == tuple(range(8))
    assert config.model.attention.scoring == "lens_dot"
    model = nexusForCausalLM(config.model)
    assert sum(parameter.numel() for parameter in model.parameters()) == config.model.num_parameters


def test_shipped_config_loads_with_the_documented_parameter_count() -> None:
    root = Path(__file__).parents[1]
    config = load_config(root / "nexus" / "tiny_aya.yaml")
    assert config.model.num_parameters == 3_349_227_520
    assert config.model.num_layers == 36
    assert config.model.moe.dense_layers == tuple(range(36))


def test_config_round_trip() -> None:
    config = load_config(Path(__file__).parents[1] / "nexus" / "tiny_aya.yaml")
    restored = type(config).from_dict(config.to_dict())
    assert restored == config


def test_nexus_schema_config_json() -> None:
    config = ModelConfig.from_json(Path(__file__).parents[1] / "nexus" / "config.json")
    assert config.num_layers == 24
    assert config.intermediate_size == 11264
    assert config.shared_kv_heads == 4
    assert config.max_context_length == 131072
    assert config.moe.num_experts == 8
    assert config.moe.num_experts_per_tok == 4
    assert config.moe.moe_intermediate_size == 1408
    assert config.moe.dense_layers == (0,)
    assert config.moe.normalize_expert_weights is True
    assert config.moe.prototype_repulsion_coef == 0.001
    assert config.recency.mode == "log_distance"
    assert config.attention.key_lens is True
    assert not config.is_sparse_layer(0)
    assert all(config.is_sparse_layer(index) for index in range(1, config.num_layers))


def test_phase_based_moe_routing_round_trip() -> None:
    config = ModelConfig.from_json(Path(__file__).parents[1] / "nexus" / "config.json")
    raw = config.to_dict()
    raw["moe"] = dict(raw["moe"])
    raw["moe"]["num_experts_per_tok"] = None
    raw["moe"]["encode_active_fraction"] = 0.25
    raw["moe"]["decode_active_fraction"] = 0.5
    restored = ModelConfig.from_dict(raw)
    assert restored.moe.num_experts_per_tok is None
    assert restored.moe.encode_active_fraction == 0.25
    assert restored.moe.decode_active_fraction == 0.5


def test_dense_config_mapping() -> None:
    config = ModelConfig.from_dict(
        {
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_layers": 2,
            "num_attention_heads": 4,
            "shared_kv_heads": 2,
            "head_dimension": 8,
            "max_context_length": 128,
            "tie_embeddings": True,
            "moe": {"dense_layers": (0, 1)},
        }
    )
    assert config.tie_embeddings is True
    assert config.moe.dense_layers == (0, 1)
    assert not any(config.is_sparse_layer(index) for index in range(config.num_layers))


def test_nexus_schema_rejects_foreign_fields() -> None:
    with pytest.raises(TypeError):
        ModelConfig.from_dict(
            {
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 128,
            }
        )


def test_shipped_cache_configuration_rejects_invalid_values() -> None:
    for create_config in (
        lambda: RecencyConfig(mode="yarn"),
        lambda: RecencyConfig(rate_init=0.0),
        lambda: RecencyConfig(rate_max=0.0),
        lambda: RecencyConfig(rate_init=4.0, rate_max=2.0),
        lambda: RecencyConfig(trainable=cast(bool, "yes")),
    ):
        try:
            create_config()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid recency configuration was accepted")
    try:
        InferenceConfig(kv_cache_quantization="bf16")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid KV cache quantization was accepted")


def test_inference_kv_cache_quantization_accepts_fp2() -> None:
    r"""
    fp2 is a first-class KV cache format, not dead code in the cache.

    The config checks the name and stores it as given; the engine lowercases it
    when building the cache.
    """

    for name in ("none", "int8", "fp4", "e2m1", "fp2", "FP2"):
        assert InferenceConfig(kv_cache_quantization=name).kv_cache_quantization == name


def test_inference_device_config_is_validated() -> None:
    assert InferenceConfig(device="cpu").device == "cpu"
    for device in ("cuda", "mps", "auto", None):
        InferenceConfig(device=device)
    for device in ("tpu", "xpu"):
        try:
            InferenceConfig(device=device)
        except ValueError:
            continue
        raise AssertionError("unsupported device was accepted")


def test_training_controls_round_trip_through_a_mapping() -> None:
    config = nexusConfig.from_dict(
        {
            "model": {
                "vocab_size": 32,
                "hidden_size": 8,
                "num_layers": 1,
                "num_attention_heads": 2,
                "shared_kv_heads": 1,
                "head_dimension": 4,
                "intermediate_size": 8,
                "max_context_length": 64,
            },
            "training": {
                "max_steps": 4,
                "warmup_steps": 1,
                "save_final_checkpoint": False,
                "max_batches_per_epoch": 8,
            },
        }
    )
    assert config.training.save_final_checkpoint is False
    assert config.training.max_batches_per_epoch == 8
    restored = nexusConfig.from_dict(config.to_dict())
    assert restored == config


def test_training_config_rejects_invalid_accumulation_controls() -> None:
    for create in (
        lambda: TrainingConfig(max_batches_per_epoch=0),
        lambda: TrainingConfig(max_batches_per_epoch=-3),
        lambda: TrainingConfig(max_batches_per_epoch=cast(int, 1.5)),
        lambda: TrainingConfig(save_final_checkpoint=cast(bool, None)),
        lambda: TrainingConfig(batch_size=0),
        lambda: TrainingConfig(gradient_accumulation_steps=0),
        lambda: TrainingConfig(sequence_length=0),
        lambda: TrainingConfig(seed=-1),
        lambda: TrainingConfig(num_workers=-1),
        lambda: TrainingConfig(learning_rate=float("inf")),
    ):
        with pytest.raises((TypeError, ValueError)):
            create()
    assert TrainingConfig(max_batches_per_epoch=None).max_batches_per_epoch is None


def test_speed_preset_defaults_to_off_and_rejects_unknown_names() -> None:
    r"""
    A speed preset is a run-time choice, not default behavior.

    It changes precision, ``compile``, and checkpointing, so a configuration that
    says nothing must run exactly as it did before the preset -- and a mistyped
    name must be rejected at config load rather than silently falling back to a
    different preset.
    """

    assert TrainingConfig().speed_preset == "off"
    assert TrainingConfig(speed_preset="auto").speed_preset == "auto"
    assert TrainingConfig(speed_preset="single_gpu_bf16").speed_preset == "single_gpu_bf16"
    with pytest.raises(ValueError, match="unsupported training speed_preset"):
        TrainingConfig(speed_preset="turbo")
    with pytest.raises(TypeError):
        TrainingConfig(speed_preset=cast(str, True))


def test_config_rejects_nonfinite_and_unknown_values() -> None:
    for create in (
        lambda: AttentionConfig(softmax_scale=float("nan")),
        lambda: InferenceConfig(max_batch_size=True),
        lambda: ModelConfig(
            vocab_size=16,
            hidden_size=8,
            num_layers=1,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=0,
            intermediate_size=8,
            max_context_length=16,
        ),
    ):
        try:
            create()
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid configuration was accepted")
    try:
        nexusConfig.from_dict({"model": {}, "trainning": {}})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown top-level configuration was accepted")
