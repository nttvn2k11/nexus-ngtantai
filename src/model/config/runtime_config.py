r"""Training, inference, and config file loading configuration."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from model.config.model_config import ModelConfig
from model.multimodal import MultimodalConfig
from model.reasoning import ReasoningConfig
from model.video import VideoConfig

SPEED_PRESETS = frozenset(
    {
        "off",
        "auto",
        "max",
        "cpu_single",
        "cpu_multi",
        "single_gpu_bf16",
        "single_gpu_fp16",
        "multi_gpu_bf16",
        "multi_gpu_fp16",
    }
)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1234
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    sequence_length: int = 4_096
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    warmup_steps: int = 1_000
    max_steps: int = 100_000
    clip_grad_norm: float = 1.0
    adam_eps: float = 1e-8
    adam_betas: tuple[float, float] = (0.9, 0.95)
    mixed_precision: str = "bf16"
    activation_checkpointing: bool = True
    activation_checkpointing_moe_only: bool = False
    compile_model: bool = False
    speed_preset: str = "off"
    compile_mode: str = "default"
    compile_dynamic: bool | None = None
    prefetch_batches: int | None = None
    autotune_batch: bool = False
    fsdp_enable: bool = False
    fsdp_shard_grad_op: bool = True
    checkpoint_dir: str = "checkpoints/run"
    log_every_steps: int = 10
    eval_every_steps: int = 1_000
    save_every_steps: int = 5_000
    num_workers: int = 2
    prefetch_factor: int = 4
    save_final_checkpoint: bool = True
    max_batches_per_epoch: int | None = None
    data_mixture_version: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("training seed must be an integer")
        if self.seed < 0:
            raise ValueError("training seed must be non-negative")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError("training batch_size must be an integer")
        if self.batch_size <= 0:
            raise ValueError("training batch_size must be positive")
        if isinstance(self.gradient_accumulation_steps, bool) or not isinstance(
            self.gradient_accumulation_steps,
            int,
        ):
            raise TypeError("training gradient_accumulation_steps must be an integer")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("training gradient_accumulation_steps must be positive")
        if isinstance(self.sequence_length, bool) or not isinstance(self.sequence_length, int):
            raise TypeError("training sequence_length must be an integer")
        if self.sequence_length <= 0:
            raise ValueError("training sequence_length must be positive")
        if self.sequence_length < 2:
            raise ValueError("training sequence_length must be at least 2")
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("training learning_rate must be positive and finite")
        if self.weight_decay < 0 or not math.isfinite(self.weight_decay):
            raise ValueError("training weight_decay must be non-negative and finite")
        if self.warmup_steps < 0:
            raise ValueError("training warmup_steps must be non-negative")
        if isinstance(self.min_lr_ratio, bool) or not isinstance(self.min_lr_ratio, (int, float)):
            raise TypeError("training min_lr_ratio must be a number")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("training min_lr_ratio must be between 0 and 1")
        if self.max_steps <= 0:
            raise ValueError("training max_steps must be positive")
        if self.warmup_steps > self.max_steps:
            raise ValueError("training warmup_steps cannot exceed max_steps")
        if self.clip_grad_norm < 0 or not math.isfinite(self.clip_grad_norm):
            raise ValueError("training clip_grad_norm must be non-negative and finite")
        if self.adam_eps <= 0 or not math.isfinite(self.adam_eps):
            raise ValueError("training adam_eps must be positive and finite")
        beta1, beta2 = self.adam_betas
        if not 0.0 < beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("training adam_betas must be in (0, 1) and [0, 1)")
        if self.mixed_precision.lower().replace("-", "") not in {
            "none",
            "fp32",
            "float32",
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
            "amp",
        }:
            raise ValueError(f"unsupported training mixed_precision: {self.mixed_precision}")
        if not isinstance(self.speed_preset, str):
            raise TypeError("training speed_preset must be a string")
        if self.speed_preset.strip().lower() not in SPEED_PRESETS:
            raise ValueError(
                f"unsupported training speed_preset: {self.speed_preset}; "
                f"choose one of {', '.join(sorted(SPEED_PRESETS))}"
            )
        if self.compile_mode not in {"default", "reduce-overhead", "max-autotune"}:
            raise ValueError(f"unsupported training compile_mode: {self.compile_mode}")
        if self.compile_dynamic is not None and not isinstance(self.compile_dynamic, bool):
            raise TypeError("training compile_dynamic must be a boolean or None")
        if self.prefetch_batches is not None and (
            isinstance(self.prefetch_batches, bool) or not isinstance(self.prefetch_batches, int)
        ):
            raise TypeError("training prefetch_batches must be an integer or None")
        if self.prefetch_batches is not None and self.prefetch_batches < 0:
            raise ValueError("training prefetch_batches must be non-negative")
        if not isinstance(self.autotune_batch, bool):
            raise TypeError("training autotune_batch must be a boolean")
        for name in (
            "activation_checkpointing",
            "activation_checkpointing_moe_only",
            "compile_model",
            "fsdp_enable",
            "fsdp_shard_grad_op",
            "save_final_checkpoint",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"training {name} must be a boolean")
        if not self.checkpoint_dir:
            raise ValueError("training checkpoint_dir must not be empty")
        if min(self.log_every_steps, self.eval_every_steps, self.save_every_steps) < 0:
            raise ValueError("training log/eval/save intervals must be non-negative")
        if self.num_workers < 0:
            raise ValueError("training num_workers must be non-negative")
        if self.prefetch_factor < 0:
            raise ValueError("training prefetch_factor must be non-negative")
        if self.max_batches_per_epoch is not None and (
            isinstance(self.max_batches_per_epoch, bool)
            or not isinstance(self.max_batches_per_epoch, int)
            or self.max_batches_per_epoch <= 0
        ):
            raise ValueError("training max_batches_per_epoch must be a positive integer")
        if self.data_mixture_version is not None and (
            isinstance(self.data_mixture_version, bool)
            or not isinstance(self.data_mixture_version, str)
            or not self.data_mixture_version
        ):
            raise ValueError("training data_mixture_version must be a non-empty string")


@dataclass(frozen=True)
class InferenceConfig:
    max_batch_size: int = 32
    max_total_tokens: int | None = None
    max_queue: int | None = None
    max_context_length: int | None = None
    block_size: int = 16
    kv_tile_tokens: int = 2_048
    prefix_cache_enable: bool = True
    prefix_cache_max_entries: int = 1_024
    chunked_prefill_tokens: int = 2_048
    prefill_length_ratio: float = 2.0
    speculative_enable: bool = False
    speculative_num_steps: int = 4
    quantization: str = "none"
    kv_cache_quantization: str = "none"
    cpu_offload: bool = False
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    default_dtype: str = "bf16"
    device: str | None = None
    max_new_tokens: int = 2_048
    temperature: float = 0.7
    top_p: float = 0.95
    cpu_threads: int | None = None
    dequant_cache: bool = True
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"

    def __post_init__(self) -> None:
        for name, value in (
            ("max_batch_size", self.max_batch_size),
            ("block_size", self.block_size),
            ("prefix_cache_max_entries", self.prefix_cache_max_entries),
            ("chunked_prefill_tokens", self.chunked_prefill_tokens),
            ("speculative_num_steps", self.speculative_num_steps),
            ("max_new_tokens", self.max_new_tokens),
            ("tensor_parallel_size", self.tensor_parallel_size),
            ("pipeline_parallel_size", self.pipeline_parallel_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"inference {name} must be an integer")
        for name, value in (
            ("prefix_cache_enable", self.prefix_cache_enable),
            ("speculative_enable", self.speculative_enable),
            ("cpu_offload", self.cpu_offload),
            ("dequant_cache", self.dequant_cache),
            ("compile_model", self.compile_model),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"inference {name} must be a boolean")
        if (
            isinstance(self.prefill_length_ratio, bool)
            or not isinstance(self.prefill_length_ratio, (int, float))
            or not math.isfinite(self.prefill_length_ratio)
            or self.prefill_length_ratio < 0
        ):
            raise ValueError("inference prefill_length_ratio must be a finite non-negative number")
        if 0 < self.prefill_length_ratio < 1:
            raise ValueError("inference prefill_length_ratio must be 0 (disable) or at least 1")
        if self.cpu_threads is not None and (
            isinstance(self.cpu_threads, bool)
            or not isinstance(self.cpu_threads, int)
            or self.cpu_threads <= 0
        ):
            raise ValueError("inference cpu_threads must be a positive integer or None")
        if self.max_batch_size <= 0:
            raise ValueError("inference max_batch_size must be positive")
        if self.max_queue is not None and self.max_queue <= 0:
            raise ValueError("inference max_queue must be positive when provided")
        if self.max_total_tokens is not None and self.max_total_tokens <= 0:
            raise ValueError("inference max_total_tokens must be positive when provided")
        if self.max_context_length is not None and self.max_context_length <= 0:
            raise ValueError("inference max_context_length must be positive when provided")
        if self.block_size <= 0:
            raise ValueError("inference block_size must be positive")
        if self.kv_tile_tokens < 0:
            raise ValueError("inference kv_tile_tokens must be non-negative")
        if self.prefix_cache_max_entries < 0:
            raise ValueError("inference prefix_cache_max_entries must be non-negative")
        if self.chunked_prefill_tokens <= 0:
            raise ValueError("inference chunked_prefill_tokens must be positive")
        if self.speculative_num_steps <= 0:
            raise ValueError("inference speculative_num_steps must be positive")
        if self.quantization.lower() not in {"none", "int8", "int4"}:
            raise ValueError(f"unsupported inference quantization: {self.quantization}")
        if self.kv_cache_quantization.lower() not in {
            "none",
            "int8",
            "fp8",
            "e4m3",
            "fp4",
            "fp2",
            "e2m1",
        }:
            raise ValueError(
                f"unsupported inference kv_cache_quantization: {self.kv_cache_quantization}"
            )
        if self.tensor_parallel_size <= 0 or self.pipeline_parallel_size <= 0:
            raise ValueError("inference parallel sizes must be positive")
        if self.default_dtype.lower().replace("-", "") not in {
            "fp32",
            "float32",
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
        }:
            raise ValueError(f"unsupported inference default_dtype: {self.default_dtype}")
        if self.device is not None and self.device.lower() not in {
            "auto",
            "cpu",
            "cuda",
            "mps",
        }:
            raise ValueError(f"unsupported inference device: {self.device}")
        if self.max_new_tokens < 0:
            raise ValueError("inference max_new_tokens must be non-negative")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("inference temperature must be finite and non-negative")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError("inference top_p must be finite and in (0, 1]")
        if self.compile_mode not in {"default", "reduce-overhead", "max-autotune"}:
            raise ValueError("unsupported inference compile_mode")


@dataclass(frozen=True)
class nexusConfig:
    model: ModelConfig
    training: TrainingConfig = TrainingConfig()
    inference: InferenceConfig = InferenceConfig()
    reasoning: ReasoningConfig = ReasoningConfig()
    video: VideoConfig = VideoConfig()
    multimodal: MultimodalConfig = MultimodalConfig()
    name: str = "nexus"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> nexusConfig:
        data = dict(value)
        allowed = {"name", "model", "training", "inference", "reasoning", "video", "multimodal"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        return cls(
            name=str(data.pop("name", "nexus")),
            model=ModelConfig.from_dict(data.pop("model", {})),
            training=TrainingConfig(**dict(data.pop("training", {}))),
            inference=InferenceConfig(**dict(data.pop("inference", {}))),
            reasoning=ReasoningConfig(**dict(data.pop("reasoning", {}))),
            video=VideoConfig(**dict(data.pop("video", {}))),
            multimodal=MultimodalConfig.from_dict(data.pop("multimodal", {})),
        )


def load_config(path: str | Path) -> nexusConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"config root must be a mapping: {config_path}")
    return nexusConfig.from_dict(raw)
