r"""Speed presets (SpeedPreset) and how they are applied to TrainingConfig."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from model.config import TrainingConfig, nexusConfig
from training.accelerator.hardware import _CONFIG_FIELDS, HardwareProfile, detect_hardware


@dataclass(frozen=True)
class SpeedPreset:
    r"""
    A speed preset for a hardware segment.

    ``None`` means "leave the user's configuration as is". A value of ``None`` matters as much
    as a number: it is how this framework declines to guess on behalf of the runner where the
    answer depends on model size and free VRAM rather than on the device type.
    """

    name: str
    mixed_precision: str | None = None
    compile_model: bool | None = None
    compile_mode: str = "default"
    compile_dynamic: bool | None = None
    activation_checkpointing: bool | None = None
    activation_checkpointing_moe_only: bool | None = None
    num_workers: int | None = None
    prefetch_factor: int | None = None
    prefetch_batches: int | None = None
    autotune_batch: bool | None = None
    num_threads: int | None = None
    interop_threads: int | None = None
    matmul_precision: str = "high"
    tf32: bool = True
    cudnn_benchmark: bool = True
    flash_sdp: bool = True
    mem_efficient_sdp: bool = True
    fused_optimizer: bool = True

    @classmethod
    def cpu_single(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        r"""
        One process on a CPU machine.

        ``num_workers=0`` : the dataset is already packed in memory, so workers just add one
        copy over the socket and cannot mask any I/O. The internal threads use all physical
        cores -- that is where the actual matmuls run.
        """

        detected = profile or detect_hardware()
        return cls(
            name="cpu_single",
            mixed_precision="bf16" if detected.bf16 else "fp32",
            compile_model=False,
            activation_checkpointing=False,
            num_workers=0,
            num_threads=max(1, detected.physical_cores),
            interop_threads=1,
            tf32=False,
            cudnn_benchmark=False,
            flash_sdp=False,
            mem_efficient_sdp=False,
        )

    @classmethod
    def cpu_multi(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        r"""
        Multiple CPU processes (gloo/DDP).

        Each process should get only a share of the cores: ``world_size`` processes each
        requesting ``physical_cores`` threads contend for exactly that many cores and are slower
        than a single process.
        """

        detected = profile or detect_hardware()
        threads = max(1, detected.physical_cores // max(1, detected.world_size))
        return cls(
            name="cpu_multi",
            mixed_precision="bf16" if detected.bf16 else "fp32",
            compile_model=False,
            activation_checkpointing=False,
            num_workers=2,
            prefetch_factor=2,
            num_threads=threads,
            interop_threads=1,
            tf32=False,
            cudnn_benchmark=False,
            flash_sdp=False,
            mem_efficient_sdp=False,
        )

    @classmethod
    def single_gpu_bf16(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        detected = profile or detect_hardware()
        return cls(
            name="single_gpu_bf16",
            mixed_precision="bf16",
            compile_model=True,
            num_workers=max(2, min(8, detected.physical_cores)),
            prefetch_factor=4,
            matmul_precision="high",
        )

    @classmethod
    def single_gpu_fp16(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        detected = profile or detect_hardware()
        return cls(
            name="single_gpu_fp16",
            mixed_precision="fp16",
            compile_model=True,
            num_workers=max(2, min(8, detected.physical_cores)),
            prefetch_factor=4,
            matmul_precision="high",
        )

    @classmethod
    def multi_gpu_bf16(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        detected = profile or detect_hardware()
        return cls(
            name="multi_gpu_bf16",
            mixed_precision="bf16",
            compile_model=True,
            num_workers=max(2, min(8, detected.physical_cores // max(1, detected.world_size))),
            prefetch_factor=4,
            matmul_precision="high",
        )

    @classmethod
    def multi_gpu_fp16(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        detected = profile or detect_hardware()
        return cls(
            name="multi_gpu_fp16",
            mixed_precision="fp16",
            compile_model=True,
            num_workers=max(2, min(8, detected.physical_cores // max(1, detected.world_size))),
            prefetch_factor=4,
            matmul_precision="high",
        )

    @classmethod
    def maximum(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        r"""
        Push everything measurable to the maximum, including re-sharding the microbatch.

        On GPU: compile with ``max-autotune`` and static graphs, deep H2D prefetching, and probe
        the fastest microbatch. On CPU: no compilation (``max-autotune`` is the Triton/GPU path,
        and inductor-CPU time has not been measured on this machine), but still devote all
        physical cores to the matmuls and probe the microbatch.

        The name ``maximum`` because ``max`` shadows the builtin; ``resolve_preset`` maps the
        config name ``"max"`` to this.
        """

        detected = profile or detect_hardware()
        if detected.cuda:
            return cls(
                name="max",
                mixed_precision="bf16" if detected.bf16 else "fp16",
                compile_model=True,
                compile_mode="max-autotune",
                compile_dynamic=False,
                activation_checkpointing=False,
                num_workers=max(2, min(8, detected.physical_cores)),
                prefetch_factor=8,
                prefetch_batches=2,
                autotune_batch=True,
                matmul_precision="high",
            )
        return cls(
            name="max",
            mixed_precision="bf16" if detected.bf16 else "fp32",
            compile_model=False,
            activation_checkpointing=False,
            num_workers=0,
            prefetch_batches=0,
            autotune_batch=True,
            num_threads=max(1, detected.physical_cores),
            interop_threads=1,
            tf32=False,
            cudnn_benchmark=False,
            flash_sdp=False,
            mem_efficient_sdp=False,
        )

    @classmethod
    def detect(cls, profile: HardwareProfile | None = None) -> SpeedPreset:
        """Preset matching the hardware currently running."""

        detected = profile or detect_hardware()
        if detected.cuda:
            multi = detected.world_size > 1
            if detected.bf16:
                return cls.multi_gpu_bf16(detected) if multi else cls.single_gpu_bf16(detected)
            return cls.multi_gpu_fp16(detected) if multi else cls.single_gpu_fp16(detected)
        return cls.cpu_multi(detected) if detected.world_size > 1 else cls.cpu_single(detected)

    def training_overrides(self) -> dict[str, Any]:
        r"""The ``TrainingConfig`` fields this preset actually wants to set."""

        return {
            name: getattr(self, name) for name in _CONFIG_FIELDS if getattr(self, name) is not None
        }

    def to_training_config(self, base: TrainingConfig | None = None) -> TrainingConfig:
        r"""A copy of ``base`` with the preset-settable fields filled in."""

        return replace(base or TrainingConfig(), **self.training_overrides())


PRESET_NAMES = (
    "max",
    "cpu_single",
    "cpu_multi",
    "single_gpu_bf16",
    "single_gpu_fp16",
    "multi_gpu_bf16",
    "multi_gpu_fp16",
)


def resolve_preset(name: str, profile: HardwareProfile | None = None) -> SpeedPreset:
    r"""
    The preset specified by ``name``; ``"auto"`` is the preset matching the hardware.

    An unknown name is rejected instead of falling back to a default preset: a run asked to run
    fast with the wrong device configuration would run slower without anyone knowing.
    """

    selected = name.strip().lower()
    if selected == "auto":
        return SpeedPreset.detect(profile)
    if selected not in PRESET_NAMES:
        raise ValueError(
            f"unknown speed preset: {name}; choose 'auto', 'off', or one of "
            f"{', '.join(PRESET_NAMES)}"
        )
    factory = getattr(SpeedPreset, "maximum" if selected == "max" else selected)
    return factory(profile)


def speed_preset_enabled(name: str | None) -> bool:
    r"""Tell whether a ``speed_preset`` value requires acceleration or not."""

    return name is not None and name.strip().lower() not in {"", "off"}


@lru_cache(maxsize=1)
def _default_training_config() -> TrainingConfig:
    r"""The default configuration, used as a baseline to know which fields the user left empty."""

    return TrainingConfig()


def apply_speed_preset(
    config: nexusConfig | TrainingConfig | Mapping[str, Any],
    preset: SpeedPreset | None = None,
    *,
    profile: HardwareProfile | None = None,
    force: bool = False,
    keep: Collection[str] = (),
) -> nexusConfig | TrainingConfig | dict[str, Any]:
    r"""
    Fill the preset into the fields the user left at defaults.

    A value different from the default is considered a deliberate choice and is kept unchanged
    -- that is the only way to distinguish "I want fp32" from "I never set this field" on a
    dataclass where every field has a default. ``force=True`` overrides everything, ``keep``
    lists the fields that are never touched.
    """

    selected = preset if preset is not None else SpeedPreset.detect(profile)
    overrides = {
        name: value for name, value in selected.training_overrides().items() if name not in keep
    }
    defaults = _default_training_config()

    def tuned(training: TrainingConfig) -> TrainingConfig:
        applied = {
            name: value
            for name, value in overrides.items()
            if force or getattr(training, name) == getattr(defaults, name)
        }
        return replace(training, **applied) if applied else training

    if isinstance(config, nexusConfig):
        return replace(config, training=tuned(config.training))
    if isinstance(config, TrainingConfig):
        return tuned(config)
    if isinstance(config, Mapping):
        result = dict(config)
        training = result.get("training")
        if isinstance(training, dict):
            filled = dict(training)
            for name, value in overrides.items():
                explicit = filled[name] if name in filled else getattr(defaults, name)
                if force or explicit == getattr(defaults, name):
                    filled[name] = value
            result["training"] = filled
        return result
    raise TypeError(f"unsupported config type: {type(config)!r}")
