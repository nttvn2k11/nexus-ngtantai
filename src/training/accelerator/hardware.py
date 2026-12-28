r"""Detect hardware (CPU/GPU) and available acceleration features."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class HardwareProfile:
    r"""
    What the probe reads from the machine that is running.

    This is the only input to preset selection, so a preset can be tested on a hand-built
    profile instead of requiring the exact hardware.
    """

    device_type: str
    device_name: str
    world_size: int
    cpu_count: int
    physical_cores: int
    cuda_capability: tuple[int, int] | None = None
    vram_bytes: int | None = None
    torch_version: str = ""

    @property
    def cuda(self) -> bool:
        return self.device_type == "cuda"

    @property
    def bf16(self) -> bool:
        r"""
        Whether the device has native bfloat16 arithmetic.

        CUDA: Ampere (compute capability 8.0) or newer. CPU: only when ``/proc/cpuinfo`` reports
        ``avx512_bf16`` or ``amx_bf16`` -- without that flag, bf16 autocast still runs correctly
        but is slower than fp32 because every operation has to convert back and forth, so "bf16
        everywhere" is a false speedup on most machines.
        """

        if self.cuda_capability is not None:
            return self.cuda_capability[0] >= 8
        return _cpu_bf16_supported()

    @property
    def tf32(self) -> bool:
        return self.cuda_capability is not None and self.cuda_capability[0] >= 8

    def summary(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "device_name": self.device_name,
            "world_size": self.world_size,
            "cpu_count": self.cpu_count,
            "physical_cores": self.physical_cores,
            "cuda_capability": None
            if self.cuda_capability is None
            else f"{self.cuda_capability[0]}.{self.cuda_capability[1]}",
            "vram_gb": None if self.vram_bytes is None else round(self.vram_bytes / 1024**3, 2),
            "bf16": self.bf16,
            "tf32": self.tf32,
            "torch_version": self.torch_version,
        }


@lru_cache(maxsize=1)
def _cpu_flags() -> frozenset[str]:
    r"""CPU flags that the kernel reads from ``/proc/cpuinfo`` (empty off Linux)."""

    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return frozenset()
    flags: set[str] = set()
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() in {"flags", "Features"}:
            flags.update(value.split())
    return frozenset(flags)


@lru_cache(maxsize=1)
def _cpu_bf16_supported() -> bool:
    flags = _cpu_flags()
    return bool(flags & {"avx512_bf16", "amx_bf16", "avx512_bf16_vl"})


def _physical_cores() -> int:
    r"""
    Physical core count, not the number of hyperthreads.

    Splitting work across hyperthreads is the fastest way to make two threads contend for one
    core and both slow down; ``os.cpu_count()`` returns that exact number on a machine with
    hyper-threading enabled.
    """

    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return os.cpu_count() or 1
    pairs: set[tuple[str, str]] = set()
    physical: str | None = None
    core: str | None = None
    for line in text.splitlines():
        if not line.strip():
            if physical is not None and core is not None:
                pairs.add((physical, core))
            physical = core = None
            continue
        key, separator, value = line.partition(":")
        if not separator:
            continue
        if key.strip() == "physical id":
            physical = value.strip()
        elif key.strip() == "core id":
            core = value.strip()
    if physical is not None and core is not None:
        pairs.add((physical, core))
    return len(pairs) or os.cpu_count() or 1


def detect_hardware(device: torch.device | str | None = None) -> HardwareProfile:
    r"""Probe the device, its arithmetic capabilities, and the number of processes in the run."""

    try:
        world_size = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    except ValueError:
        world_size = 1
    selected = torch.device(device) if device is not None else None
    if selected is None:
        selected = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    cpu_count = os.cpu_count() or 1
    common: dict[str, Any] = {
        "world_size": world_size,
        "cpu_count": cpu_count,
        "physical_cores": _physical_cores(),
        "torch_version": torch.__version__,
    }
    if selected.type == "cuda" and torch.cuda.is_available():
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        return HardwareProfile(
            device_type="cuda",
            device_name=properties.name,
            cuda_capability=torch.cuda.get_device_capability(index),
            vram_bytes=int(properties.total_memory),
            **common,
        )
    if selected.type == "mps":
        return HardwareProfile(device_type="mps", device_name="Apple MPS", **common)
    return HardwareProfile(device_type="cpu", device_name="cpu", **common)


_CONFIG_FIELDS = (
    "mixed_precision",
    "compile_model",
    "compile_mode",
    "compile_dynamic",
    "activation_checkpointing",
    "activation_checkpointing_moe_only",
    "num_workers",
    "prefetch_factor",
    "prefetch_batches",
    "autotune_batch",
)
