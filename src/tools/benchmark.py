"""Coordinate benchmarks."""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from model.config import nexusConfig

from .profile import profile_forward

_SUITE_NAMES = (
    "language_perplexity",
    "knowledge",
    "reasoning",
    "coding",
    "long_context",
    "agent",
    "efficiency",
)


@dataclass
class BenchmarkRecord:
    name: str
    status: str
    metrics: dict[str, Any]
    command: str
    environment: dict[str, Any]


def _environment() -> dict[str, Any]:
    result = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "pid": os.getpid(),
    }
    if torch.cuda.is_available():
        result["cuda_version"] = torch.version.cuda
        result["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    return result


def _architecture_record(config: nexusConfig) -> BenchmarkRecord:
    return BenchmarkRecord(
        name="architecture",
        status="ESTIMATED",
        metrics={
            "parameters": config.model.num_parameters,
            "decode_flops_per_token": config.model.decode_flops_per_token,
            "kv_cache_bytes_per_token": config.model.kv_cache_bytes_per_token_for(
                config.inference.kv_cache_quantization
            ),
            "kv_cache_gib_at_max_context": config.model.kv_cache_bytes_per_token_for(
                config.inference.kv_cache_quantization
            )
            * (config.inference.max_context_length or config.model.max_context_length)
            / (1024**3),
        },
        command="python -m llm benchmark --config <config>",
        environment=_environment(),
    )


def _benchmarked(name: str, reason: str) -> BenchmarkRecord:
    return BenchmarkRecord(name, "UNMEASURED", {"reason": reason}, "not run", _environment())


def has_benchmarked_records(result: Mapping[str, Any]) -> bool:
    r"""
    Reports whether an artifact contains at least one measured record.

    Benchmark and profile artifacts share the ``records``/``status`` shape, so
    this is the only predicate both CLI commands use. ``ESTIMATED`` and ``READY``
    records deliberately are not measurements, so a run that only produces
    estimates is reported as unbenchmarked.

    """

    return any(
        isinstance(record, Mapping)
        and record.get("status") == "BENCHMARKED"
        and not (
            isinstance(record.get("metrics"), Mapping)
            and set(record.get("metrics", {}).keys()) == {"reason"}
        )
        for record in result.get("records", ())
    )


def _validate_repeats(repeats: int) -> None:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")


def run_benchmark_cli(
    config: nexusConfig,
    *,
    checkpoint: str | None = None,
    output_dir: str | Path = "benchmark_artifacts",
    model: torch.nn.Module | None = None,
    input_ids: torch.Tensor | None = None,
    repeats: int = 10,
    write_artifact: bool = True,
) -> dict[str, Any]:
    r"""
    Runs the available benchmarks without fabricating measurements.

    When a model and input tensors are present, a measured forward-latency
    record is added. Quality and hardware benchmarks still need the
    dataset/evaluator supplied by the caller; architecture records are clearly
    estimates.

    ``write_artifact`` tolerates side effects on ``output_dir`` so a caller that
    already has its own explicit output file does not also get a benchmark folder.

    """

    _validate_repeats(repeats)
    output_path = Path(output_dir)
    if write_artifact:
        if output_path.exists() and not output_path.is_dir():
            raise ValueError(f"benchmark artifact path is not a directory: {output_path}")
        output_path.mkdir(parents=True, exist_ok=True)
    records = [_architecture_record(config)]
    if checkpoint is None:
        records.extend(
            _benchmarked(name, "checkpoint and benchmark data were not provided")
            for name in _SUITE_NAMES
        )
    else:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.exists():
            records.append(
                BenchmarkRecord(
                    "checkpoint",
                    "BENCHMARKED",
                    {"reason": f"checkpoint does not exist: {checkpoint_path}"},
                    "not run",
                    _environment(),
                )
            )
        else:
            records.append(
                BenchmarkRecord(
                    "checkpoint",
                    "READY",
                    {"path": str(checkpoint_path.resolve())},
                    "checkpoint existence check",
                    _environment(),
                )
            )
            records.extend(
                _benchmarked(name, "benchmark dataset/evaluator was not supplied")
                for name in _SUITE_NAMES
            )
    if (model is None) != (input_ids is None):
        raise ValueError("model and input_ids must be provided together")
    if model is not None and input_ids is not None:
        try:
            profile = profile_forward(model, input_ids, repeats=repeats)
            records.append(
                BenchmarkRecord(
                    "forward_latency",
                    "BENCHMARKED",
                    asdict(profile),
                    "tools.benchmark.run_benchmark_cli",
                    _environment(),
                )
            )
        except Exception as exc:
            records.append(
                BenchmarkRecord(
                    "forward_latency",
                    "BENCHMARKED",
                    {"reason": str(exc)},
                    "tools.benchmark.run_benchmark_cli",
                    _environment(),
                )
            )
    artifact = {
        "schema_version": 1,
        "config": config.to_dict(),
        "records": [asdict(record) for record in records],
        "generated_at": time.time(),
    }
    if write_artifact:
        (output_path / "benchmark.json").write_text(
            json.dumps(artifact, indent=2),
            encoding="utf-8",
        )
    return artifact
