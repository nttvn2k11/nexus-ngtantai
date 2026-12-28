r"""Reports memory and theoretical accounting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model.config import nexusConfig

_DTYPE_BYTES = {
    "fp32": 4.0,
    "float32": 4.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
}
_QUANTIZATION_BYTES = {"int8": 1.0, "int4": 0.5}


@dataclass
class MemoryReport:
    status: str
    weights_gib: float
    kv_cache_gib: float
    training_state_gib: float
    total_lower_bound_gib: float
    notes: list[str]
    concurrent_sequences: int = 1


def _bytes_to_gib(value: float) -> float:
    return float(value) / (1024**3)


def weight_bytes_per_parameter(config: nexusConfig) -> tuple[float, str]:
    r"""
    Returns the number of bytes per weight parameter and a label describing how
    the accounting is done.

    The data part depends on how weight quantization is configured, and an
    unquantized model must pay for the configured serving dtype rather than an
    assumed 2-byte value.

    """

    quantization = config.inference.quantization.lower()
    if quantization in _QUANTIZATION_BYTES:
        return _QUANTIZATION_BYTES[quantization], f"{quantization} weight quantization"
    dtype = config.inference.default_dtype.lower().replace("-", "")
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported inference default_dtype: {config.inference.default_dtype}")
    return _DTYPE_BYTES[dtype], f"unquantized {dtype} weights"


def build_memory_report(
    config: nexusConfig,
    *,
    training: bool = False,
    concurrent_sequences: int = 1,
) -> MemoryReport:
    r"""
    Builds a lower-bound memory estimate for a configured model.

    Every component is a theoretical data estimate, so the report is always
    ``ESTIMATED`` rather than a measurement.

    """

    if isinstance(concurrent_sequences, bool) or not isinstance(concurrent_sequences, int):
        raise TypeError("concurrent_sequences must be an integer")
    if concurrent_sequences <= 0:
        raise ValueError("concurrent_sequences must be positive")
    parameters = config.model.num_parameters
    weight_bytes, weight_label = weight_bytes_per_parameter(config)
    weights_bytes = parameters * weight_bytes
    quantization = config.inference.kv_cache_quantization
    context_length = config.inference.max_context_length or config.model.max_context_length
    kv_bytes_per_token = config.model.kv_cache_bytes_per_token_for(quantization)
    kv_bytes = kv_bytes_per_token * context_length * concurrent_sequences
    if training:
        training_state_bytes = parameters * 10
        notes = [
            "training state estimate uses BF16 gradients and two FP32 Adam moments",
            "activations, fragmentation, temporaries, and FSDP communication are excluded",
            "activation checkpointing and gradient accumulation are required for long sequences",
        ]
    else:
        training_state_bytes = 0
        notes = [
            "inference lower bound excludes allocator fragmentation and temporary buffers",
            f"weight estimate uses {weight_label}",
            (
                f"KV cache is for {concurrent_sequences} concurrent sequence(s) at "
                f"{context_length} tokens using {quantization} payload"
            ),
            (
                "KV payload estimate applies configured quantization; "
                "dequantization temporaries are excluded"
            ),
        ]
    total = weights_bytes + kv_bytes + training_state_bytes
    return MemoryReport(
        status="ESTIMATED",
        weights_gib=_bytes_to_gib(weights_bytes),
        kv_cache_gib=_bytes_to_gib(kv_bytes),
        training_state_gib=_bytes_to_gib(training_state_bytes),
        total_lower_bound_gib=_bytes_to_gib(total),
        notes=notes,
        concurrent_sequences=concurrent_sequences,
    )


def run_memory_report_cli(
    config: nexusConfig,
    *,
    training: bool = False,
    concurrent_sequences: int = 1,
    output_dir: str | Path = "memory_artifacts",
    write_artifact: bool = True,
) -> dict[str, Any]:
    r"""
    Reports memory accounting, optionally saving an artifact.

    ``write_artifact`` tolerates side effects on ``output_dir`` so a caller that
    already owns an explicit output file is not also given a whole memory report
    folder.

    """

    output_path = Path(output_dir)
    if write_artifact:
        if output_path.exists() and not output_path.is_dir():
            raise ValueError(f"memory report artifact path is not a directory: {output_path}")
        output_path.mkdir(parents=True, exist_ok=True)
    report = build_memory_report(
        config,
        training=training,
        concurrent_sequences=concurrent_sequences,
    )
    artifact = {"schema_version": 1, "report": asdict(report), "config": config.to_dict()}
    if write_artifact:
        (output_path / "memory_report.json").write_text(
            json.dumps(artifact, indent=2),
            encoding="utf-8",
        )
    return artifact
