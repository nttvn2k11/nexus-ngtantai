r"""
Compares a speed preset against a full run on the same dataset and seed.

Every number here is measured inside the run itself: wall-clock time for the
whole run, tokens/second taken from the ``training.accelerator`` clock, per-step
time percentiles, and peak memory. No value is derived or pre-filled; any field
that cannot be measured on this machine (for example throughput of a full run
without a clock) is written as ``null`` in JSON.

    python tools/bench_training_speed.py --config configs/colab-pilot.yaml --dataset /tmp/packed
    --presets off,max --steps 20 --json /tmp/bench.json

``--dataset`` accepts a ``nexus-packed-v1`` cache directory (built by
``nexus cache``) or a JSON/JSONL/text file; with a raw file, records must
already carry ``input_ids`` or ``--tokenizer`` must be given.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0] or ".").resolve() == _script_dir:
        del sys.path[0]
    sys.path.insert(0, str(_script_dir.parent))

import torch

from model.config import load_config, nexusConfig
from training.checkpoint import CheckpointManager
from training.trainer.trainer import train_from_config


def _build_dataset(path: Path, tokenizer: Any, sequence_length: int) -> Any:
    r"""Maps a dataset over a packed cache, or over a source file."""

    if path.is_dir() and (path / "manifest.json").is_file():
        from training.cache import CachedPackedDataset, tokenizer_fingerprint

        dataset = CachedPackedDataset(path)
        if dataset.sequence_length != sequence_length:
            raise SystemExit(
                f"packed cache {path} is built for sequence_length={dataset.sequence_length}, "
                f"but the configuration trains at {sequence_length}"
            )
        if tokenizer is not None:
            cached = dataset.tokenizer_sha256
            current = tokenizer_fingerprint(tokenizer)
            if cached is not None and current is not None and cached != current:
                raise SystemExit(f"packed cache {path} was built with a different tokenizer")
        return dataset
    from training.dataset import FileTokenRecords, PackedTokenDataset

    if not path.is_file():
        raise SystemExit(f"dataset not found: {path}")
    source = FileTokenRecords([path], tokenizer)
    probe = source.records_for([path])
    try:
        first = next(probe, None)
    finally:
        probe.close()
    if first is None or not first.input_ids:
        raise SystemExit(f"dataset produced no usable records: {path}")
    return PackedTokenDataset(
        source,
        sequence_length,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=getattr(tokenizer, "pad_token_id", 0) or 0,
    )


def _training_config(base: nexusConfig, preset: str, steps: int) -> nexusConfig:
    training = dataclasses.replace(
        base.training,
        speed_preset=preset,
        max_steps=steps,
        warmup_steps=min(base.training.warmup_steps, max(1, steps - 1)),
        log_every_steps=0,
        save_every_steps=0,
        save_final_checkpoint=False,
    )
    return nexusConfig(model=base.model, training=training)


def _run(
    base: nexusConfig,
    dataset_path: Path,
    tokenizer: Any,
    preset: str,
    steps: int,
    device: str | None,
    workdir: Path,
    use_cuda: bool,
) -> dict[str, Any]:
    config = _training_config(base, preset, steps)
    dataset = _build_dataset(dataset_path, tokenizer, config.training.sequence_length)
    trainer_kwargs: dict[str, Any] = {
        "checkpoint_manager": CheckpointManager(workdir / f"checkpoint-{preset}"),
    }
    if device is not None:
        trainer_kwargs["device"] = device
    cuda_device = torch.device(device) if use_cuda and device is not None else None
    if use_cuda:
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)
    started = time.perf_counter()
    result = train_from_config(
        config,
        dataset=dataset,
        tokenizer=tokenizer,
        **trainer_kwargs,
    )
    if use_cuda:
        torch.cuda.synchronize(cuda_device)
    elapsed = time.perf_counter() - started

    speed = result.speed or {}
    throughput = speed.get("throughput") or {}
    autotune = speed.get("autotune") or {}
    overall_rate = result.tokens_seen / elapsed if elapsed > 0 and result.tokens_seen else None
    tuned_batch = autotune.get("batch_size") if isinstance(autotune, dict) else None
    tuned_accumulation = (
        autotune.get("gradient_accumulation_steps") if isinstance(autotune, dict) else None
    )
    batch_size = int(tuned_batch or config.training.batch_size)
    accumulation = int(tuned_accumulation or config.training.gradient_accumulation_steps)
    peak_bytes: int | None
    if use_cuda:
        peak_bytes = int(torch.cuda.max_memory_allocated(cuda_device))
        peak_scope = "device_allocated"
    else:
        raw_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_bytes = raw_rss if platform.system() == "Darwin" else raw_rss * 1024
        peak_scope = "process_high_watermark"
    return {
        "preset": preset,
        "status": "BENCHMARKED",
        "steps": result.global_step,
        "elapsed_seconds": round(elapsed, 6),
        "seconds_per_step": round(elapsed / max(1, result.global_step), 6),
        "tokens_seen": result.tokens_seen,
        "tokens_per_second": (
            throughput.get("tokens_per_second")
            if throughput.get("tokens_per_second") is not None
            else overall_rate
        ),
        "tokens_per_second_overall": overall_rate,
        "tokens_per_second_recent": throughput.get("tokens_per_second_recent"),
        "step_seconds_p50": throughput.get("step_seconds_p50"),
        "step_seconds_p95": throughput.get("step_seconds_p95"),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_scope": peak_scope,
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "effective_batch": batch_size * accumulation,
        "compile": speed.get("compile"),
        "autotune": speed.get("autotune"),
        "loss": result.loss,
        "skipped_steps": result.skipped_steps,
        "non_finite_losses": result.non_finite_losses,
    }


def _format(value: Any, width: int, digits: int = 0) -> str:
    if value is None:
        return f"{'-':>{width}s}"
    if isinstance(value, float):
        return f"{value:>{width}.{digits}f}"
    return f"{value:>{width}}"


def _print_table(records: list[dict[str, Any]]) -> None:
    headers = (
        "preset",
        "wall s",
        "s/step",
        "tokens/s",
        "p50 ms",
        "p95 ms",
        "peak MiB",
        "batch x accum",
    )
    print(
        f"{headers[0]:10s} {headers[1]:>10s} {headers[2]:>10s} {headers[3]:>12s} "
        f"{headers[4]:>9s} {headers[5]:>9s} {headers[6]:>10s} {headers[7]:>14s}"
    )
    for record in records:
        p50 = record["step_seconds_p50"]
        p95 = record["step_seconds_p95"]
        peak = record["peak_memory_bytes"]
        print(
            f"{record['preset']:10s} "
            f"{_format(record['elapsed_seconds'], 10, 3)} "
            f"{_format(record['seconds_per_step'], 10, 4)} "
            f"{_format(record['tokens_per_second'], 12, 1)} "
            f"{_format(None if p50 is None else p50 * 1000.0, 9, 2)} "
            f"{_format(None if p95 is None else p95 * 1000.0, 9, 2)} "
            f"{_format(None if peak is None else peak / 2**20, 10, 0)} "
            f"{record['batch_size']:>7d} x {record['gradient_accumulation_steps']:<4d}"
        )


def _run_all(
    base: nexusConfig,
    dataset_path: Path,
    tokenizer: Any,
    presets: list[str],
    steps: int,
    device: str | None,
    use_cuda: bool,
) -> list[dict[str, Any]]:
    workdir = Path(tempfile.mkdtemp(prefix="nexus-bench-"))
    records: list[dict[str, Any]] = []
    try:
        for preset in presets:
            records.append(
                _run(base, dataset_path, tokenizer, preset, steps, device, workdir, use_cuda)
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return records


def _run_isolated(args: argparse.Namespace, presets: list[str]) -> list[dict[str, Any]]:
    r"""
    Runs each preset in its own child process.

    Peak memory, the CUDA cache, and compile state all belong to the process:
    two presets in one process make the second preset's numbers inherit memory
    allocated by the first. One child process per preset keeps each number the
    one of the run that produced it, exactly what the comparison table claims.

    """

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="nexus-bench-isolated-") as scratch:
        for index, preset in enumerate(presets):
            child_json = Path(scratch) / f"preset-{index:02d}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config",
                str(args.config),
                "--dataset",
                str(args.dataset),
                "--presets",
                preset,
                "--steps",
                str(args.steps),
                "--json",
                str(child_json),
                "--_single",
            ]
            if args.tokenizer is not None:
                command.extend(["--tokenizer", str(args.tokenizer)])
            if args.device is not None:
                command.extend(["--device", str(args.device)])
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode != 0:
                raise SystemExit(
                    f"benchmark subprocess for preset {preset!r} failed with exit code "
                    f"{completed.returncode}:\n{completed.stderr}"
                )
            payload = json.loads(child_json.read_text(encoding="utf-8"))
            records.extend(payload["results"])
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument(
        "--presets",
        default="off,max",
        help="comma separated speed presets to compare (default: off,max)",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--json", type=Path, default=None, help="write raw results here")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--isolate",
        action="store_true",
        help=(
            "run each preset in its own subprocess so peak memory and CUDA/compile "
            "state cannot leak from one preset into the next"
        ),
    )
    parser.add_argument("--_single", dest="single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    base = load_config(args.config)
    if not isinstance(base, nexusConfig):
        raise SystemExit("the config must be a full nexus configuration")
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    presets = [name.strip() for name in args.presets.split(",") if name.strip()]
    if not presets:
        raise SystemExit("--presets listed no preset")

    tokenizer = None
    if args.tokenizer is not None:
        from training.tokenizer import load_tokenizer

        tokenizer = load_tokenizer(str(args.tokenizer))

    use_cuda = torch.cuda.is_available() and (
        args.device is None or str(args.device).startswith("cuda")
    )
    if args.isolate:
        records = _run_isolated(args, presets)
    else:
        records = _run_all(
            base,
            args.dataset,
            tokenizer,
            presets,
            args.steps,
            args.device,
            use_cuda,
        )

    if not args.single:
        _print_table(records)
    payload = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": args.device or ("cuda" if use_cuda else "cpu"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "config": str(args.config),
            "dataset": str(args.dataset),
            "steps": args.steps,
        },
        "results": records,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        if not args.single:
            print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
