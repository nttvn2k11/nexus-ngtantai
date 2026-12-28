r"""
Measures where a single training step's time goes, one variant at a time.

A step's time for a run is not explained by the model's math: a step of the
pilot config is a few hundred milliseconds of matmul plus a few hundred more
for memory traffic, and the rest of the second lies somewhere else. The only
way to know where is to take that step apart and measure each piece, one at a
time, on the exact machine the run uses.

This script runs the same config with each variant changing one setting and
reports seconds per step, tokens per second, and the peak memory it sees. The
variants answer a question about where time goes: loss, mixture of experts,
attention read lenses, prior recency, activation checkpointing, data pipeline.

    python3 -m tools.bench_step_variants --config configs/colab-pilot.yaml --dataset
    data/vietnamese_corpus.jsonl --tokenizer data/tokenizer_vi.json --steps 20 --variants
    baseline,no_recency,no_lens

Each variant is a block of work equivalent to a separate process in the same
script: the model is rebuilt for each variant, so a variant that changes the
architecture cannot leak into the next one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from model.config import load_config, nexusConfig
from model.core.model import nexusForCausalLM
from training.checkpoint import CheckpointManager
from training.dataset import PackedTokenDataset
from training.trainer.trainer import Trainer


@dataclass(frozen=True)
class Variant:
    r"""A run configuration, and the question it answers."""

    name: str
    question: str
    model: dict[str, Any]
    training: dict[str, Any]


def _variants() -> tuple[Variant, ...]:
    return (
        Variant(
            "baseline",
            "the configuration as it is",
            {},
            {},
        ),
        Variant(
            "no_z_loss",
            "what the logit z-loss costs",
            {"z_loss_coef": 0.0},
            {},
        ),
        Variant(
            "no_lens",
            "what the per-head read lens costs",
            {"attention": {"key_lens": False}},
            {},
        ),
        Variant(
            "no_recency",
            "what the recency prior costs",
            {"recency": {"mode": "none"}},
            {},
        ),
        Variant(
            "no_checkpointing",
            "what recomputing the activations costs (and the memory it frees)",
            {},
            {"activation_checkpointing": False},
        ),
        Variant(
            "workers3",
            "what the data pipeline costs",
            {},
            {"num_workers": 3},
        ),
        Variant(
            "batch32",
            "whether one bigger microbatch beats several small ones",
            {},
            {"batch_size": 32, "gradient_accumulation_steps": 1},
        ),
    )


def _apply(instance: Any, overrides: dict[str, Any]) -> Any:
    r"""
    Returns a copy of the dataclass config with a few fields replaced.

    A nested config is its own dataclass, so an override that touches it is
    applied to that dataclass itself instead of replacing it with a dict.

    """

    values: dict[str, Any] = {}
    for field in dataclasses.fields(instance):
        current = getattr(instance, field.name)
        if field.name not in overrides:
            values[field.name] = current
            continue
        override = overrides[field.name]
        if dataclasses.is_dataclass(current) and isinstance(override, dict):
            values[field.name] = _apply(current, override)
        else:
            values[field.name] = override
    unknown = set(overrides) - {field.name for field in dataclasses.fields(instance)}
    if unknown:
        raise SystemExit(f"unknown settings: {', '.join(sorted(unknown))}")
    return replace(instance, **values)


def _build(
    base: nexusConfig,
    variant: Variant,
    steps: int,
    checkpoint_dir: Path,
) -> Trainer:
    model = _apply(base.model, variant.model)
    training = _apply(base.training, variant.training)
    training = replace(
        training,
        max_steps=steps,
        warmup_steps=min(base.training.warmup_steps, max(1, steps - 1)),
        log_every_steps=0,
        save_every_steps=0,
    )
    config = nexusConfig(model=model, training=training)
    return Trainer(
        model=nexusForCausalLM(config.model),
        config=config,
        checkpoint_manager=CheckpointManager(checkpoint_dir),
    )


def _records(dataset: Path, tokenizer: Path | None, limit: int) -> list[list[int]]:
    if tokenizer is not None and tokenizer.exists():
        from training.tokenizer import load_tokenizer

        tokenizer_module = load_tokenizer(tokenizer)
        texts: list[str] = []
        with dataset.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text") if isinstance(record, dict) else record
                if isinstance(text, str):
                    texts.append(text)
                if len(texts) >= limit:
                    break
        return [tokenizer_module.encode(text) for text in texts]
    tokens: list[list[int]] = []
    with dataset.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            ids = record.get("input_ids") if isinstance(record, dict) else None
            if isinstance(ids, list):
                tokens.append([int(token) for token in ids])
            if len(tokens) >= limit:
                break
    return tokens


def _measure(
    trainer: Trainer,
    dataset: PackedTokenDataset,
    steps: int,
) -> tuple[float, float, float]:
    r"""Returns seconds per step, tokens per second, and peak bytes."""

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    step0 = trainer.state.global_step
    tokens0 = float(trainer.state.tokens_seen)
    start = time.perf_counter()
    trainer.train(dataset, max_steps=step0 + steps)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    delta_steps = max(1, trainer.state.global_step - step0)
    tokens = float(trainer.state.tokens_seen) - tokens0
    peak = 0.0
    if torch.cuda.is_available():
        peak = float(torch.cuda.max_memory_allocated())
    return elapsed / delta_steps, tokens / max(elapsed, 1e-9), peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--records", type=int, default=2000)
    parser.add_argument(
        "--variants",
        default="baseline",
        help="comma separated variant names, or 'all'",
    )
    args = parser.parse_args()

    base = load_config(args.config)
    if not isinstance(base, nexusConfig):
        raise SystemExit("the config must be a full nexus configuration")
    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    known = {variant.name: variant for variant in _variants()}
    if names == ["all"]:
        names = list(known)
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"unknown variants: {', '.join(unknown)}")

    records = _records(args.dataset, args.tokenizer, args.records)
    if not records:
        raise SystemExit("the dataset yielded no records")
    sequence_length = base.training.sequence_length
    dataset = PackedTokenDataset(records, sequence_length)

    import tempfile

    print(f"{'variant':22s} {'s/step':>8s} {'tokens/s':>12s} {'peak MiB':>10s}  question")
    baseline: float | None = None
    with tempfile.TemporaryDirectory(prefix="nexus_bench_variants_") as work_dir:
        root = Path(work_dir)
        for name in names:
            variant = known[name]
            trainer = _build(base, variant, args.warmup_steps + args.steps, root)
            if args.warmup_steps > 0:
                _measure(trainer, dataset, args.warmup_steps)
            seconds, tokens_per_second, peak = _measure(trainer, dataset, args.steps)
            if baseline is None:
                baseline = seconds
            speedup = baseline / seconds if seconds else 0.0
            print(
                f"{name:22s} {seconds:8.3f} {tokens_per_second:12.0f} {peak / 2**20:10.0f}  "
                f"{variant.question} ({speedup:.2f}x)"
            )
            del trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
