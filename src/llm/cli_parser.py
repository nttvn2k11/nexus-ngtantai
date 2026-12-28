"""Bộ dựng parser argparse cho CLI nexus."""

from __future__ import annotations

import argparse
from pathlib import Path

from llm.cli_commands import _add_config_argument


def build_parser() -> argparse.ArgumentParser:
    from model.config import SPEED_PRESETS

    parser = argparse.ArgumentParser(prog="nexus", description="MoE long-context LLM framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run pretraining or fine-tuning")
    _add_config_argument(train)
    train.add_argument(
        "--dataset",
        "--data",
        dest="dataset",
        action="extend",
        nargs="+",
        required=True,
        help=(
            "One or more JSON, JSONL, or text training datasets, or a single packed "
            "cache directory built by 'nexus cache'"
        ),
    )
    train.add_argument("--tokenizer", help="Tokenizer directory or file")
    train.add_argument("--output", help="Checkpoint output directory")
    train.add_argument("--resume", action="store_true", help="Resume the latest checkpoint")
    train.add_argument(
        "--init-from",
        dest="init_from",
        type=Path,
        default=None,
        help=(
            "nexus checkpoint directory (model.safetensors + config.json, e.g. written by "
            "python -m tools.port_hf_checkpoint) whose weights AND geometry seed this run "
            "instead of a fresh initialization"
        ),
    )
    train.add_argument(
        "--init-dtype",
        dest="init_dtype",
        choices=["fp32", "float32", "bf16", "bfloat16", "fp16", "float16"],
        default="fp32",
        help="dtype of the seeded weights; the trainer never casts, so this is the master dtype",
    )
    train.add_argument(
        "--max-batches-per-epoch",
        dest="max_batches_per_epoch",
        type=int,
        default=None,
        help="Cap microbatches per epoch; required for multi-rank streaming datasets",
    )
    train.add_argument(
        "--max-steps",
        dest="max_steps",
        type=int,
        default=None,
        help="Steps in the run, and the horizon its schedule is drawn over",
    )
    train.add_argument(
        "--learning-rate",
        dest="learning_rate",
        type=float,
        default=None,
        help="Peak learning rate, overriding the configuration",
    )
    train.add_argument(
        "--warmup-steps",
        dest="warmup_steps",
        type=int,
        default=None,
        help="Warmup steps of the schedule, overriding the configuration",
    )
    train.add_argument(
        "--min-lr-ratio",
        dest="min_lr_ratio",
        type=float,
        default=None,
        help="Floor the cosine decays to, as a fraction of the peak",
    )
    train.add_argument(
        "--clip-grad-norm",
        dest="clip_grad_norm",
        type=float,
        default=None,
        help="Clip gradients by this global norm; 0 disables clipping",
    )
    train.add_argument(
        "--mixed-precision",
        dest="mixed_precision",
        choices=["none", "fp16", "bf16", "fp32"],
        default=None,
        help="Precision of the training step, overriding the configuration",
    )
    train.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=None,
        help="Data loader workers, overriding the configuration",
    )
    train.add_argument(
        "--speed",
        dest="speed_preset",
        choices=sorted(SPEED_PRESETS),
        default=None,
        help=(
            "Speed preset applied to the settings left at their defaults: "
            "'auto' follows the running hardware, a name pins a hardware segment"
        ),
    )
    train.add_argument(
        "--seed",
        dest="seed",
        type=int,
        default=None,
        help="Seed of the run, overriding the configuration",
    )
    train.add_argument(
        "--reset-step",
        dest="reset_step",
        action="store_true",
        help=(
            "Start a new phase from the resumed checkpoint: the weights and the "
            "optimizer come from it, the step, the token count and the schedule "
            "start over, and the phase may run at its own peak learning rate"
        ),
    )
    train.add_argument(
        "--trusted",
        dest="trusted",
        action="store_true",
        help="Allow loading checkpoints that require arbitrary object deserialization",
    )

    cache = subparsers.add_parser(
        "cache",
        help="Pack tokenized data into a memory-mapped training cache",
    )
    cache.add_argument(
        "--dataset",
        "--data",
        dest="dataset",
        action="extend",
        nargs="+",
        required=True,
        help="JSON, JSONL, or text datasets to pack (records may already carry input_ids)",
    )
    cache.add_argument("--output", required=True, help="Cache directory to create")
    cache.add_argument(
        "--sequence-length",
        dest="sequence_length",
        type=int,
        required=True,
        help="Packed sequence length; must match the training configuration",
    )
    cache.add_argument("--tokenizer", help="Tokenizer directory or file")
    cache.add_argument(
        "--shard-sequences",
        dest="shard_sequences",
        type=int,
        default=None,
        help="Sequences per .npy shard (default: 4096)",
    )
    cache.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing cache directory",
    )

    evaluate = subparsers.add_parser("evaluate", help="Run an evaluation suite")
    _add_config_argument(evaluate)
    evaluate.add_argument(
        "--suite",
        choices=["all", "language", "knowledge", "reasoning", "coding", "long_context", "agent"],
        default="all",
    )
    evaluate.add_argument("--checkpoint", help="Optional checkpoint directory or file")
    evaluate.add_argument("--datasets", help="Optional JSON mapping of suite datasets/evaluators")
    evaluate.add_argument(
        "--tokenizer",
        help="Tokenizer directory or file",
    )
    evaluate.add_argument(
        "--output",
        help="Optional evaluation artifact path; omit to write no artifact at all",
    )

    benchmark = subparsers.add_parser("benchmark", help="Run efficiency and quality benchmarks")
    _add_config_argument(benchmark)
    benchmark.add_argument("--checkpoint", help="Optional checkpoint directory or file")
    benchmark.add_argument(
        "--output",
        default="benchmark_results.json",
        help="Raw result artifact path",
    )

    profile = subparsers.add_parser("profile", help="Profile training or inference")
    _add_config_argument(profile)
    profile.add_argument("--mode", choices=["training", "inference"], default="inference")
    profile.add_argument("--checkpoint", help="Optional checkpoint directory or file")
    profile.add_argument(
        "--output",
        default="profile_results.json",
        help="Raw profile artifact path",
    )

    convert = subparsers.add_parser("convert", help="Convert a checkpoint or model format")
    _add_config_argument(convert)
    convert.add_argument("--checkpoint", required=True, help="Input checkpoint")
    convert.add_argument("--output", required=True, help="Output path")
    convert.add_argument(
        "--format",
        choices=["safetensors", "pytorch", "gguf"],
        default="safetensors",
    )

    serve = subparsers.add_parser("serve", help="Start the HTTP inference server")
    _add_config_argument(serve)
    serve.add_argument("--checkpoint", required=True, help="Checkpoint directory or file")
    serve.add_argument("--tokenizer", help="Tokenizer directory or file")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", help="Inference device")
    serve.add_argument("--api-key", help="Require this API key for completion endpoints")
    serve.add_argument("--max-prompt-tokens", type=int, help="Maximum prompt length in tokens")
    serve.add_argument(
        "--max-body-bytes",
        type=int,
        default=16 * 1024 * 1024,
        help="Maximum completion request body size (default: 16MiB)",
    )
    serve.add_argument("--max-output-tokens", type=int, help="Maximum generated tokens per stage")
    serve.add_argument(
        "--lookahead",
        action="store_true",
        help="enable lossless n-gram lookahead decoding (faster token generation)",
    )
    serve.add_argument(
        "--lookahead-candidates",
        type=int,
        default=8,
        help="maximum lookahead candidates per verification step (default: 8)",
    )
    serve.add_argument(
        "--max-queue-size",
        type=int,
        default=128,
        help="Maximum pending completion requests (default: 128)",
    )

    chat = subparsers.add_parser(
        "chat",
        help="Run one prompt against a Hugging Face model directory",
    )
    chat.add_argument("--model", required=True, help="Hugging Face model directory")
    chat.add_argument(
        "--tokenizer",
        help="Tokenizer directory or file; defaults to the model directory, which a "
        "training checkpoint does not carry (it stores tokenizer metadata only)",
    )
    chat.add_argument(
        "--prompt",
        help="Prompt text; omit it for an interactive multi-turn session (Ctrl-D to exit)",
    )
    chat.add_argument("--max-new-tokens", type=int, default=128)
    chat.add_argument("--temperature", type=float, default=0.0)
    chat.add_argument("--device", default=None)
    chat.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    chat.add_argument(
        "--lookahead",
        action="store_true",
        help="enable lossless n-gram lookahead decoding (faster token generation)",
    )
    chat.add_argument(
        "--lookahead-candidates",
        type=int,
        default=8,
        help="maximum lookahead candidates per verification step (default: 8)",
    )
    chat.add_argument("--raw", action="store_true", help="Use the prompt without ChatML wrapping")

    multimodal = subparsers.add_parser(
        "multimodal",
        help="Run one prompt with image, video, or audio conditioning",
    )
    _add_config_argument(multimodal)
    multimodal.add_argument("--checkpoint", required=True, help="Checkpoint directory or file")
    multimodal.add_argument("--tokenizer", help="Tokenizer directory or file")
    multimodal.add_argument(
        "--image",
        action="append",
        default=[],
        help="Image file (numpy .npy, [3, height, width]); repeatable",
    )
    multimodal.add_argument(
        "--video",
        action="append",
        default=[],
        help="Video file (numpy .npy, [frames, 3, height, width]); repeatable",
    )
    multimodal.add_argument(
        "--audio",
        action="append",
        default=[],
        help="Log-mel spectrogram file (numpy .npy, [mel, time]); repeatable",
    )
    multimodal.add_argument("--prompt", required=True, help="Prompt text")
    multimodal.add_argument("--max-new-tokens", type=int, default=256)
    multimodal.add_argument("--temperature", type=float, default=0.0)
    multimodal.add_argument("--top-p", type=float, default=0.95)
    multimodal.add_argument("--device", help="Inference device")

    return parser
