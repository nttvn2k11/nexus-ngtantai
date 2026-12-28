r"""Subcommands of the nexus command-line interface."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from training.chat import CHATML_END, CHATML_START, CHATML_SYSTEM
from training.dataset import FileTokenRecords as _FileTokenRecords

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _command_config(path: str, loader: Callable[[str], Any] | None) -> Any:
    if loader is not None:
        return loader(path)
    from model.config import load_config

    return load_config(path)


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file")


def _load_checkpoint_config(directory: Path) -> Any:
    r"""
    Reads the model configuration that a saved model directory describes.

    A converted export writes ``config.json`` ; a training checkpoint writes the same mapping to
    ``metadata.json`` under the ``model_config`` key. Both are the model configuration's
    ``to_dict`` , so reading either file is equivalent.
    """

    config_path = directory / "config.json"
    if config_path.is_file():
        document = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"model config not found in {directory}: it holds neither config.json "
                "(an exported model) nor metadata.json (a training checkpoint)"
            )
        document = json.loads(metadata_path.read_text(encoding="utf-8")).get("model_config")
    if not isinstance(document, Mapping):
        raise TypeError(
            f"{config_path if config_path.is_file() else directory} must hold "
            "a JSON object describing the model configuration"
        )
    from model.config import ModelConfig

    return ModelConfig.from_dict(document)


def _build_model(config: Any) -> Any:
    r"""Builds the decoder model described by a configuration."""

    from model.core.model import nexusForCausalLM

    model_config = getattr(config, "model", config)
    return nexusForCausalLM(model_config)


def _require_path(value: str | Path, label: str) -> Path:
    r"""Reports a clear error when a command references a nonexistent artifact."""

    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)


def _write_artifact(path: Path, payload: Any) -> None:
    r"""Writes exactly one explicit output file, with no directory-creation side effects."""

    parent = path.parent
    if not parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {parent}")
    path.write_text(_dump(payload), encoding="utf-8")


def _report_unmeasured(*, artifact_label: str, command: str) -> int:
    r"""Returns a failure exit code when nothing was actually measured."""

    print(
        f"nexus {command}: no measured record was produced, so nothing is "
        f"benchmarked; see the BENCHMARKED reasons in {artifact_label}",
        file=sys.stderr,
    )
    return 1


def _load_dataset_manifest(value: str | None) -> Mapping[str, Any] | None:
    if not value:
        return None
    from evaluation.benchmark import SUITES

    path = _require_path(value, "evaluation dataset manifest")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"evaluation dataset manifest is not valid JSON: {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"evaluation dataset manifest must be a JSON object: {path}")
    unknown = sorted(set(payload) - set(SUITES))
    if unknown:
        raise ValueError(
            f"unknown evaluation suites in manifest {path}: {unknown}; "
            f"expected any of {sorted(SUITES)}"
        )
    return payload


def _seed_from_checkpoint(config: Any, directory: Path, dtype: str) -> tuple[Any, Any]:
    r"""
    Builds the model from a nexus checkpoint directory to initialize a new run.

    The checkpoint's ``config.json`` IS the source of truth: the weight loader checks each
    tensor against the schema of the model built from it, so a YAML describing a different stack
    cannot "win" -- it just makes every tensor report as extra or missing. Here the YAML's model
    part is therefore replaced by the checkpoint's, along with a warning when they differ.
    """

    from model.config import ModelConfig
    from model.core.model import nexusForCausalLM

    model_json = directory / "config.json"
    if not model_json.is_file():
        raise FileNotFoundError(
            f"{directory} has no config.json; a --init-from directory must be a nexus "
            "checkpoint layout, e.g. the output of python -m tools.port_hf_checkpoint"
        )
    checkpoint_config = ModelConfig.from_json(model_json)
    if checkpoint_config.to_dict() != config.model.to_dict():
        warnings.warn(
            f"--init-from overrides the model block of the YAML: the checkpoint is "
            f"{checkpoint_config.num_parameters:,} parameters with vocab_size "
            f"{checkpoint_config.vocab_size}, the YAML describes "
            f"{config.model.num_parameters:,} with vocab_size {config.model.vocab_size}",
            stacklevel=2,
        )
    if dtype not in ("fp32", "float32"):
        warnings.warn(
            f"--init-dtype {dtype}: parameters, gradients and optimizer states all keep "
            "that dtype, so the seeded weights are the master weights. Use fp32 unless "
            "the memory budget leaves no choice.",
            stacklevel=2,
        )
    seeded = nexusForCausalLM.from_checkpoint(directory, config=checkpoint_config, dtype=dtype)
    return dataclasses.replace(config, model=checkpoint_config), seeded


def _train(args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None) -> int:
    from training.checkpoint import CheckpointManager
    from training.dataset import PackedTokenDataset
    from training.tokenizer import load_tokenizer
    from training.trainer.trainer import train_from_config

    config = _command_config(args.config, config_loader)
    overrides = {
        "max_steps": getattr(args, "max_steps", None),
        "learning_rate": getattr(args, "learning_rate", None),
        "warmup_steps": getattr(args, "warmup_steps", None),
        "min_lr_ratio": getattr(args, "min_lr_ratio", None),
        "clip_grad_norm": getattr(args, "clip_grad_norm", None),
        "mixed_precision": getattr(args, "mixed_precision", None),
        "num_workers": getattr(args, "num_workers", None),
        "speed_preset": getattr(args, "speed_preset", None),
        "seed": getattr(args, "seed", None),
    }
    applied = {name: value for name, value in overrides.items() if value is not None}
    if applied:
        config = dataclasses.replace(
            config,
            training=dataclasses.replace(config.training, **applied),
        )
    max_batches = getattr(args, "max_batches_per_epoch", None)
    if max_batches is not None:
        config = dataclasses.replace(
            config,
            training=dataclasses.replace(config.training, max_batches_per_epoch=max_batches),
        )
    paths = [Path(value) for value in args.dataset]
    seeded_model: Any | None = None
    init_from = getattr(args, "init_from", None)
    if init_from is not None:
        if args.resume:
            raise ValueError(
                "--init-from seeds a fresh run from a checkpoint's weights, while --resume "
                "continues a nexus training run with its own optimizer and step. Pass one, "
                "not both."
            )
        config, seeded_model = _seed_from_checkpoint(
            config,
            init_from,
            getattr(args, "init_dtype", "fp32"),
        )
    cache_dir = paths[0] if len(paths) == 1 and (paths[0] / "manifest.json").is_file() else None
    if cache_dir is None:
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"training dataset not found: {', '.join(missing)}")
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    if tokenizer is not None:
        model_vocab = config.model.vocab_size
        tokenizer_vocab = tokenizer.vocab_size
        if tokenizer_vocab > model_vocab:
            raise ValueError(
                f"tokenizer vocab_size ({tokenizer_vocab}) exceeds the model vocab_size "
                f"({model_vocab}); retrain the tokenizer with vocab_size <= {model_vocab} or "
                "raise the model's vocab_size"
            )
        if tokenizer_vocab == model_vocab and getattr(
            getattr(tokenizer, "config", None),
            "byte_fallback",
            False,
        ):
            warnings.warn(
                f"byte_fallback tokenizer vocab_size ({tokenizer_vocab}) exactly equals the "
                f"model vocab_size ({model_vocab}); byte-fallback ids reach {model_vocab - 1}, "
                "so retraining with more data could push them out of range",
                stacklevel=2,
            )
    if cache_dir is not None:
        from training.cache import CachedPackedDataset, tokenizer_fingerprint

        dataset: Any = CachedPackedDataset(cache_dir)
        if dataset.sequence_length != config.training.sequence_length:
            raise ValueError(
                f"packed cache {cache_dir} was built for sequence_length="
                f"{dataset.sequence_length}, but the configuration trains at "
                f"sequence_length={config.training.sequence_length}; rebuild it with "
                "'nexus cache --sequence-length ...'"
            )
        if tokenizer is not None:
            cached_fingerprint = dataset.tokenizer_sha256
            current_fingerprint = tokenizer_fingerprint(tokenizer)
            if (
                cached_fingerprint is not None
                and current_fingerprint is not None
                and cached_fingerprint != current_fingerprint
            ):
                raise ValueError(
                    f"packed cache {cache_dir} was built with a different tokenizer; "
                    "rebuild the cache with the tokenizer this run trains with"
                )
    else:
        source = _FileTokenRecords(paths, tokenizer)
        for path in paths:
            probe = source.records_for([path])
            try:
                first_record = next(probe, None)
            finally:
                probe.close()
            if first_record is None or not first_record.input_ids:
                raise ValueError(f"training dataset produced no usable records: {path}")
        dataset = PackedTokenDataset(
            source,
            config.training.sequence_length,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            pad_token_id=getattr(tokenizer, "pad_token_id", 0) or 0,
        )
    trainer_kwargs: dict[str, Any] = {}
    if args.output:
        trainer_kwargs["checkpoint_manager"] = CheckpointManager(args.output)
    if seeded_model is not None:
        trainer_kwargs["model"] = seeded_model
    result = train_from_config(
        config,
        dataset=dataset,
        tokenizer=tokenizer,
        resume=args.resume,
        reset_step=getattr(args, "reset_step", False),
        trusted=getattr(args, "trusted", False),
        **trainer_kwargs,
    )
    if result.global_step <= 0:
        print(
            f"nexus train: no optimizer steps were taken "
            f"(global_step={result.global_step}, skipped_steps={result.skipped_steps}); "
            "see the training log for the reason",
            file=sys.stderr,
        )
        return 1
    if result.speed is not None:
        throughput = result.speed.get("throughput", {})
        print(
            f"nexus train: preset={result.speed.get('preset')} "
            f"tokens_per_second={throughput.get('tokens_per_second')} "
            f"tokens_per_second_recent={throughput.get('tokens_per_second_recent')}"
        )
    return 0


def _cache(args: argparse.Namespace) -> int:
    from training.cache import DEFAULT_SHARD_SEQUENCES, build_packed_cache
    from training.tokenizer import load_tokenizer

    paths = [Path(value) for value in args.dataset]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"training dataset not found: {', '.join(missing)}")
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    manifest = build_packed_cache(
        _FileTokenRecords(paths, tokenizer),
        args.output,
        sequence_length=args.sequence_length,
        tokenizer=tokenizer,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=getattr(tokenizer, "pad_token_id", 0) or 0,
        shard_sequences=(
            args.shard_sequences if args.shard_sequences is not None else DEFAULT_SHARD_SEQUENCES
        ),
        overwrite=args.overwrite,
        source=json.dumps([str(path) for path in paths]),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _evaluate(
    args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None
) -> int:
    from evaluation.benchmark import has_benchmarked_results, run_evaluation

    config = _command_config(args.config, config_loader)
    if args.checkpoint is not None:
        _require_path(args.checkpoint, "checkpoint")
    datasets = _load_dataset_manifest(args.datasets)
    if args.tokenizer is not None and datasets is not None:
        tokenizer_path = str(_require_path(args.tokenizer, "tokenizer"))
        patched: dict[str, Any] = {}
        for suite_name, entry in datasets.items():
            if isinstance(entry, Mapping):
                copied = dict(entry)
                copied.setdefault("tokenizer", tokenizer_path)
                patched[suite_name] = copied
            else:
                patched[suite_name] = entry
        datasets = patched
    output_path = Path(args.output) if args.output else None
    result = run_evaluation(
        config,
        args.checkpoint,
        suite=args.suite,
        datasets=datasets,
        write_artifact=False,
    )
    print(_dump(result))
    if output_path is not None:
        _write_artifact(output_path, result)
    if not has_benchmarked_results(result):
        return _report_unmeasured(artifact_label="the evaluation artifact", command="evaluate")
    return 0


def _benchmark(
    args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None
) -> int:
    from tools.benchmark import has_benchmarked_records, run_benchmark_cli

    config = _command_config(args.config, config_loader)
    if args.checkpoint is not None:
        _require_path(args.checkpoint, "checkpoint")
    result = run_benchmark_cli(config, checkpoint=args.checkpoint, write_artifact=False)
    _write_artifact(Path(args.output), result)
    print(_dump(result))
    if not has_benchmarked_records(result):
        return _report_unmeasured(artifact_label="the benchmark artifact", command="benchmark")
    return 0


def _profile(args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None) -> int:
    from tools.benchmark import has_benchmarked_records
    from tools.profile import run_profile_cli

    config = _command_config(args.config, config_loader)
    if args.checkpoint is not None:
        _require_path(args.checkpoint, "checkpoint")
    result = run_profile_cli(
        config,
        mode=args.mode,
        checkpoint=args.checkpoint,
        write_artifact=False,
    )
    _write_artifact(Path(args.output), result)
    print(_dump(result))
    if not has_benchmarked_records(result):
        return _report_unmeasured(artifact_label="the profile artifact", command="profile")
    return 0


def _convert(args: argparse.Namespace) -> int:
    from training.checkpoint import convert_checkpoint

    _require_path(args.checkpoint, "checkpoint")
    result = convert_checkpoint(args.checkpoint, args.output, target_format=args.format)
    print(_dump(result))
    return 0


def _serve(args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None) -> int:
    import uvicorn

    from inference.lookahead import LookaheadConfig
    from inference.server.server import create_app
    from training.tokenizer import load_tokenizer

    if args.host not in _LOCAL_HOSTS and not args.api_key:
        raise ValueError("--api-key is required when binding the server to a public host")
    if not 1 <= args.port <= 65535:
        raise ValueError(f"--port must be between 1 and 65535, got {args.port}")
    config = _command_config(args.config, config_loader)
    checkpoint = _require_path(args.checkpoint, "checkpoint")
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else checkpoint
    try:
        tokenizer = load_tokenizer(tokenizer_path)
    except Exception as exc:
        raise ValueError(
            "no usable tokenizer for serving: pass --tokenizer or use a checkpoint that "
            f"embeds one ({type(exc).__name__}: {exc})"
        ) from exc
    app = create_app(
        config,
        str(checkpoint),
        tokenizer=tokenizer,
        device=args.device,
        api_key=args.api_key,
        max_prompt_tokens=args.max_prompt_tokens,
        max_body_bytes=args.max_body_bytes,
        max_output_tokens=args.max_output_tokens,
        max_queue_size=args.max_queue_size,
        lookahead=(
            LookaheadConfig(max_candidates=args.lookahead_candidates) if args.lookahead else None
        ),
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _media_array(path: Path, modality: str) -> Any:
    r"""Loads a .npy media file and checks rank and channel count per modality."""

    import numpy as np

    array = np.load(path, allow_pickle=False)
    if modality == "image":
        if array.ndim not in {3, 4}:
            raise ValueError(
                f"image must be a 3D or 4D numpy array [3, height, width], got {array.ndim}D"
            )
        if array.shape[-3] != 3:
            raise ValueError(f"image must have 3 color channels, got shape {array.shape}")
        if not np.isfinite(array).all() or bool((array < 0).any()) or bool((array > 1).any()):
            raise ValueError("image must contain finite values in [0, 1]")
        return array
    if modality == "video":
        if array.ndim != 4:
            raise ValueError(
                f"video must be a 4D numpy array [frames, 3, height, width], got {array.ndim}D"
            )
        if array.shape[1] != 3:
            raise ValueError(f"video must have 3 color channels, got {array.shape[1]}")
        if not np.isfinite(array).all() or bool((array < 0).any()) or bool((array > 1).any()):
            raise ValueError("video must contain finite values in [0, 1]")
        return array
    if array.ndim not in {2, 3}:
        raise ValueError(f"audio must be a 2D or 3D numpy array [mel, time], got {array.ndim}D")
    if not np.isfinite(array).all():
        raise ValueError("audio must contain finite values")
    return array


def _load_multimodal_media(args: argparse.Namespace) -> dict[str, list[Any]]:
    r"""Loads every requested media file, grouped by modality, in flag order."""

    import numpy as np
    import torch

    media: dict[str, list[Any]] = {}
    for modality in ("image", "video", "audio"):
        paths = getattr(args, modality, None) or []
        if not paths:
            continue
        items: list[Any] = []
        for value in paths:
            path = _require_path(value, f"{modality} file")
            items.append(torch.from_numpy(np.ascontiguousarray(_media_array(path, modality))))
        media[modality] = items
    return media


def _multimodal(
    args: argparse.Namespace, *, config_loader: Callable[[str], Any] | None = None
) -> int:
    import torch

    from inference.engine.engine import InferenceEngine
    from model.config import nexusConfig
    from model.multimodal import MultimodalEncoder, prepare_images, prepare_spectrogram
    from model.video import prepare_frames
    from training.tokenizer import load_tokenizer

    config = _command_config(args.config, config_loader)
    checkpoint = _require_path(args.checkpoint, "checkpoint")
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    if tokenizer is None:
        raise ValueError("--tokenizer is required for multimodal inference")
    raw_media = _load_multimodal_media(args)
    if not raw_media:
        raise ValueError(
            "at least one of --image, --video, or --audio is required for multimodal inference"
        )
    nexus_config = config if isinstance(config, nexusConfig) else nexusConfig(model=config)
    prepared: dict[str, list[Any]] = {}
    for modality, items in raw_media.items():
        if modality == "image":
            prepared[modality] = [
                prepare_images(item, nexus_config.multimodal.image) for item in items
            ]
        elif modality == "audio":
            prepared[modality] = [
                prepare_spectrogram(item, nexus_config.multimodal.audio) for item in items
            ]
        else:
            prepared[modality] = [prepare_frames(item, nexus_config.video) for item in items]
    if args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be non-negative, got {args.max_new_tokens}")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError(f"--temperature must be finite and non-negative, got {args.temperature}")
    if not math.isfinite(args.top_p) or not 0.0 < args.top_p <= 1.0:
        raise ValueError(f"--top-p must be finite and in (0, 1], got {args.top_p}")
    model_config = nexus_config.model
    engine = InferenceEngine(
        model_config,
        nexus_config.inference,
        checkpoint=str(checkpoint),
        tokenizer=tokenizer,
        device=args.device,
    )
    encoder = MultimodalEncoder(
        nexus_config.multimodal,
        hidden_size=model_config.hidden_size,
        video=nexus_config.video,
    ).to(engine.device)
    encoder.eval()
    with torch.inference_mode():
        prefix_embeds = encoder.prefix_embeddings(
            {
                modality: [item.to(engine.device) for item in items]
                for modality, items in prepared.items()
            }
        )
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("prompt encoded to zero tokens")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    generated = engine.generate_multimodal(
        input_ids,
        prefix_embeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    response_ids = generated[0, len(prompt_ids) :].tolist()
    print(tokenizer.decode(response_ids, skip_special_tokens=True))
    return 0


def _chat(args: argparse.Namespace) -> int:
    import torch

    from inference.engine.engine import build_inference_engine
    from inference.lookahead import LookaheadConfig
    from model.config import InferenceConfig
    from training.tokenizer import load_tokenizer

    model_path = Path(args.model)
    if not model_path.is_dir():
        raise ValueError(f"model directory does not exist: {model_path}")
    if args.max_new_tokens <= 0:
        raise ValueError(f"--max-new-tokens must be positive, got {args.max_new_tokens}")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError(f"--temperature must be finite and non-negative, got {args.temperature}")
    model_config = _load_checkpoint_config(model_path)
    tokenizer_source = _require_path(args.tokenizer, "tokenizer") if args.tokenizer else model_path
    tokenizer = load_tokenizer(tokenizer_source)
    prompt = args.prompt
    lookahead = (
        LookaheadConfig(max_candidates=args.lookahead_candidates) if args.lookahead else None
    )
    engine = build_inference_engine(
        model_config,
        InferenceConfig(default_dtype=args.dtype, block_size=8),
        checkpoint=str(model_path),
        tokenizer=tokenizer,
        device=args.device,
        lookahead=lookahead,
    )
    system = "" if args.raw else f"{CHATML_START}system\n{CHATML_SYSTEM}{CHATML_END}\n"
    stop_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and not isinstance(eos_id, bool) and eos_id >= 0:
        stop_ids.append(eos_id)
    if not args.raw:
        token_to_id = getattr(tokenizer, "token_to_id", None)
        if callable(token_to_id):
            im_end_id = token_to_id(CHATML_END)
            if (
                isinstance(im_end_id, int)
                and not isinstance(im_end_id, bool)
                and im_end_id >= 0
                and im_end_id not in stop_ids
            ):
                stop_ids.append(im_end_id)
    stop_tuple = tuple(stop_ids)
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
    }
    if stop_tuple:
        generate_kwargs["stop_token_ids"] = stop_tuple

    def reply(history: list[int], turn: str) -> list[int]:
        wrapped = ("" if history else system) + (
            f"{CHATML_START}user\n{turn}{CHATML_END}\n{CHATML_START}assistant\n"
        )
        ids = history + tokenizer.encode(wrapped, add_special_tokens=False)
        max_ctx = getattr(model_config, "max_context_length", 0)
        if max_ctx > 0:
            budget = max_ctx - args.max_new_tokens
            if budget <= 0:
                raise ValueError(
                    f"--max-new-tokens ({args.max_new_tokens}) must be smaller than "
                    f"max_context_length ({max_ctx})"
                )
            if len(ids) > budget:
                ids = ids[-budget:]
        generated = engine.generate(
            torch.tensor([ids], dtype=torch.long),
            **generate_kwargs,
        )
        answer_ids = generated[0, len(ids) :].tolist()
        while answer_ids and answer_ids[-1] in stop_tuple:
            answer_ids.pop()
        print(tokenizer.decode(answer_ids, skip_special_tokens=True))
        sys.stdout.flush()
        return ids + answer_ids + tokenizer.encode(f"{CHATML_END}\n", add_special_tokens=False)

    if prompt is not None and args.raw:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            raise ValueError("prompt encoded to zero tokens")
        max_ctx = getattr(model_config, "max_context_length", 0)
        if max_ctx > 0:
            budget = max_ctx - args.max_new_tokens
            if budget <= 0:
                raise ValueError(
                    f"--max-new-tokens ({args.max_new_tokens}) must be smaller than "
                    f"max_context_length ({max_ctx})"
                )
            if len(ids) > budget:
                ids = ids[-budget:]
        generated = engine.generate(
            torch.tensor([ids], dtype=torch.long),
            **generate_kwargs,
        )
        print(tokenizer.decode(generated[0, len(ids) :].tolist(), skip_special_tokens=True))
        return 0
    if prompt is not None:
        reply([], prompt)
        return 0
    history: list[int] = []
    while True:
        try:
            turn = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not turn or turn in {":q", "exit", "quit"}:
            return 0
        history = reply(history, turn)
