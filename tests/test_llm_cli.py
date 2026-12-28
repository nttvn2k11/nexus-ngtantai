r"""Tests for the nexus CLI."""

from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest

import llm.cli as cli
from llm.cli import build_parser
from training.dataset import TokenizedRecord

_TINY_CONFIG = """
name: tiny-cli
model:
  vocab_size: 64
  hidden_size: 32
  num_layers: 2
  num_attention_heads: 4
  shared_kv_heads: 2
  head_dimension: 8
  intermediate_size: 64
  max_context_length: 128
training:
  sequence_length: 16
  max_steps: 1
  warmup_steps: 0
inference:
  block_size: 8
  default_dtype: float32
  max_new_tokens: 1
  temperature: 0.0
  top_p: 1.0
"""


def _tiny_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(_TINY_CONFIG, encoding="utf-8")
    return path


def test_build_parser_has_subcommands() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--help"])


def test_parser_train_requires_config() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["train"])


def test_parser_serve_requires_checkpoint() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["serve"])


def test_parser_train_accepts_datasets_tokenizer_and_output() -> None:
    args = build_parser().parse_args(
        [
            "train",
            "--config",
            "cfg.yaml",
            "--dataset",
            "one.jsonl",
            "two.txt",
            "--dataset",
            "three.jsonl",
            "--tokenizer",
            "tokenizer.json",
            "--output",
            "checkpoints",
        ]
    )
    assert args.dataset == ["one.jsonl", "two.txt", "three.jsonl"]
    assert args.tokenizer == "tokenizer.json"
    assert args.output == "checkpoints"


def test_parser_train_accepts_a_speed_preset() -> None:
    args = build_parser().parse_args(
        ["train", "--config", "cfg.yaml", "--dataset", "one.jsonl", "--speed", "auto"]
    )
    assert args.speed_preset == "auto"
    assert (
        build_parser()
        .parse_args(["train", "--config", "cfg.yaml", "--dataset", "one.jsonl"])
        .speed_preset
        is None
    )


def test_train_passes_dataset_tokenizer_and_output_to_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import training.trainer.trainer as trainer
    from model.config import ModelConfig, nexusConfig
    from training.checkpoint import CheckpointManager
    from training.dataset import PackedTokenDataset

    config = nexusConfig(
        model=ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=4,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
        )
    )
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"input_ids": [0, 1, 2, 3, 4, 5, 6, 7]}\n', encoding="utf-8")
    output_path = tmp_path / "output"
    captured: dict[str, object] = {}

    def fake_train_from_config(config_arg: object, **kwargs: object) -> object:
        captured["config"] = config_arg
        captured.update(kwargs)
        return trainer.TrainingResult(global_step=1, tokens_seen=0, loss=0.0, elapsed_seconds=0.0)

    monkeypatch.setattr(cli, "_load_config", lambda _path, _architecture="nexus": config)
    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)
    result = cli._train(
        Namespace(
            config="cfg.yaml",
            dataset=[str(dataset_path)],
            tokenizer=None,
            output=str(output_path),
            resume=False,
        )
    )

    assert result == 0
    assert captured["config"] is config
    assert isinstance(captured["dataset"], PackedTokenDataset)
    assert captured["tokenizer"] is None
    manager = captured["checkpoint_manager"]
    assert isinstance(manager, CheckpointManager)
    assert manager.checkpoint_dir == output_path
    assert captured["resume"] is False


def test_train_forwards_the_speed_flag_and_reports_throughput(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    r"""The ``--speed`` flag goes into the config, and the applied preset is reported after the
    run."""

    import training.trainer.trainer as trainer
    from model.config import ModelConfig, nexusConfig

    config = nexusConfig(
        model=ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=4,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
        )
    )
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"input_ids": [0, 1, 2, 3, 4, 5, 6, 7]}\n', encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_train_from_config(config_arg: object, **kwargs: object) -> object:
        captured["config"] = config_arg
        return trainer.TrainingResult(
            global_step=1,
            tokens_seen=8,
            loss=1.0,
            elapsed_seconds=0.5,
            speed={
                "preset": "cpu_single",
                "throughput": {
                    "tokens_per_second": 12.5,
                    "tokens_per_second_recent": 12.0,
                },
            },
        )

    monkeypatch.setattr(cli, "_load_config", lambda _path, _architecture="nexus": config)
    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)
    code = cli._train(
        Namespace(
            config="cfg.yaml",
            dataset=[str(dataset_path)],
            tokenizer=None,
            output=None,
            resume=False,
            speed_preset="auto",
        )
    )

    printed = capsys.readouterr().out
    assert code == 0
    assert captured["config"].training.speed_preset == "auto"
    assert "preset=cpu_single" in printed
    assert "tokens_per_second=12.5" in printed


def test_train_accepts_text_dataset_with_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import training.tokenizer as tokenizer_module
    import training.trainer.trainer as trainer
    from model.config import ModelConfig, nexusConfig
    from training.tokenizer import SimpleTokenizer, TokenizerConfig

    config = nexusConfig(
        model=ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=4,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
        )
    )
    tokenizer = SimpleTokenizer(
        TokenizerConfig(vocab_size=32, special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world", "training data"])
    dataset_path = tmp_path / "train.txt"
    dataset_path.write_text("hello world\n", encoding="utf-8")
    captured: dict[str, object] = {}
    monkeypatch.setattr(cli, "_load_config", lambda _path, _architecture="nexus": config)
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)

    def fake_train_from_config(_config: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return trainer.TrainingResult(global_step=1, tokens_seen=0, loss=0.0, elapsed_seconds=0.0)

    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)

    result = cli._train(
        Namespace(
            config="cfg.yaml",
            dataset=[str(dataset_path)],
            tokenizer="tokenizer",
            output=None,
            resume=False,
        )
    )

    assert result == 0
    assert captured["tokenizer"] is tokenizer
    records = list(cast(Iterable[TokenizedRecord], captured["dataset"]))
    assert len(records) == 1
    assert records[0].input_ids


def test_parser_evaluate_checkpoint_is_optional() -> None:
    args = build_parser().parse_args(["evaluate", "--config", "cfg.yaml"])
    assert args.checkpoint is None


def test_parser_benchmark_has_output_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(["benchmark", "--output", "out.json", "--config", "cfg.yaml"])
    assert args.output == "out.json"
    assert args.config == "cfg.yaml"


def test_parser_convert_has_format_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "convert",
            "--config",
            "cfg.yaml",
            "--checkpoint",
            "in",
            "--output",
            "out",
            "--format",
            "pytorch",
        ]
    )
    assert args.format == "pytorch"


def test_parser_chat_accepts_hf_model_and_prompt() -> None:
    args = build_parser().parse_args(["chat", "--model", "model-dir", "--prompt", "Xin chào"])
    assert args.model == "model-dir"
    assert args.prompt == "Xin chào"
    assert args.raw is False


def test_parser_chat_accepts_lossless_lookahead_flags() -> None:
    args = build_parser().parse_args(
        ["chat", "--model", "model-dir", "--lookahead", "--lookahead-candidates", "4"]
    )
    assert args.lookahead is True
    assert args.lookahead_candidates == 4
    default = build_parser().parse_args(["chat", "--model", "model-dir"])
    assert default.lookahead is False
    assert default.lookahead_candidates == 8


def test_parser_serve_accepts_lossless_lookahead_flags() -> None:
    args = build_parser().parse_args(
        [
            "serve",
            "--config",
            "c.yaml",
            "--checkpoint",
            "ckpt",
            "--lookahead",
            "--lookahead-candidates",
            "4",
        ]
    )
    assert args.lookahead is True
    assert args.lookahead_candidates == 4


def test_parser_serve_defaults_survive_create_app_validation() -> None:
    args = build_parser().parse_args(["serve", "--config", "c.yaml", "--checkpoint", "ckpt"])
    assert args.max_body_bytes > 0
    assert args.max_queue_size > 0


def test_parser_chat_prompt_is_optional_for_interactive_sessions() -> None:
    args = build_parser().parse_args(["chat", "--model", "model-dir"])
    assert args.prompt is None


def test_convert_creates_the_output_directory(tmp_path: Path) -> None:
    import torch

    from training.checkpoint import convert_checkpoint

    source = tmp_path / "src.pt"
    torch.save({"model": {"weight": torch.zeros(2, 2)}}, source)
    target = tmp_path / "export" / "nested"
    convert_checkpoint(source, target, target_format="safetensors")
    assert (target / "model.safetensors").is_file()


def test_main_requires_a_subcommand() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])
    assert excinfo.value.code == 2


def test_train_missing_dataset_fails_without_starting_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import training.trainer.trainer as trainer

    def fail_train(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("training must not start for a missing dataset")

    monkeypatch.setattr(trainer, "train_from_config", fail_train)
    code = cli.main(
        [
            "train",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--dataset",
            str(tmp_path / "no.jsonl"),
        ]
    )
    assert code == 1
    assert "training dataset not found" in capsys.readouterr().err


def test_train_text_dataset_without_tokenizer_fails_before_model_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import training.trainer.trainer as trainer

    def fail_train(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("training must not start without a tokenizer for text data")

    monkeypatch.setattr(trainer, "train_from_config", fail_train)
    dataset = tmp_path / "corpus.txt"
    dataset.write_text("hello world\n", encoding="utf-8")
    code = cli.main(
        ["train", "--config", str(_tiny_config_path(tmp_path)), "--dataset", str(dataset)]
    )
    assert code == 1
    assert "a tokenizer is required" in capsys.readouterr().err


def test_train_empty_dataset_fails_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import training.trainer.trainer as trainer

    def fail_train(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("training must not start for an empty dataset")

    monkeypatch.setattr(trainer, "train_from_config", fail_train)
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text("\n", encoding="utf-8")
    code = cli.main(
        ["train", "--config", str(_tiny_config_path(tmp_path)), "--dataset", str(dataset)]
    )
    assert code == 1
    assert "no usable records" in capsys.readouterr().err


def test_train_missing_tokenizer_path_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "ids.jsonl"
    dataset.write_text('{"input_ids": [1, 2, 3]}\n', encoding="utf-8")
    code = cli.main(
        [
            "train",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--dataset",
            str(dataset),
            "--tokenizer",
            str(tmp_path / "absent-tokenizer.json"),
        ]
    )
    assert code == 1
    assert "tokenizer not found" in capsys.readouterr().err


def test_benchmark_missing_checkpoint_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _tiny_config_path(tmp_path)
    output = tmp_path / "bench.json"
    code = cli.main(
        [
            "benchmark",
            "--config",
            str(config),
            "--checkpoint",
            str(tmp_path / "absent"),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "checkpoint not found" in captured.err
    assert not output.exists()


def test_benchmark_without_measurements_writes_only_the_explicit_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    output = tmp_path / "bench.json"
    code = cli.main(
        ["benchmark", "--config", str(_tiny_config_path(tmp_path)), "--output", str(output)]
    )
    assert code == 1
    assert "no measured record was produced" in capsys.readouterr().err
    artifact = json.loads(output.read_text(encoding="utf-8"))
    statuses = {record["name"]: record["status"] for record in artifact["records"]}
    assert statuses["architecture"] == "ESTIMATED"
    assert "BENCHMARKED" not in statuses.values()
    assert not (workdir / "benchmark_artifacts").exists()


def test_benchmark_output_directory_must_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        [
            "benchmark",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--output",
            str(tmp_path / "absent-dir" / "bench.json"),
        ]
    )
    assert code == 1
    assert "output directory does not exist" in capsys.readouterr().err


def test_profile_missing_checkpoint_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "profile.json"
    code = cli.main(
        [
            "profile",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(tmp_path / "absent"),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    assert "checkpoint not found" in capsys.readouterr().err
    assert not output.exists()


def test_profile_without_model_reports_no_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    output = tmp_path / "profile.json"
    code = cli.main(
        ["profile", "--config", str(_tiny_config_path(tmp_path)), "--output", str(output)]
    )
    assert code == 1
    assert "no measured record was produced" in capsys.readouterr().err
    artifact = json.loads(output.read_text(encoding="utf-8"))
    from tools.benchmark import has_benchmarked_records

    assert has_benchmarked_records(artifact) is False
    assert not (workdir / "profile_artifacts").exists()


def test_evaluate_missing_checkpoint_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(tmp_path / "absent"),
        ]
    )
    assert code == 1
    assert "checkpoint not found" in capsys.readouterr().err


def test_evaluate_missing_manifest_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--datasets",
            str(tmp_path / "absent.json"),
        ]
    )
    assert code == 1
    assert "manifest not found" in capsys.readouterr().err


def test_evaluate_rejects_unknown_manifest_suite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "datasets.json"
    manifest.write_text(json.dumps({"speed": {"dataset": []}}), encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--datasets",
            str(manifest),
        ]
    )
    assert code == 1
    assert "unknown evaluation suites" in capsys.readouterr().err


def test_evaluate_rejects_manifest_suite_that_is_not_selected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "datasets.json"
    manifest.write_text(json.dumps({"coding": {"dataset": []}}), encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--suite",
            "reasoning",
            "--datasets",
            str(manifest),
        ]
    )
    assert code == 1
    assert "not selected" in capsys.readouterr().err


def test_evaluate_rejects_invalid_manifest_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "datasets.json"
    manifest.write_text("{not json", encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--datasets",
            str(manifest),
        ]
    )
    assert code == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_evaluate_manifest_cannot_declare_a_benchmarked_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    manifest = tmp_path / "datasets.json"
    manifest.write_text(
        json.dumps(
            {"reasoning": {"status": "BENCHMARKED", "accuracy": 1.0, "examples": 12, "total": 12}}
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    output = tmp_path / "evaluation.json"
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--suite",
            "reasoning",
            "--datasets",
            str(manifest),
            "--output",
            str(output),
        ]
    )
    assert code == 1
    assert "no measured record was produced" in capsys.readouterr().err
    artifact = json.loads(output.read_text(encoding="utf-8"))
    report = next(item for item in artifact["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "may not declare a result status" in report["reason"]
    assert not (workdir / "evaluation_artifacts").exists()


def test_evaluate_without_output_writes_no_artifact_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--suite",
            "reasoning",
        ]
    )
    assert code == 1
    assert not (workdir / "evaluation_artifacts").exists()
    assert list(workdir.iterdir()) == []


def test_evaluate_runs_a_builtin_suite_and_reports_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from model.config import InferenceConfig, ModelConfig, nexusConfig
    from model.core.model import nexusForCausalLM
    from training.checkpoint import CheckpointManager
    from training.tokenizer import SimpleTokenizer, TokenizerConfig, save_tokenizer

    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    config = nexusConfig(
        model=ModelConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=64,
            max_context_length=128,
        ),
        inference=InferenceConfig(
            block_size=8, default_dtype="float32", max_new_tokens=1, temperature=0.0, top_p=1.0
        ),
    )
    model = nexusForCausalLM(config.model)
    checkpoint = CheckpointManager(tmp_path / "checkpoints").save(model, step=1)
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["what is two plus two", "the answer is four"])
    tokenizer_dir = tmp_path / "tokenizer"
    save_tokenizer(tokenizer, tokenizer_dir)
    examples = tmp_path / "reasoning.jsonl"
    examples.write_text(json.dumps({"question": "2+2", "answer": "4"}) + "\n", encoding="utf-8")
    manifest = tmp_path / "datasets.json"
    manifest.write_text(
        json.dumps(
            {
                "reasoning": {
                    "path": str(examples),
                    "evaluator": "gsm8k",
                    "tokenizer": str(tokenizer_dir),
                    "device": "cpu",
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "evaluation.json"
    code = cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--suite",
            "reasoning",
            "--datasets",
            str(manifest),
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert captured.err == ""
    artifact = json.loads(output.read_text(encoding="utf-8"))
    report = next(item for item in artifact["results"] if item["name"] == "reasoning")
    assert report["status"] == "BENCHMARKED"
    assert report["total"] == 1
    assert not (workdir / "evaluation_artifacts").exists()


_MM_CONFIG = """
name: tiny-multimodal
model:
  vocab_size: 64
  hidden_size: 32
  num_layers: 2
  num_attention_heads: 4
  shared_kv_heads: 2
  head_dimension: 8
  intermediate_size: 64
  max_context_length: 128
  moe:
    num_experts: 2
inference:
  block_size: 8
  default_dtype: float32
  max_new_tokens: 1
  temperature: 0.0
  top_p: 1.0
video:
  num_frames: 2
  frame_height: 16
  frame_width: 16
  patch_size: 8
  embed_dim: 32
  num_layers: 1
  num_heads: 2
  intermediate_size: 64
"""


def _mm_model() -> Any:
    from model.config import ModelConfig, MoEConfig
    from model.core.model import nexusForCausalLM

    return nexusForCausalLM(
        ModelConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=64,
            max_context_length=128,
            moe=MoEConfig(num_experts=2),
        )
    )


def test_multimodal_command_runs_video_conditioned_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r"""
    ``nexus multimodal`` encodes a clip, conditions on it, and prints one token.

    A small vision tower keeps the prefix within the context budget. The quality
    of the conditioning is ``BENCHMARKED``; what is run is a round trip --
    config, checkpoint, tokenizer, clip, token generation.

    """

    import numpy as np

    from training.checkpoint import CheckpointManager
    from training.tokenizer import SimpleTokenizer, TokenizerConfig, save_tokenizer

    config_path = tmp_path / "config.yaml"
    config_path.write_text(_MM_CONFIG, encoding="utf-8")
    checkpoint = CheckpointManager(tmp_path / "checkpoints").save(_mm_model(), step=1)
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world video conditioning test"])
    tokenizer_dir = tmp_path / "tokenizer"
    save_tokenizer(tokenizer, tokenizer_dir)
    video_path = tmp_path / "clip.npy"
    np.save(video_path, np.random.RandomState(0).rand(4, 3, 20, 24).astype("float32"))

    code = cli.main(
        [
            "multimodal",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--tokenizer",
            str(tokenizer_dir),
            "--video",
            str(video_path),
            "--prompt",
            "hello world",
            "--max-new-tokens",
            "1",
            "--temperature",
            "0.0",
            "--top-p",
            "1.0",
        ]
    )
    assert code == 0


def test_multimodal_command_requires_a_tokenizer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r"""
    Conditioning on video with a decoded output requires a tokenizer.

    ``main`` prints the error and returns a non-zero status instead of raising,
    so the contract is a message on stderr and exit code 1.

    """

    from training.checkpoint import CheckpointManager

    config_path = tmp_path / "config.yaml"
    config_path.write_text(_MM_CONFIG, encoding="utf-8")
    checkpoint = CheckpointManager(tmp_path / "checkpoints").save(_mm_model(), step=1)
    code = cli.main(
        [
            "multimodal",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--video",
            str(tmp_path / "clip.npy"),
            "--prompt",
            "hello world",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "--tokenizer is required for multimodal" in captured.err


def _mm_run(tmp_path: Path, video: object, capsys: pytest.CaptureFixture[str]) -> str:
    r"""Runs ``nexus multimodal`` on a clip and returns the stderr message."""

    import numpy as np

    from training.checkpoint import CheckpointManager
    from training.tokenizer import SimpleTokenizer, TokenizerConfig, save_tokenizer

    config_path = tmp_path / "config.yaml"
    config_path.write_text(_MM_CONFIG, encoding="utf-8")
    checkpoint = CheckpointManager(tmp_path / "checkpoints").save(_mm_model(), step=1)
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world video conditioning test"])
    tokenizer_dir = tmp_path / "tokenizer"
    save_tokenizer(tokenizer, tokenizer_dir)
    video_path = tmp_path / "clip.npy"
    np.save(video_path, np.asarray(video, dtype="float32"))
    code = cli.main(
        [
            "multimodal",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--tokenizer",
            str(tokenizer_dir),
            "--video",
            str(video_path),
            "--prompt",
            "hello world",
            "--max-new-tokens",
            "1",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    return captured.err


def test_multimodal_rejects_a_non_fourd_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    stderr = _mm_run(tmp_path, np.zeros((3, 20, 24), dtype="float32"), capsys)
    assert "4D numpy array" in stderr


def test_multimodal_rejects_a_video_without_three_channels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    stderr = _mm_run(tmp_path, np.zeros((4, 4, 20, 24), dtype="float32"), capsys)
    assert "3 color channels" in stderr


def test_multimodal_rejects_a_video_outside_the_unit_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    clip = np.zeros((4, 3, 20, 24), dtype="float32")
    clip[0, 0, 0, 0] = 2.0
    stderr = _mm_run(tmp_path, clip, capsys)
    assert "finite values in [0, 1]" in stderr


def test_serve_public_host_requires_api_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "serve",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--host",
            "0.0.0.0",
        ]
    )
    assert code == 1
    assert "--api-key is required" in capsys.readouterr().err


def test_serve_missing_checkpoint_fails_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    def fail_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the server must not start for a missing checkpoint")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    code = cli.main(
        [
            "serve",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(tmp_path / "absent"),
        ]
    )
    assert code == 1
    assert "checkpoint not found" in capsys.readouterr().err


def test_serve_without_any_tokenizer_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    def fail_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the server must not start without a tokenizer")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    code = cli.main(
        [
            "serve",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
        ]
    )
    assert code == 1
    assert "no usable tokenizer for serving" in capsys.readouterr().err


def test_serve_preserves_api_key_and_limit_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    import inference.server.server as server_module
    from training.tokenizer import SimpleTokenizer, TokenizerConfig, save_tokenizer

    captured: dict[str, object] = {}
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world serving"])
    tokenizer_dir = tmp_path / "tokenizer"
    save_tokenizer(tokenizer, tokenizer_dir)
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()

    def fake_create_app(config: object, ckpt: str, **kwargs: object) -> object:
        captured["config"] = config
        captured["checkpoint"] = ckpt
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(server_module, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)
    code = cli.main(
        [
            "serve",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--tokenizer",
            str(tokenizer_dir),
            "--host",
            "0.0.0.0",
            "--api-key",
            "secret",
            "--max-prompt-tokens",
            "11",
            "--max-body-bytes",
            "512",
            "--max-output-tokens",
            "2",
            "--max-queue-size",
            "4",
        ]
    )
    assert code == 0
    assert captured["api_key"] == "secret"
    assert captured["max_prompt_tokens"] == 11
    assert captured["max_body_bytes"] == 512
    assert captured["max_output_tokens"] == 2
    assert captured["max_queue_size"] == 4
    assert isinstance(captured["tokenizer"], SimpleTokenizer)
    assert captured["tokenizer"].encode("hello world serving")
    assert captured["checkpoint"] == str(checkpoint)


def test_chat_missing_model_config_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "hf-model"
    model_dir.mkdir()
    code = cli.main(["chat", "--model", str(model_dir), "--prompt", "hi"])
    assert code == 1
    assert "model config not found" in capsys.readouterr().err


def test_chat_rejects_invalid_sampling_arguments(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    assert (
        cli.main(["chat", "--model", str(model_dir), "--prompt", "hi", "--max-new-tokens", "0"])
        == 1
    )
    assert (
        cli.main(["chat", "--model", str(model_dir), "--prompt", "hi", "--temperature", "-1"]) == 1
    )


class _StubTokenizer:
    r"""Provides only the attributes ``_train`` reads when the data already carries input_ids."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0


def _seed_dir(tmp_path: Path, model: Any) -> Path:
    r"""A nexus checkpoint directory: only ``config.json`` is needed once the model is stubbed."""

    directory = tmp_path / "ported"
    directory.mkdir(exist_ok=True)
    (directory / "config.json").write_text(json.dumps(model.to_dict()), encoding="utf-8")
    return directory


def _seed_cli_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    yaml_model: Any,
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    r"""Builds YAML, data, and a fake trainer; returns the dict of what the trainer received."""

    import training.tokenizer as tokenizer_module
    import training.trainer.trainer as trainer
    from model.config import nexusConfig

    captured: dict[str, Any] = {}
    config = nexusConfig(model=yaml_model)
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text('{"input_ids": [0, 1, 2, 3, 4, 5, 6, 7]}\n', encoding="utf-8")

    def fake_train_from_config(config_arg: Any, **kwargs: Any) -> Any:
        captured["config"] = config_arg
        captured.update(kwargs)
        return trainer.TrainingResult(global_step=1, tokens_seen=0, loss=0.0, elapsed_seconds=0.0)

    monkeypatch.setattr(cli, "_load_config", lambda _path, _architecture="nexus": config)
    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)
    if tokenizer is not None:
        monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    captured["dataset_path"] = str(dataset_path)
    return captured


def _tiny_model(vocab_size: int) -> Any:
    from model.config import ModelConfig

    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=4,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=32,
    )


def test_parser_train_init_from_defaults_to_a_fresh_run() -> None:
    args = build_parser().parse_args(["train", "--config", "c.yaml", "--dataset", "d.jsonl"])
    assert args.init_from is None
    assert args.init_dtype == "fp32"


def test_train_init_from_hands_the_checkpoint_model_to_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""The seeded model must reach the trainer; omitting it means training random weights."""

    from model.core.model import nexusForCausalLM

    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(32))
    sentinel = object()
    seen: dict[str, Any] = {}

    def fake_from_checkpoint(checkpoint: Any, config: Any = None, **kwargs: Any) -> object:
        seen["checkpoint"] = checkpoint
        seen["config"] = config
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr(nexusForCausalLM, "from_checkpoint", fake_from_checkpoint)
    directory = _seed_dir(tmp_path, _tiny_model(64))

    with pytest.warns(UserWarning, match="overrides the model block"):
        result = cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[captured["dataset_path"]],
                tokenizer=None,
                output=None,
                resume=False,
                init_from=directory,
                init_dtype="fp32",
            )
        )

    assert result == 0
    assert captured["model"] is sentinel
    assert seen["checkpoint"] == directory
    assert seen["dtype"] == "fp32"
    assert seen["config"].vocab_size == 64
    assert captured["config"].model.to_dict() == _tiny_model(64).to_dict()


def test_train_init_from_runs_the_vocab_check_against_the_checkpoint_not_the_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The tokenizer/vocab check must run AFTER ``--init-from`` changes the vocab_size.

    A 40-token tokenizer slipped through because the real model is 64 wide; if the
    check still used the number 32 from the YAML, a correct run would be rejected
    before it started.

    """

    from model.core.model import nexusForCausalLM

    monkeypatch.setattr(nexusForCausalLM, "from_checkpoint", lambda *a, **k: object())
    tokenizer = _StubTokenizer(40)
    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(32), tokenizer=tokenizer)
    directory = _seed_dir(tmp_path, _tiny_model(64))
    args = Namespace(
        config="cfg.yaml",
        dataset=[captured["dataset_path"]],
        tokenizer="tokenizer",
        output=None,
        resume=False,
        init_from=directory,
        init_dtype="fp32",
    )
    with pytest.warns(UserWarning, match="overrides the model block"):
        assert cli._train(args) == 0

    with pytest.raises(ValueError, match="exceeds the model vocab_size"):
        cli._train(Namespace(**{**vars(args), "init_from": None}))


def test_train_init_from_warns_when_it_overrides_the_yaml_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model.core.model import nexusForCausalLM

    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(32))
    monkeypatch.setattr(nexusForCausalLM, "from_checkpoint", lambda *a, **k: object())
    with pytest.warns(UserWarning, match="overrides the model block"):
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[captured["dataset_path"]],
                tokenizer=None,
                output=None,
                resume=False,
                init_from=_seed_dir(tmp_path, _tiny_model(64)),
                init_dtype="fp32",
            )
        )


def test_train_init_from_warns_about_a_non_fp32_master(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model.core.model import nexusForCausalLM

    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(64))
    seen: dict[str, Any] = {}

    def fake_from_checkpoint(*_args: Any, **kwargs: Any) -> object:
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(nexusForCausalLM, "from_checkpoint", fake_from_checkpoint)
    with pytest.warns(UserWarning, match="master weights"):
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[captured["dataset_path"]],
                tokenizer=None,
                output=None,
                resume=False,
                init_from=_seed_dir(tmp_path, _tiny_model(64)),
                init_dtype="fp16",
            )
        )
    assert seen["dtype"] == "fp16"


def test_train_refuses_init_from_together_with_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(32))
    with pytest.raises(ValueError, match="Pass one, not both"):
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[captured["dataset_path"]],
                tokenizer=None,
                output=None,
                resume=True,
                init_from=_seed_dir(tmp_path, _tiny_model(64)),
                init_dtype="fp32",
            )
        )


def test_train_init_from_requires_a_nexus_config_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _seed_cli_case(tmp_path, monkeypatch, _tiny_model(32))
    bare = tmp_path / "weights-only"
    bare.mkdir()
    with pytest.raises(FileNotFoundError, match="tools.port_hf_checkpoint"):
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[captured["dataset_path"]],
                tokenizer=None,
                output=None,
                resume=False,
                init_from=bare,
                init_dtype="fp32",
            )
        )
