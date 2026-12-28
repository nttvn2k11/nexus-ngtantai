r"""
Tests for how the ``evaluate`` command handles artefacts.

This command owns exactly one output file: the path the caller named. Anything
else it drops into that directory is a write the caller never asked for, under a
name they can't guess, and it overwrites whatever was there before.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import llm.cli as cli

_TINY_CONFIG = """
name: tiny-eval-cli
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
"""


def _tiny_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(_TINY_CONFIG, encoding="utf-8")
    return path


def _evaluate(tmp_path: Path, output: Path, suite: str, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    cli.main(
        [
            "evaluate",
            "--config",
            str(_tiny_config_path(tmp_path)),
            "--checkpoint",
            str(checkpoint),
            "--suite",
            suite,
            "--output",
            str(output),
        ]
    )
    capsys.readouterr()


def test_evaluate_writes_only_the_file_the_caller_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r"""
    ``--output`` names one file; the evaluator's own artefacts must not appear.

    The evaluator once dropped an extra ``evaluation.json`` into the output
    directory, so a second run into that directory overwrote the artefact the
    first run asked for with a file the caller never requested.
    """

    runs = tmp_path / "runs"
    runs.mkdir()
    _evaluate(tmp_path, runs / "evaluation.json", "reasoning", capsys)
    _evaluate(tmp_path, runs / "report.json", "knowledge", capsys)

    assert sorted(path.name for path in runs.iterdir()) == ["evaluation.json", "report.json"]
    first = json.loads((runs / "evaluation.json").read_text(encoding="utf-8"))
    assert first["suite"] == "reasoning"
    assert json.loads((runs / "report.json").read_text(encoding="utf-8"))["suite"] == "knowledge"


def test_evaluate_never_creates_the_evaluator_artifact_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "nested" / "run.json"
    output.parent.mkdir()
    _evaluate(tmp_path, output, "reasoning", capsys)

    assert [path.name for path in output.parent.iterdir()] == ["run.json"]
