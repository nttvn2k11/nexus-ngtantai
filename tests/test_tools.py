r"""Tests for the benchmark and profiling tools."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn

from model.config import ModelConfig, MoEConfig, nexusConfig
from model.core.model import nexusForCausalLM
from tools.benchmark import (
    has_benchmarked_records,
    run_benchmark_cli,
)
from tools.memory_report import build_memory_report, run_memory_report_cli
from tools.profile import profile_forward, profile_module_hooks, run_profile_cli

STEP_SECONDS = 0.002


def _tiny_config() -> nexusConfig:
    return nexusConfig(
        model=ModelConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=64,
            max_context_length=128,
            moe=MoEConfig(num_experts=4),
        )
    )


def test_benchmark_cli_without_checkpoint(tmp_path: Path) -> None:
    config = _tiny_config()
    result = run_benchmark_cli(config, checkpoint=None, output_dir=tmp_path / "bench")
    assert result["records"][0]["status"] == "ESTIMATED"
    assert (tmp_path / "bench" / "benchmark.json").exists()


def test_profile_cli_without_model(tmp_path: Path) -> None:
    config = _tiny_config()
    result = run_profile_cli(
        config, mode="inference", checkpoint=None, output_dir=tmp_path / "prof"
    )
    assert (tmp_path / "prof" / "profile.json").exists()
    assert result["records"][0]["status"] == "BENCHMARKED"


def test_profile_missing_checkpoint_is_not_ready(tmp_path: Path) -> None:
    result = run_profile_cli(
        _tiny_config(), checkpoint=str(tmp_path / "missing"), output_dir=tmp_path
    )
    assert result["records"][0]["status"] == "BENCHMARKED"


def test_memory_report_uses_context_and_quantization() -> None:
    config = _tiny_config()
    report = build_memory_report(config)
    expected = config.model.kv_cache_bytes_per_token_for(config.inference.kv_cache_quantization)
    assert report.kv_cache_gib == expected * config.model.max_context_length / (1024**3)


def test_training_memory_report_does_not_double_count_weights() -> None:
    config = _tiny_config()
    report = build_memory_report(config, training=True)
    assert report.total_lower_bound_gib == (
        report.weights_gib + report.training_state_gib + report.kv_cache_gib
    )
    assert report.training_state_gib == config.model.num_parameters * 10 / (1024**3)


def test_benchmark_records_measured_forward_when_model_is_supplied(tmp_path: Path) -> None:
    config = _tiny_config()
    model = nexusForCausalLM(config.model)
    result = run_benchmark_cli(
        config,
        output_dir=tmp_path / "bench",
        model=model,
        input_ids=torch.randint(0, config.model.vocab_size, (1, 4)),
        repeats=1,
    )
    measured = next(record for record in result["records"] if record["name"] == "forward_latency")
    assert measured["status"] == "BENCHMARKED"


def test_benchmark_missing_checkpoint_is_reported_and_benchmarked(tmp_path: Path) -> None:
    config = _tiny_config()
    result = run_benchmark_cli(
        config,
        checkpoint=str(tmp_path / "absent"),
        output_dir=tmp_path / "bench",
    )
    statuses = {record["name"]: record["status"] for record in result["records"]}
    assert statuses["checkpoint"] == "BENCHMARKED"
    assert (
        "checkpoint does not exist"
        in next(record for record in result["records"] if record["name"] == "checkpoint")[
            "metrics"
        ]["reason"]
    )
    assert has_benchmarked_records(result) is False


def test_benchmark_existing_checkpoint_is_only_ready_benchmarked(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    result = run_benchmark_cli(
        config=_tiny_config(), checkpoint=str(checkpoint), output_dir=tmp_path / "bench"
    )
    statuses = {record["name"]: record["status"] for record in result["records"]}
    assert statuses["checkpoint"] == "READY"
    assert has_benchmarked_records(result) is False


def test_benchmark_without_artifact_flag_creates_no_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "bench"
    result = run_benchmark_cli(_tiny_config(), output_dir=output_dir, write_artifact=False)
    assert not output_dir.exists()
    assert result["records"]


def test_benchmark_rejects_invalid_repeats(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="repeats must be a positive integer"):
        run_benchmark_cli(_tiny_config(), output_dir=tmp_path, repeats=0)


def test_benchmark_rejects_half_supplied_measurement_inputs(tmp_path: Path) -> None:
    import pytest

    model = nexusForCausalLM(_tiny_config().model)
    with pytest.raises(ValueError, match="must be provided together"):
        run_benchmark_cli(_tiny_config(), model=model, output_dir=tmp_path)


def test_benchmark_artifact_path_must_be_a_directory(tmp_path: Path) -> None:
    import pytest

    occupied = tmp_path / "bench"
    occupied.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        run_benchmark_cli(_tiny_config(), output_dir=occupied)


def test_profile_rejects_unknown_mode(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="unsupported profile mode"):
        run_profile_cli(_tiny_config(), mode="throughput", output_dir=tmp_path)


def test_profile_requires_model_and_input_together(tmp_path: Path) -> None:
    import pytest

    model = nexusForCausalLM(_tiny_config().model)
    with pytest.raises(ValueError, match="must be provided together"):
        run_profile_cli(_tiny_config(), model=model, input_ids=None, output_dir=tmp_path)


def test_profile_without_artifact_flag_creates_no_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "prof"
    result = run_profile_cli(_tiny_config(), output_dir=output_dir, write_artifact=False)
    assert not output_dir.exists()
    assert has_benchmarked_records(result) is False


def test_profile_measures_a_supplied_model_and_keeps_every_module(tmp_path: Path) -> None:
    config = _tiny_config()
    model = nexusForCausalLM(config.model)
    result = run_profile_cli(
        config,
        model=model,
        input_ids=torch.randint(0, config.model.vocab_size, (1, 4)),
        output_dir=tmp_path,
        repeats=1,
    )
    forward = next(record for record in result["records"] if record["name"] == "forward")
    assert forward["status"] == "BENCHMARKED"
    assert forward["metrics"]["repeats"] == 1
    assert forward["metrics"]["sequence_length"] == 4
    assert forward["metrics"]["module_seconds"]
    assert has_benchmarked_records(result) is True


def test_profile_reports_module_seconds_per_forward(tmp_path: Path) -> None:
    r"""
    ``module_seconds`` must use the same unit as ``seconds_per_forward``.

    The hooks cover both warmup and iterations, so the raw total grows with the number of
    forward passes while ``seconds_per_forward`` does not. A module with a known per-call
    cost makes the unit observable.

    """

    class Timed(nn.Linear):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            time.sleep(STEP_SECONDS)
            return super().forward(hidden_states)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.timed = Timed(4, 4)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.timed(input_ids)

    def module_seconds(repeats: int) -> tuple[dict[str, Any], int]:
        result = run_profile_cli(
            _tiny_config(),
            model=Net().eval(),
            input_ids=torch.zeros((1, 4)),
            output_dir=tmp_path,
            repeats=repeats,
        )
        metrics = next(r for r in result["records"] if r["name"] == "forward")["metrics"]
        calls = repeats + metrics["warmup"]
        assert metrics["module_seconds_total"]["timed"] >= STEP_SECONDS * calls * 0.95
        for name, total in metrics["module_seconds_total"].items():
            assert metrics["module_seconds"][name] == pytest.approx(total / calls, rel=1e-9)
        assert metrics["seconds_per_forward"] == pytest.approx(
            metrics["elapsed_seconds"] / repeats, rel=1e-9
        )
        return metrics, calls

    _, one_calls = module_seconds(1)
    four_metrics, four_calls = module_seconds(4)

    assert four_calls - one_calls == 3
    four_total = four_metrics["module_seconds_total"]["timed"]
    assert four_total >= STEP_SECONDS * (four_calls - one_calls) * 0.95
    assert four_metrics["module_seconds"]["timed"] == pytest.approx(
        four_total / four_calls, rel=1e-9
    )


def test_profile_forward_restores_the_previous_model_mode() -> None:
    model = nexusForCausalLM(_tiny_config().model)
    model.train()
    record = profile_forward(model, torch.randint(0, 64, (1, 4)), repeats=1, warmup=0)
    assert record.status == "BENCHMARKED"
    assert model.training is True
    model.eval()
    profile_forward(model, torch.randint(0, 64, (1, 4)), repeats=1, warmup=0)
    assert model.training is False


def test_profile_forward_rejects_invalid_repeat_counts() -> None:
    import pytest

    model = nexusForCausalLM(_tiny_config().model)
    ids = torch.randint(0, 64, (1, 4))
    with pytest.raises(ValueError, match="repeats must be a positive integer"):
        profile_forward(model, ids, repeats=-1)
    with pytest.raises(ValueError, match="warmup must be a non-negative integer"):
        profile_forward(model, ids, warmup=-1)


def test_memory_report_weight_bytes_follow_dtype_and_quantization() -> None:
    base = _tiny_config()
    from dataclasses import replace

    fp32 = replace(base, inference=replace(base.inference, default_dtype="fp32"))
    report = build_memory_report(fp32)
    assert report.weights_gib == base.model.num_parameters * 4 / (1024**3)
    assert any("fp32" in note for note in report.notes)
    bf16 = build_memory_report(base)
    assert bf16.weights_gib == base.model.num_parameters * 2 / (1024**3)
    int8 = replace(base, inference=replace(base.inference, quantization="int8"))
    assert build_memory_report(int8).weights_gib == base.model.num_parameters * 1 / (1024**3)
    int4 = replace(base, inference=replace(base.inference, quantization="int4"))
    assert build_memory_report(int4).weights_gib == base.model.num_parameters * 0.5 / (1024**3)


def test_memory_report_kv_scales_with_concurrent_sequences() -> None:
    config = _tiny_config()
    single = build_memory_report(config)
    batched = build_memory_report(config, concurrent_sequences=4)
    assert batched.kv_cache_gib == single.kv_cache_gib * 4
    assert batched.concurrent_sequences == 4
    assert batched.total_lower_bound_gib == (
        batched.weights_gib + batched.training_state_gib + batched.kv_cache_gib
    )
    assert any("4 concurrent sequence" in note for note in batched.notes)


def test_memory_report_rejects_invalid_sequence_counts() -> None:
    import pytest

    config = _tiny_config()
    with pytest.raises(ValueError, match="concurrent_sequences must be positive"):
        build_memory_report(config, concurrent_sequences=0)
    with pytest.raises(TypeError, match="concurrent_sequences must be an integer"):
        build_memory_report(config, concurrent_sequences=cast(int, 1.5))


def test_memory_report_cli_respects_write_artifact(tmp_path: Path) -> None:
    skipped = tmp_path / "memory"
    artifact = run_memory_report_cli(_tiny_config(), output_dir=skipped, write_artifact=False)
    assert not skipped.exists()
    assert artifact["report"]["status"] == "ESTIMATED"
    written = run_memory_report_cli(_tiny_config(), output_dir=tmp_path / "written")
    assert (tmp_path / "written" / "memory_report.json").exists()
    assert written["report"] == artifact["report"]


def test_a_module_hook_fired_without_a_matching_pre_hook_records_nothing() -> None:
    r"""
    A forward hook tolerates being called when nothing is pending.

    Without a guard, ``pending.pop()`` on a missing entry would raise, and a normal model
    would crash the whole profiling run. The guard is what makes the hook safe when a module
    is timed with no start marker pushed for it -- a module called after its pre-hook was
    removed, or a forward pass that ran while the context manager tore down its handles.

    """

    model = nn.Sequential(nn.Linear(2, 2))
    layer = cast(nn.Linear, model[0])
    with profile_module_hooks(model, module_types=(nn.Linear,)) as timings:
        layer(torch.ones(1, 2))
        assert timings
        timings.clear()

        for hook in list(layer._forward_hooks.values()):
            hook(layer, (torch.ones(1, 2),), torch.ones(1, 2))

        assert timings == {}
