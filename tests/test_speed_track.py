"""Test the speedup path: ``max`` preset, autotune, prefetch, cache, CLI, bench."""

from __future__ import annotations

import copy
import json
import pickle
import random
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset, IterableDataset

import llm.cli as cli
import training.accelerator as accelerator
import training.tokenizer as tokenizer_module
import training.trainer.trainer as trainer_module
from model.config import ModelConfig, MoEConfig, TrainingConfig, nexusConfig
from model.core.model import nexusForCausalLM
from training.accelerator import (
    BatchTuneResult,
    HardwareProfile,
    SpeedPreset,
    apply_speed_preset,
    autotune_micro_batch,
    candidate_batches,
    resolve_preset,
)
from training.cache import (
    FORMAT_VERSION,
    CachedPackedDataset,
    build_packed_cache,
    tokenizer_fingerprint,
)
from training.dataset import (
    PackedTensors,
    PackedTokenDataset,
    TokenizedRecord,
    collate_packed_sequences,
    pack_sequences,
)
from training.distributed import DistributedEnvironment
from training.prefetch import _CudaPrefetcher, prefetch_to_device
from training.trainer.trainer import Trainer, TrainingResult, train_from_config
from training.turbo import turbo_report

_CLI_YAML = """
name: tiny-speed-track
model:
  vocab_size: 32
  hidden_size: 32
  num_layers: 1
  num_attention_heads: 4
  shared_kv_heads: 4
  head_dimension: 8
  intermediate_size: 32
  max_context_length: 128
training:
  sequence_length: {sequence_length}
  max_steps: 1
  warmup_steps: 0
  num_workers: 0
  mixed_precision: none
  save_final_checkpoint: false
inference:
  block_size: 8
  default_dtype: float32
"""


def _cuda_profile(**overrides: Any) -> HardwareProfile:
    values: dict[str, Any] = {
        "device_type": "cuda",
        "device_name": "fake-but-capable",
        "world_size": 1,
        "cpu_count": 16,
        "physical_cores": 8,
        "cuda_capability": (8, 0),
        "vram_bytes": 24 * 1024**3,
    }
    values.update(overrides)
    return HardwareProfile(**values)


def _cpu_profile(**overrides: Any) -> HardwareProfile:
    values: dict[str, Any] = {
        "device_type": "cpu",
        "device_name": "fake-cpu",
        "world_size": 1,
        "cpu_count": 16,
        "physical_cores": 8,
        "cuda_capability": None,
        "vram_bytes": None,
    }
    values.update(overrides)
    return HardwareProfile(**values)


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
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


def _moe_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=128,
        moe=MoEConfig(num_experts=4, route_bias_enable=True),
    )


def _training_config(tmp_path: Path, **overrides: Any) -> TrainingConfig:
    settings: dict[str, Any] = {
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "sequence_length": 8,
        "max_steps": 4,
        "warmup_steps": 0,
        "num_workers": 0,
        "activation_checkpointing": False,
        "mixed_precision": "none",
        "log_every_steps": 0,
        "eval_every_steps": 0,
        "save_every_steps": 0,
        "save_final_checkpoint": False,
        "checkpoint_dir": str(tmp_path / "ckpt"),
    }
    settings.update(overrides)
    return TrainingConfig(**settings)


class _StubModel(nn.Module):
    r"""A small model that really runs, enough for Trainer to build an optimizer and scheduler."""

    def __init__(self, vocab_size: int = 8, hidden: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        del attention_mask, segment_ids, return_logits
        logits = self.head(self.embed_tokens(input_ids))
        loss: torch.Tensor | None = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[..., :-1, :].reshape(-1, logits.size(-1)),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}


class _BrokenCompiled(nn.Module):
    r"""
    A wrapper class shaped like ``OptimizedModule`` but whose forward fails on the first call.

    This is how a broken compile backend surfaces: ``torch.compile`` returns a
    normal-looking wrapper module, and the error only appears when the graph is built
    on the first real forward call.

    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self._orig_mod = model

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("compiled graph is invalid")


class _TensorRows(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, count: int = 8, length: int = 4) -> None:
        self.count = count
        self.length = length

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = torch.arange(self.length, dtype=torch.long) + index
        return {"input_ids": row, "labels": row.clone()}


class _OneShotStream(IterableDataset[dict[str, torch.Tensor]]):
    r"""The stream can only be read once: sampling a batch from it consumes the real data."""

    def __init__(self, *batches: dict[str, torch.Tensor]) -> None:
        self._batches = iter(batches)

    def __iter__(self) -> Any:
        return self._batches


class _FakeTokenizer:
    r"""A tokenizer with enough attributes for the fingerprint to distinguish two different
    copies."""

    def __init__(
        self,
        vocab_size: int = 16,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
    ) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del text, add_special_tokens
        return [3, 4, 5, 6, 7, 8, 9, 10, 11]


def _trainer(tmp_path: Path, **overrides: Any) -> Trainer:
    return Trainer(_StubModel(), _training_config(tmp_path, **overrides), device="cpu")


def _cli_config(tmp_path: Path, sequence_length: int = 8) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(_CLI_YAML.format(sequence_length=sequence_length), encoding="utf-8")
    return path


def _tokenized_jsonl(tmp_path: Path, rows: int = 1, width: int = 16) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        "\n".join(json.dumps({"input_ids": list(range(width))}) for _ in range(rows)) + "\n",
        encoding="utf-8",
    )
    return path


def test_training_config_accepts_the_max_preset_and_compile_settings() -> None:
    config = TrainingConfig(
        speed_preset="max",
        compile_mode="max-autotune",
        compile_dynamic=False,
        prefetch_batches=2,
        autotune_batch=True,
    )
    assert config.compile_mode == "max-autotune"
    assert config.prefetch_batches == 2


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"compile_mode": "warp-speed"}, ValueError),
        ({"compile_dynamic": "yes"}, TypeError),
        ({"prefetch_batches": -1}, ValueError),
        ({"prefetch_batches": True}, TypeError),
        ({"autotune_batch": "yes"}, TypeError),
    ],
)
def test_training_config_rejects_invalid_speed_fields(
    overrides: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        TrainingConfig(**overrides)


def test_max_preset_on_cuda_turns_on_compile_prefetch_and_autotune() -> None:
    preset = resolve_preset("max", _cuda_profile())
    assert preset.name == "max"
    assert preset.mixed_precision == "bf16"
    assert preset.compile_model is True
    assert preset.compile_mode == "max-autotune"
    assert preset.compile_dynamic is False
    assert preset.activation_checkpointing is False
    assert preset.num_workers == 8
    assert preset.prefetch_factor == 8
    assert preset.prefetch_batches == 2
    assert preset.autotune_batch is True


def test_max_preset_falls_back_to_fp16_without_bf16_on_cuda() -> None:
    preset = resolve_preset("max", _cuda_profile(cuda_capability=(7, 0)))
    assert preset.mixed_precision == "fp16"
    assert preset.compile_mode == "max-autotune"


def test_max_preset_on_cpu_keeps_compile_off_and_starts_no_h2d_prefetch() -> None:
    preset = resolve_preset("max", _cpu_profile())
    assert preset.name == "max"
    assert preset.compile_model is False
    assert preset.prefetch_batches == 0
    assert preset.prefetch_factor is None
    assert preset.autotune_batch is True
    assert preset.num_workers == 0
    assert preset.num_threads == 8
    assert preset.interop_threads == 1


def test_apply_speed_preset_fills_defaults_and_keeps_explicit_values() -> None:
    profile = _cuda_profile()
    preset = resolve_preset("max", profile)
    base = TrainingConfig(
        num_workers=3,
        mixed_precision="fp32",
        prefetch_batches=5,
    )
    tuned = apply_speed_preset(base, preset=preset, profile=profile)
    assert isinstance(tuned, TrainingConfig)
    assert tuned.num_workers == 3
    assert tuned.mixed_precision == "fp32"
    assert tuned.prefetch_batches == 5
    assert tuned.compile_model is True
    assert tuned.compile_mode == "max-autotune"
    assert tuned.compile_dynamic is False
    assert tuned.autotune_batch is True
    assert tuned.activation_checkpointing is False


def test_legacy_presets_leave_autotune_and_h2d_prefetch_alone() -> None:
    overrides = SpeedPreset.single_gpu_bf16(_cuda_profile()).training_overrides()
    assert "autotune_batch" not in overrides
    assert "prefetch_batches" not in overrides
    assert "compile_dynamic" not in overrides
    assert overrides["compile_mode"] == "default"


def test_candidate_batches_are_divisors_of_the_effective_batch() -> None:
    assert candidate_batches(12) == (1, 2, 3, 4, 6, 12)
    assert candidate_batches(12, max_batch=5) == (1, 2, 3, 4)
    assert candidate_batches(1) == (1,)
    with pytest.raises(ValueError):
        candidate_batches(0)


def test_trainer_defers_compile_when_autotune_will_change_the_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_compile(model: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return model

    monkeypatch.setattr(torch, "compile", fake_compile)
    trainer = _trainer(
        tmp_path,
        batch_size=2,
        gradient_accumulation_steps=2,
        compile_model=True,
        compile_mode="max-autotune",
        compile_dynamic=False,
        autotune_batch=True,
    )
    assert calls == []
    assert trainer._compile_pending is True
    assert trainer.compile_status == "deferred:autotune"

    def fake_tune(*args: Any, **kwargs: Any) -> BatchTuneResult:
        return BatchTuneResult(
            batch_size=4,
            tokens_per_second=123.0,
            tried={1: 10.0, 2: 50.0, 4: 123.0},
            reason="ok",
        )

    monkeypatch.setattr(accelerator, "autotune_micro_batch", fake_tune)
    trainer._maybe_autotune(_TensorRows(), 8)
    trainer._ensure_compiled()

    assert trainer.config.batch_size == 4
    assert trainer.config.gradient_accumulation_steps == 1
    assert calls == [{"mode": "max-autotune", "dynamic": False}]
    assert trainer.compile_status == "compiled"
    assert trainer._compile_pending is False


def test_compile_failure_keeps_the_eager_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_compile(model: Any, **kwargs: Any) -> Any:
        del model, kwargs
        raise RuntimeError("inductor backend is unavailable")

    monkeypatch.setattr(torch, "compile", broken_compile)
    model = _StubModel()
    trainer = Trainer(
        model,
        _training_config(tmp_path, compile_model=True, compile_mode="max-autotune"),
        device="cpu",
    )
    assert trainer.model is model
    assert trainer.compile_status == "skipped:compile-failed"


def test_accelerate_reports_a_deferred_compile(tmp_path: Path) -> None:
    profile = _cpu_profile()
    preset = resolve_preset("max", profile)
    trainer = _trainer(tmp_path, autotune_batch=True)
    path = accelerator.accelerate(
        trainer,
        preset=preset,
        profile=profile,
        compile_model=True,
        backends=False,
        optimizer=False,
        monitor=False,
    )
    assert trainer.compile_status == "deferred:autotune"
    trainer.autotune_report = {"skipped": "run is shorter than 8 steps"}
    report = path.report()
    assert report["compile"] == "deferred:autotune"
    assert report["autotune"] == {"skipped": "run is shorter than 8 steps"}
    assert report["settings"]["compile"] == "deferred:autotune"
    assert report["preset"] == "max"
    assert report["compile_verified"] is None
    assert report["compile_error"] is None


def test_compile_preflight_warms_a_real_window_and_restores_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_compile(model: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return model

    monkeypatch.setattr(torch, "compile", fake_compile)
    trainer = Trainer(
        _StubModel(),
        _training_config(
            tmp_path,
            compile_model=True,
            compile_mode="max-autotune",
            compile_dynamic=False,
            autotune_batch=True,
        ),
        device="cpu",
    )
    counters = dict(vars(trainer.state))
    dataset = _TensorRows(count=4, length=4)
    trainer._ensure_compiled(dataset)

    assert calls == [{"mode": "max-autotune", "dynamic": False}]
    assert trainer.compile_status == "compiled"
    assert trainer.compile_verified is True
    assert trainer.compile_error is None
    assert vars(trainer.state) == counters
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_compile_preflight_falls_back_to_eager_when_the_first_graph_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _StubModel()
    trainer = Trainer(
        model,
        _training_config(tmp_path, compile_model=True, autotune_batch=True),
        device="cpu",
    )
    assert trainer._compile_pending is True

    def broken_compile(module: nn.Module, **kwargs: Any) -> nn.Module:
        del kwargs
        return _BrokenCompiled(module)

    monkeypatch.setattr(torch, "compile", broken_compile)
    trainer._ensure_compiled(_TensorRows())

    assert trainer.model is model
    assert trainer.compile_status == "skipped:compile-failed"
    assert trainer.compile_verified is False
    assert "compiled graph is invalid" in (trainer.compile_error or "")
    assert trainer.state.global_step == 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_precompiled_model_rolls_back_to_its_original_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _StubModel()

    def broken_compile(module: nn.Module, **kwargs: Any) -> nn.Module:
        del kwargs
        return _BrokenCompiled(module)

    monkeypatch.setattr(torch, "compile", broken_compile)
    trainer = Trainer(
        model,
        _training_config(tmp_path, compile_model=True, compile_mode="max-autotune"),
        device="cpu",
    )
    assert trainer.compile_status == "compiled"
    assert trainer.model is not model

    trainer._ensure_compiled(_TensorRows())

    assert trainer.model is model
    assert trainer.compile_status == "skipped:compile-failed"
    assert trainer.compile_verified is False


def test_compile_preflight_does_not_consume_a_streaming_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The smoke run must not pull a batch out of the stream that the training run will use.

    An ``IterableDataset`` may be single-pass, so sampling here would consume the only
    batch and the run would finish with 0 steps -- no checkpoint.

    """

    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    trainer = Trainer(
        _StubModel(),
        _training_config(
            tmp_path,
            compile_model=True,
            compile_mode="max-autotune",
            save_final_checkpoint=True,
        ),
        device="cpu",
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    stream = _OneShotStream({"input_ids": ids, "labels": ids.clone()})

    result = trainer.train(stream, max_steps=1)

    assert trainer.compile_status == "compiled"
    assert trainer.compile_verified is None
    assert result.global_step == 1
    assert len(result.checkpoints) == 1


def test_autotune_restores_rng_router_load_and_counters(tmp_path: Path) -> None:
    model = nexusForCausalLM(_moe_model_config())
    trainer = Trainer(model, _training_config(tmp_path, batch_size=2), device="cpu")
    route_buffers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for module in model.modules():
        getter = getattr(module, "pending_route_state", None)
        if not callable(getter):
            continue
        pending = getter()
        if pending is None:
            continue
        load, tokens = pending
        with torch.no_grad():
            load.add_(3.0)
            tokens.add_(2.0)
        route_buffers.append((load, tokens, load.clone(), tokens.clone()))
    assert route_buffers, "the MoE configuration must expose router load buffers"

    batch = {
        "input_ids": torch.randint(0, 64, (2, 5)),
        "labels": torch.randint(0, 64, (2, 5)),
    }
    torch.manual_seed(1234)
    random.seed(1234)
    torch_state = torch.get_rng_state().clone()
    python_state = random.getstate()
    counters = dict(vars(trainer.state))
    was_training = model.training

    result = autotune_micro_batch(
        trainer,
        batch,
        candidates=(1, 2),
        repeats=1,
        warmup=0,
        device="cpu",
    )

    assert result.batch_size > 0
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert model.training == was_training
    for load, tokens, expected_load, expected_tokens in route_buffers:
        torch.testing.assert_close(load, expected_load)
        torch.testing.assert_close(tokens, expected_tokens)
    assert vars(trainer.state) == counters
    assert all(parameter.grad is None for parameter in model.parameters())


def test_autotune_stops_at_the_first_out_of_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(tmp_path)
    batch = {
        "input_ids": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.ones(1, 4, dtype=torch.long),
    }
    seen: list[int] = []

    def fake_window(self: Trainer, batches: Any) -> torch.Tensor:
        del self
        size = int(batches[0]["input_ids"].shape[0])
        seen.append(size)
        if size >= 4:
            raise RuntimeError("CUDA out of memory")
        return torch.zeros(())

    monkeypatch.setattr(Trainer, "_train_window", fake_window)
    result = autotune_micro_batch(
        trainer,
        batch,
        candidates=(1, 2, 4, 8),
        repeats=1,
        warmup=0,
        device="cpu",
    )
    assert seen == [1, 2, 4]
    assert result.reason == "out of memory at batch_size=4"
    assert set(result.tried) == {1, 2, 4}
    assert result.tried[4] == 0.0


def test_resume_reapplies_the_tuned_batch_without_probing_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(
        tmp_path,
        batch_size=2,
        gradient_accumulation_steps=2,
        autotune_batch=True,
    )
    trainer._restore_training_state(
        {
            "tuned_batch_size": 4,
            "tuned_gradient_accumulation_steps": 1,
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
        }
    )
    assert trainer.config.batch_size == 4
    assert trainer.config.gradient_accumulation_steps == 1
    assert trainer._autotuned is True
    assert trainer.autotune_report == {
        "batch_size": 4,
        "gradient_accumulation_steps": 1,
        "effective_batch": 4,
        "restored": True,
    }

    def explode(*args: Any, **kwargs: Any) -> BatchTuneResult:
        del args, kwargs
        raise AssertionError("a resumed run must not probe the batch again")

    monkeypatch.setattr(accelerator, "autotune_micro_batch", explode)
    trainer._maybe_autotune(_TensorRows(), 8)
    assert trainer.autotune_report["restored"] is True  # type: ignore[index]


def test_autotune_skip_reasons_leave_the_config_alone(tmp_path: Path) -> None:
    dataset = _TensorRows()

    distributed = _trainer(tmp_path, autotune_batch=True)
    distributed.distributed = DistributedEnvironment(world_size=2, rank=0, local_rank=0)
    distributed._maybe_autotune(dataset, 8)
    assert distributed.autotune_report == {"skipped": "distributed run"}
    assert distributed.config.batch_size == 1

    sharded = _trainer(tmp_path, autotune_batch=True)
    sharded.config = replace(sharded.config, fsdp_enable=True)
    sharded._maybe_autotune(dataset, 8)
    assert sharded.autotune_report == {"skipped": "fsdp run"}

    short = _trainer(tmp_path, autotune_batch=True)
    short._maybe_autotune(dataset, 7)
    assert short.autotune_report == {"skipped": "run is shorter than 8 steps"}

    resumed = _trainer(tmp_path, autotune_batch=True)
    resumed.state.global_step = 1
    resumed._maybe_autotune(dataset, 8)
    assert resumed.autotune_report == {"skipped": "resumed run"}

    foreign = _trainer(tmp_path, autotune_batch=True)
    foreign._maybe_autotune(object(), 8)  # type: ignore[arg-type]
    assert foreign.autotune_report == {"skipped": "dataset is not a Dataset or IterableDataset"}

    streaming = _trainer(tmp_path, autotune_batch=True)
    row = torch.ones(4, dtype=torch.long)
    streaming._maybe_autotune(_OneShotStream({"input_ids": row, "labels": row.clone()}), 8)
    assert streaming.autotune_report == {
        "skipped": "streaming dataset cannot be sampled without consuming it"
    }


def test_autotune_probe_reports_its_measurement_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(
        tmp_path,
        batch_size=2,
        gradient_accumulation_steps=2,
        autotune_batch=True,
    )
    captured: dict[str, Any] = {}

    def fake_tune(*args: Any, **kwargs: Any) -> BatchTuneResult:
        del args
        captured.update(kwargs)
        return BatchTuneResult(
            batch_size=2,
            tokens_per_second=40.0,
            tried={1: 10.0, 2: 40.0, 4: 20.0},
            reason="ok",
        )

    monkeypatch.setattr(accelerator, "autotune_micro_batch", fake_tune)
    trainer._maybe_autotune(_TensorRows(), 8)

    assert captured["repeats"] == 2
    assert captured["warmup"] == 1
    report = trainer.autotune_report
    assert report is not None
    assert report["repeats"] == 2
    assert report["warmup"] == 1
    assert report["probe_batches"] == 1
    assert report["batch_size"] == 2
    assert report["gradient_accumulation_steps"] == 2


def test_autotune_restores_the_eval_mode_of_the_model(tmp_path: Path) -> None:
    model = _StubModel()
    trainer = Trainer(model, _training_config(tmp_path), device="cpu")
    model.eval()
    batch = {
        "input_ids": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.ones(1, 4, dtype=torch.long),
    }
    autotune_micro_batch(trainer, batch, candidates=(1,), repeats=1, warmup=0, device="cpu")
    assert model.training is False


def test_resume_refuses_a_different_effective_batch(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, batch_size=2, gradient_accumulation_steps=2)
    with pytest.raises(ValueError, match="effective batch"):
        trainer._restore_training_state(
            {
                "tuned_batch_size": 4,
                "tuned_gradient_accumulation_steps": 2,
                "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate(),
            }
        )
    assert trainer.config.batch_size == 2
    assert trainer.config.gradient_accumulation_steps == 2
    assert trainer._autotuned is False


def test_new_phase_keeps_the_configured_split_when_the_tuned_one_differs(
    tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path, batch_size=2, gradient_accumulation_steps=2)
    trainer._restore_training_state(
        {
            "tuned_batch_size": 4,
            "tuned_gradient_accumulation_steps": 2,
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
        },
        reset_step=True,
    )
    assert trainer.config.batch_size == 2
    assert trainer.config.gradient_accumulation_steps == 2
    assert trainer._autotuned is False
    assert trainer.autotune_report == {
        "skipped": "configured effective batch differs from the checkpoint",
        "effective_batch": 4,
        "checkpoint_effective_batch": 8,
    }


def test_prefetch_with_an_injected_transfer_preserves_order() -> None:
    batches = [{"input_ids": torch.tensor([index])} for index in range(6)]

    def transfer(batch: Any, device: torch.device) -> dict[str, torch.Tensor]:
        del device
        return {"input_ids": batch["input_ids"] + 100}

    received = list(prefetch_to_device(batches, "cpu", 2, transfer=transfer))
    assert [int(item["input_ids"]) for item in received] == list(range(100, 106))


def test_prefetch_surfaces_producer_errors_in_order() -> None:
    batches = [{"input_ids": torch.tensor([index])} for index in range(6)]

    def transfer(batch: Any, device: torch.device) -> dict[str, torch.Tensor]:
        del device
        if int(batch["input_ids"]) == 3:
            raise ValueError("transfer failed")
        return batch

    received: list[int] = []
    with pytest.raises(ValueError, match="transfer failed"):
        for item in prefetch_to_device(batches, "cpu", 1, transfer=transfer):
            received.append(int(item["input_ids"]))
    assert received == [0, 1, 2]


def test_prefetch_close_is_idempotent_and_stops_an_infinite_source() -> None:
    def source() -> Any:
        while True:
            yield {"input_ids": torch.tensor([1])}
            time.sleep(0.01)

    prefetcher = _CudaPrefetcher(
        source(), torch.device("cpu"), depth=1, transfer=lambda batch, device: batch
    )
    assert next(prefetcher) is not None
    started = time.perf_counter()
    prefetcher.close()
    prefetcher.close()
    assert time.perf_counter() - started < 3.0


def test_prefetch_is_a_pass_through_when_there_is_nothing_to_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("a CPU run without a transfer must not start a thread")

    monkeypatch.setattr("training.prefetch._CudaPrefetcher", forbidden)
    batches = [{"input_ids": torch.tensor([1])}]
    assert list(prefetch_to_device(batches, "cpu", 4)) == batches
    assert list(prefetch_to_device(batches, "cpu", 2)) == batches


def test_prefetch_closes_the_underlying_iterator_when_the_consumer_stops() -> None:
    closed: list[bool] = []

    class Source:
        def __iter__(self) -> Any:
            try:
                for index in range(100):
                    yield {"input_ids": torch.tensor([index])}
            finally:
                closed.append(True)

    stream = iter(prefetch_to_device(Source(), "cpu", 2, transfer=lambda batch, device: batch))
    next(stream)
    stream.close()
    assert closed == [True]


def test_train_closes_the_batch_stream_when_it_stops_at_the_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    real_prefetch = trainer_module.prefetch_to_device

    def recording(batches: Any, device: Any, depth: int = 0) -> Any:
        stream = real_prefetch(batches, device, depth)
        try:
            yield from stream
        finally:
            closed.append(True)

    monkeypatch.setattr(trainer_module, "prefetch_to_device", recording)
    trainer = Trainer(_StubModel(), _training_config(tmp_path), device="cpu")
    dataset = PackedTokenDataset([list(range(8)) for _ in range(4)], sequence_length=8)
    result = trainer.train(dataset, max_steps=1)

    assert result.global_step == 1
    assert closed == [True]


def _masked_records() -> list[TokenizedRecord]:
    return [
        TokenizedRecord(input_ids=[3, 4, 5, 6, 7], attention_mask=[1, 1, 0, 1, 1]),
        TokenizedRecord(input_ids=[8, 9, 10]),
    ]


def test_build_packed_cache_matches_pack_sequences(tmp_path: Path) -> None:
    records = _masked_records() * 2
    output = tmp_path / "packed"
    manifest = build_packed_cache(records, output, sequence_length=8)
    expected = list(pack_sequences(records, 8, drop_remainder=True, include_metadata=False))

    assert manifest["format_version"] == FORMAT_VERSION
    assert manifest["sequence_length"] == 8
    assert manifest["dtype"] == "int32"
    assert manifest["count"] == len(expected)
    assert manifest["tokens"] == len(expected) * 8
    assert manifest["shards"][0]["has_attention_mask"] is True
    assert manifest["shards"][0]["has_segment_ids"] is True

    dataset = CachedPackedDataset(output)
    assert len(dataset) == len(expected)
    for index, sequence in enumerate(expected):
        row = dataset[index]
        assert row.input_ids.tolist() == sequence.input_ids
        assert row.labels.tolist() == sequence.labels
        assert row.attention_mask is not None
        assert row.attention_mask.tolist() == sequence.attention_mask
        assert row.segment_ids is not None
        assert row.segment_ids.tolist() == sequence.segment_ids


def test_cache_omits_masks_that_carry_no_information(tmp_path: Path) -> None:
    records = [TokenizedRecord(input_ids=[1, 2, 3, 4, 5, 6, 7, 8])] * 2
    output = tmp_path / "plain"
    manifest = build_packed_cache(records, output, sequence_length=8)
    assert manifest["shards"][0]["has_attention_mask"] is False
    assert manifest["shards"][0]["has_segment_ids"] is False

    row = CachedPackedDataset(output)[0]
    assert row.attention_mask is None
    assert row.segment_ids is None
    assert row.labels.tolist() == row.input_ids.tolist()

    batch = collate_packed_sequences([CachedPackedDataset(output)[0] for _ in range(2)])
    assert batch["input_ids"].shape == (2, 8)
    assert "attention_mask" not in batch
    assert "segment_ids" not in batch


def test_cache_keeps_mask_and_segment_columns_when_they_matter(tmp_path: Path) -> None:
    output = tmp_path / "masked"
    build_packed_cache(_masked_records() * 2, output, sequence_length=8)
    dataset = CachedPackedDataset(output)
    batch = collate_packed_sequences([dataset[0], dataset[1]])
    assert batch["attention_mask"].shape == (2, 8)
    assert (batch["attention_mask"] == 0).any()
    assert batch["segment_ids"].shape == (2, 8)


def test_cache_reads_shards_lazily_and_survives_pickling(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    build_packed_cache(_masked_records() * 2, output, sequence_length=8, shard_sequences=1)
    dataset = CachedPackedDataset(output)
    assert dataset._arrays == {}
    first = dataset[0]
    assert 0 in dataset._arrays
    assert 1 not in dataset._arrays
    dataset[1]
    assert 1 in dataset._arrays

    restored = pickle.loads(pickle.dumps(dataset))
    assert restored._arrays == {}
    assert restored[0].input_ids.tolist() == first.input_ids.tolist()
    cloned = copy.deepcopy(dataset)
    assert cloned._arrays == {}
    assert len(cloned) == len(dataset)


def test_cache_refuses_a_directory_that_already_exists(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    records = _masked_records()
    build_packed_cache(records, output, sequence_length=8)
    with pytest.raises(FileExistsError):
        build_packed_cache(records, output, sequence_length=8)
    manifest = build_packed_cache(records, output, sequence_length=8, overwrite=True)
    assert manifest["format_version"] == FORMAT_VERSION
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".packed")] == []


def test_cache_overwrite_replaces_the_snapshot_atomically(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    build_packed_cache(
        [TokenizedRecord(input_ids=[1, 2, 3, 4, 5, 6, 7, 8])],
        output,
        sequence_length=8,
    )
    build_packed_cache(
        [TokenizedRecord(input_ids=[9, 10, 11, 12, 13, 14, 15, 16])],
        output,
        sequence_length=8,
        overwrite=True,
    )
    assert CachedPackedDataset(output)[0].input_ids.tolist() == [
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
    ]
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".packed")] == []


def test_cache_refuses_an_empty_corpus(tmp_path: Path) -> None:
    output = tmp_path / "empty"
    with pytest.raises(ValueError, match="no full sequence"):
        build_packed_cache([TokenizedRecord(input_ids=[1, 2])], output, sequence_length=8)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_cache_refuses_token_ids_outside_int32(tmp_path: Path) -> None:
    output = tmp_path / "wide"
    with pytest.raises(ValueError, match="int32"):
        build_packed_cache(
            [TokenizedRecord(input_ids=[1, 2, 2**40, 4, 5, 6, 7, 8])],
            output,
            sequence_length=8,
        )
    assert not output.exists()


def test_cache_refuses_a_manifest_from_another_format(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    build_packed_cache(_masked_records(), output, sequence_length=8)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = "nexus-packed-v0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported packed cache format"):
        CachedPackedDataset(output)


def test_cache_refuses_rows_that_do_not_match_the_manifest(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    build_packed_cache(_masked_records(), output, sequence_length=8)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sequence_length"] = 16
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    dataset = CachedPackedDataset(output)
    with pytest.raises(ValueError, match="expected rows of 16"):
        dataset[0]


def test_cache_reports_a_missing_shard_file(tmp_path: Path) -> None:
    output = tmp_path / "packed"
    build_packed_cache(_masked_records(), output, sequence_length=8)
    shard = output / "shard-00000.input_ids.npy"
    shard.unlink()
    with pytest.raises(FileNotFoundError, match="shard file missing"):
        CachedPackedDataset(output)[0]


def test_tokenizer_fingerprint_separates_tokenizers() -> None:
    first = _FakeTokenizer(eos_token_id=1)
    second = _FakeTokenizer(eos_token_id=2)
    assert tokenizer_fingerprint(None) is None
    assert tokenizer_fingerprint(object()) is None
    assert tokenizer_fingerprint(first) == tokenizer_fingerprint(_FakeTokenizer(eos_token_id=1))
    assert tokenizer_fingerprint(first) != tokenizer_fingerprint(second)


def test_packed_tensors_collate_emits_optional_columns_only_when_needed() -> None:
    ids = torch.arange(4, dtype=torch.long)
    labels = ids.clone()
    plain = PackedTensors(input_ids=ids, labels=labels)
    masked = PackedTensors(
        input_ids=ids,
        labels=labels,
        attention_mask=torch.tensor([1, 1, 0, 1]),
        segment_ids=torch.tensor([0, 0, 1, 1]),
    )
    batch = collate_packed_sequences([plain, masked])
    assert batch["input_ids"].tolist() == [ids.tolist(), ids.tolist()]
    assert "attention_mask" in batch
    assert "segment_ids" in batch
    full_mask = torch.ones(4, dtype=torch.long)
    without_padding = collate_packed_sequences(
        [
            PackedTensors(input_ids=ids, labels=labels, attention_mask=full_mask),
            plain,
        ]
    )
    assert "attention_mask" not in without_padding
    assert "segment_ids" not in without_padding


def test_cache_command_writes_a_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _tokenized_jsonl(tmp_path)
    output = tmp_path / "packed"
    code = cli.main(
        [
            "cache",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--sequence-length",
            "8",
        ]
    )
    assert code == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == FORMAT_VERSION
    assert manifest["count"] == 2
    assert manifest["tokens"] == 16
    printed = json.loads(capsys.readouterr().out)
    assert printed["count"] == 2


def test_cache_command_rejects_a_zero_shard_size(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _tokenized_jsonl(tmp_path)
    output = tmp_path / "packed"
    code = cli.main(
        [
            "cache",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--sequence-length",
            "8",
            "--shard-sequences",
            "0",
        ]
    )
    assert code == 1
    assert "shard_sequences must be positive" in capsys.readouterr().err
    assert not output.exists()


def test_train_selects_a_cached_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "packed"
    build_packed_cache([TokenizedRecord(input_ids=list(range(16)))], cache, sequence_length=8)
    config = _cli_config(tmp_path)
    seen: dict[str, Any] = {}

    def fake_train(config: Any, *, dataset: Any, tokenizer: Any, **kwargs: Any) -> TrainingResult:
        del config, tokenizer, kwargs
        seen["dataset"] = dataset
        return TrainingResult(global_step=1, tokens_seen=8, loss=1.0, elapsed_seconds=0.0)

    monkeypatch.setattr(trainer_module, "train_from_config", fake_train)
    code = cli.main(["train", "--config", str(config), "--dataset", str(cache)])
    assert code == 0
    assert isinstance(seen["dataset"], CachedPackedDataset)


def test_train_refuses_a_cache_with_another_sequence_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "packed"
    build_packed_cache([TokenizedRecord(input_ids=list(range(16)))], cache, sequence_length=8)
    config = _cli_config(tmp_path, sequence_length=16)

    def explode(*args: Any, **kwargs: Any) -> TrainingResult:
        del args, kwargs
        raise AssertionError("training must not start with a mismatched cache")

    monkeypatch.setattr(trainer_module, "train_from_config", explode)
    code = cli.main(["train", "--config", str(config), "--dataset", str(cache)])
    assert code == 1
    assert "was built for sequence_length=8" in capsys.readouterr().err


def test_train_refuses_a_cache_built_with_another_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "corpus.jsonl"
    dataset.write_text(json.dumps({"text": "hello world"}) + "\n", encoding="utf-8")
    cache = tmp_path / "packed"
    first = _FakeTokenizer(eos_token_id=1)
    second = _FakeTokenizer(eos_token_id=2)
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda path: first)
    assert (
        cli.main(
            [
                "cache",
                "--dataset",
                str(dataset),
                "--output",
                str(cache),
                "--sequence-length",
                "8",
                "--tokenizer",
                "tokenizer.json",
            ]
        )
        == 0
    )

    def explode(*args: Any, **kwargs: Any) -> TrainingResult:
        del args, kwargs
        raise AssertionError("training must not start with a mismatched cache")

    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda path: second)
    monkeypatch.setattr(trainer_module, "train_from_config", explode)
    config = _cli_config(tmp_path)
    code = cli.main(
        [
            "train",
            "--config",
            str(config),
            "--dataset",
            str(cache),
            "--tokenizer",
            "tokenizer.json",
        ]
    )
    assert code == 1
    assert "built with a different tokenizer" in capsys.readouterr().err


def test_parser_accepts_the_max_preset() -> None:
    args = cli.build_parser().parse_args(
        ["train", "--config", "cfg.yaml", "--dataset", "one.jsonl", "--speed", "max"]
    )
    assert args.speed_preset == "max"


def test_max_preset_trains_and_reports_on_cpu(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_model_config(),
        training=_training_config(tmp_path, speed_preset="max", max_steps=2),
    )
    records = [list(range(8)) for _ in range(4)]
    dataset = PackedTokenDataset(records, sequence_length=8)
    result = train_from_config(config, dataset=dataset, device="cpu")

    assert result.global_step == 2
    assert result.speed is not None
    assert result.speed["preset"] == "max"
    assert result.speed["compile"] == "off"
    assert result.speed["autotune"] == {"skipped": "run is shorter than 8 steps"}


def test_turbo_report_extracts_the_metered_fields() -> None:
    result = TrainingResult(
        global_step=3,
        tokens_seen=96,
        loss=1.5,
        elapsed_seconds=2.0,
        speed={
            "preset": "max",
            "compile": "deferred:autotune",
            "autotune": {"batch_size": 4, "gradient_accumulation_steps": 1},
            "throughput": {
                "steps": 3,
                "tokens_per_second": 48.0,
                "step_seconds_p50": 0.1,
                "step_seconds_p95": 0.2,
                "device_peak_memory_bytes": 1024,
            },
            "hardware": {"device_type": "cpu"},
            "notes": ["note"],
        },
    )
    report = turbo_report(result)
    assert report["preset"] == "max"
    assert report["compile"] == "deferred:autotune"
    assert report["steps"] == 3
    assert report["tokens_per_second"] == 48.0
    assert report["step_seconds_p95"] == 0.2
    assert report["metered_steps"] == 3
    assert report["hardware"] == {"device_type": "cpu"}


def test_bench_tool_compares_presets_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools import bench_training_speed

    config = _cli_config(tmp_path)
    dataset = tmp_path / "corpus.jsonl"
    dataset.write_text(
        "\n".join(json.dumps({"input_ids": list(range(8))}) for _ in range(4)) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "bench.json"
    code = bench_training_speed.main(
        [
            "--config",
            str(config),
            "--dataset",
            str(dataset),
            "--presets",
            "off,max",
            "--steps",
            "1",
            "--json",
            str(output),
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["environment"]["steps"] == 1
    off, maximum = payload["results"]
    assert (off["preset"], maximum["preset"]) == ("off", "max")
    assert off["status"] == maximum["status"] == "BENCHMARKED"
    assert off["tokens_per_second"] is not None
    assert off["tokens_per_second"] == off["tokens_per_second_overall"]
    assert maximum["tokens_per_second_overall"] is not None
    assert maximum["compile"] == "off"
    assert maximum["autotune"] == {"skipped": "run is shorter than 8 steps"}
    assert maximum["effective_batch"] == 1
    capsys.readouterr()


def test_bench_isolate_runs_each_preset_in_its_own_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools import bench_training_speed

    config = _cli_config(tmp_path)
    dataset = _tokenized_jsonl(tmp_path)
    output = tmp_path / "bench.json"
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        del kwargs
        commands.append(list(command))
        preset = command[command.index("--presets") + 1]
        child_json = Path(command[command.index("--json") + 1])
        record = {
            "preset": preset,
            "status": "BENCHMARKED",
            "elapsed_seconds": 1.0,
            "seconds_per_step": 1.0,
            "tokens_per_second": 8.0,
            "tokens_per_second_overall": 8.0,
            "step_seconds_p50": None,
            "step_seconds_p95": None,
            "peak_memory_bytes": None,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "compile": "off",
            "autotune": None,
        }
        child_json.write_text(json.dumps({"results": [record]}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(bench_training_speed.subprocess, "run", fake_run)
    code = bench_training_speed.main(
        [
            "--config",
            str(config),
            "--dataset",
            str(dataset),
            "--presets",
            "off,max",
            "--steps",
            "1",
            "--json",
            str(output),
            "--isolate",
        ]
    )

    assert code == 0
    assert len(commands) == 2
    assert all("--_single" in command for command in commands)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [record["preset"] for record in payload["results"]] == ["off", "max"]
