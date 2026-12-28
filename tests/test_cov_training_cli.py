r"""
Coverage for the training loop, checkpoint I/O, weight loading, and the CLI paths.

Every test here asserts a behavior that could be wrong: an input that is rejected, a value that
must come out the other way, or a boundary the loader must not cross. No test exists to make a
number go up.
"""

from __future__ import annotations

import json
import math
import re
import runpy
import sys
from argparse import Namespace
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset, IterableDataset

import llm.cli as cli
import llm.cli_commands as cli_commands
import model.loading as loading_module
import tools.benchmark as benchmark_module
import tools.profile as profile_module
import training.checkpoint as checkpoint_module
import training.tokenizer as tokenizer_module
import training.trainer.trainer as trainer_module
from model.config import InferenceConfig, ModelConfig, TrainingConfig, nexusConfig
from model.core.model import nexusForCausalLM
from tools.benchmark import run_benchmark_cli
from tools.memory_report import run_memory_report_cli, weight_bytes_per_parameter
from tools.profile import profile_forward, profile_module_hooks, run_profile_cli
from training.checkpoint import (
    TRAINING_STATE_FILENAME,
    _canonicalize_model_state,
    _publish_directory,
    _resolve_checkpoint,
    _tokenizer_metadata,
    convert_checkpoint,
    latest_checkpoint,
    load_checkpoint,
    resume_from_checkpoint,
    save_checkpoint,
)
from training.checkpoint_metadata import _jsonable, _model_config
from training.distributed import DistributedEnvironment
from training.tokenizer import SimpleTokenizer, TokenizerConfig
from training.trainer.trainer import (
    Trainer,
    _extract_loss,
    _model_max_positions,
    _model_vocab_size,
    autocast_context,
    build_scheduler,
    close_distributed,
    mixed_precision_dtype,
    train_from_config,
    unwrap_model,
)

_TRAIN_YAML = (
    "name: tiny\n"
    "model:\n"
    "  vocab_size: 32\n"
    "  hidden_size: 32\n"
    "  num_layers: 1\n"
    "  num_attention_heads: 4\n"
    "  shared_kv_heads: 4\n"
    "  head_dimension: 8\n"
    "  intermediate_size: 32\n"
    "  max_context_length: 32\n"
    "inference:\n"
    "  block_size: 8\n"
    "  default_dtype: float32\n"
    "training:\n"
    "  sequence_length: 8\n"
    "  max_steps: 1\n"
    "  warmup_steps: 0\n"
    "  num_workers: 0\n"
    "  activation_checkpointing: false\n"
    "  mixed_precision: none\n"
)


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=4,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=32,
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
    r"""A real training model that reports its own loss, no decoder stack needed."""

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


class _RecordingLabelsModel(_StubModel):
    r"""Keeps the labels it was handed so tests can inspect them."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_labels: list[torch.Tensor] = []

    def forward(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor | None]:
        self.seen_labels.append(kwargs["labels"].detach().clone())
        return super().forward(*args, **kwargs)


class _FlakyLossModel(nn.Module):
    r"""Finite on the first microbatch, not finite on the second."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8)
        self.calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        del attention_mask, segment_ids, return_logits
        self.calls += 1
        logits = self.head(self.embed_tokens(input_ids))
        loss = nn.functional.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.size(-1)),
            labels[..., 1:].reshape(-1),
            ignore_index=-100,
        )
        if self.calls > 1:
            loss = loss * float("inf")
        return {"logits": logits, "loss": loss}


class _BatchStream(IterableDataset[dict[str, torch.Tensor]]):
    r"""A stream that runs dry after one step, so a run with no steps still terminates."""

    def __init__(self, *batches: dict[str, torch.Tensor]) -> None:
        self._batches = iter(batches)

    def __iter__(self) -> Any:
        return self._batches


class _UnsizedDataset(Dataset[dict[str, torch.Tensor]]):
    r"""A map-style dataset that does not report its own length."""

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {"input_ids": torch.zeros(1, 4, dtype=torch.long)}


@dataclass
class _RecordingScaler:
    r"""Stands in for the AMP scaler so its checkpointed state can be observed."""

    restored: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {"scale": 8.0}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.restored = state


def test_build_scheduler_rejects_an_unusable_horizon() -> None:
    optimizer = AdamW(nn.Linear(2, 2).parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="max_steps must be positive"):
        build_scheduler(optimizer, max_steps=0)
    with pytest.raises(ValueError, match="warmup_steps must be non-negative"):
        build_scheduler(optimizer, max_steps=10, warmup_steps=-1)


def test_build_scheduler_anneals_to_the_configured_floor() -> None:
    r"""The floor is the value of the last steps of a run, so it can be configured."""

    def final_lr(min_lr_ratio: float) -> float:
        optimizer = AdamW(nn.Linear(2, 2).parameters(), lr=1e-3)
        config = TrainingConfig(
            learning_rate=1e-3, warmup_steps=0, max_steps=100, min_lr_ratio=min_lr_ratio
        )
        scheduler = build_scheduler(optimizer, config)
        for _ in range(100):
            scheduler.step()
        return optimizer.param_groups[0]["lr"]

    assert final_lr(0.03) == pytest.approx(3e-5)
    assert final_lr(0.1) == pytest.approx(1e-4)
    assert final_lr(0.03) < final_lr(0.1)
    optimizer = AdamW(nn.Linear(2, 2).parameters(), lr=1e-3)
    config = TrainingConfig(learning_rate=1e-3, warmup_steps=0, max_steps=10, min_lr_ratio=0.1)
    scheduler = build_scheduler(optimizer, config, max_steps=10, min_lr_ratio=0.5)
    for _ in range(10):
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)


def test_training_config_validates_min_lr_ratio() -> None:
    from model.config import TrainingConfig as Config

    Config(min_lr_ratio=0.0)
    Config(min_lr_ratio=1.0)
    with pytest.raises(ValueError, match="min_lr_ratio must be between 0 and 1"):
        Config(min_lr_ratio=1.5)
    with pytest.raises(TypeError, match="min_lr_ratio must be a number"):
        Config(min_lr_ratio=True)  # type: ignore[arg-type]


def test_grad_norm_is_logged_after_a_step(tmp_path: Path) -> None:
    r"""Without a grad norm you cannot tell a clipped run from a clean one."""

    collected: list[dict[str, Any]] = []
    trainer = _trainer(tmp_path, log_fn=collected.append, log_every_steps=1)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    assert trainer.optimizer_step() is True
    assert trainer.state.last_grad_norm > 0.0
    trainer._after_step(1.5, interval=0, limit=10, checkpoints=[], eval_fn=None)
    assert collected[0]["grad_norm"] == pytest.approx(trainer.state.last_grad_norm)


def test_a_step_is_logged_once_even_when_after_step_runs_twice(tmp_path: Path) -> None:
    r"""
    One optimizer step prints one line, no matter how many times the hook is touched.

    A pointer is what makes the log emission idempotent. Without it, a step whose
    number is divisible by ``log_every_steps`` would print on every call, which is
    how a run writes step 40 and then step 50 twice in a row: two calls for the
    same ``global_step`` would otherwise be indistinguishable from two steps.

    """

    collected: list[dict[str, Any]] = []
    trainer = _trainer(tmp_path, log_fn=collected.append, log_every_steps=10)
    trainer.state.global_step = 40
    trainer.state.last_grad_norm = 3.5
    trainer._after_step(1.5, interval=0, limit=100, checkpoints=[], eval_fn=None)
    trainer._after_step(9.5, interval=0, limit=100, checkpoints=[], eval_fn=None)
    assert [event["step"] for event in collected] == [40]
    assert collected[0]["loss"] == pytest.approx(1.5)
    assert collected[0]["grad_norm"] == pytest.approx(3.5)

    trainer.state.global_step = 50
    trainer._after_step(2.5, interval=0, limit=100, checkpoints=[], eval_fn=None)
    assert [event["step"] for event in collected] == [40, 50]


def test_mixed_precision_dtype_rejects_an_unknown_precision() -> None:
    with pytest.raises(ValueError, match="unsupported mixed_precision value: fp8"):
        mixed_precision_dtype("fp8")
    assert mixed_precision_dtype("float16") is torch.float16


def test_float16_autocast_is_refused_on_cpu_while_bfloat16_is_not() -> None:
    layer = nn.Linear(4, 4)
    inputs = torch.ones(2, 4)
    with autocast_context(torch.device("cpu"), "fp16"):
        assert layer(inputs).dtype is torch.float32
    with autocast_context(torch.device("cpu"), "bf16"):
        assert layer(inputs).dtype is torch.bfloat16
    with autocast_context(torch.device("cpu"), "bf16", enabled=False):
        assert layer(inputs).dtype is torch.float32


def test_grad_scaler_prefers_the_modern_constructor_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert trainer_module._grad_scaler(False) is None
    assert isinstance(trainer_module._grad_scaler(True), torch.amp.GradScaler)

    def _unsupported(*_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("GradScaler() got an unexpected keyword argument")

    legacy = object()
    monkeypatch.setattr(torch.amp, "GradScaler", _unsupported)
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda *a, **k: legacy)
    assert trainer_module._grad_scaler(True) is legacy


def test_extract_loss_accepts_a_tuple_output_and_rejects_a_bad_envelope() -> None:
    vocab = 5
    logits = torch.randn(1, 4, vocab)
    input_ids = torch.tensor([[0, 1, 2, 3]])
    labels = torch.tensor([[0, 1, -100, 3]])

    loss = _extract_loss((logits,), input_ids, vocab, labels)
    expected = nn.functional.cross_entropy(
        logits[..., :-1, :].reshape(-1, vocab), labels[..., 1:].reshape(-1), ignore_index=-100
    )
    assert torch.allclose(loss, expected)

    with pytest.raises(TypeError, match=re.escape("model loss must be a torch.Tensor")):
        _extract_loss({"loss": 1.5}, input_ids, vocab)
    with pytest.raises(TypeError, match="model output must contain loss or logits"):
        _extract_loss({}, input_ids, vocab)


def test_model_vocab_size_falls_back_to_its_modules() -> None:
    class _Nested(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Module()
            self.inner.table = nn.Embedding(37, 4)

    assert _model_vocab_size(_Nested()) == 37
    with pytest.raises(ValueError, match="unable to determine model vocabulary size"):
        _model_vocab_size(nn.Linear(2, 2))


def test_model_max_positions_ignores_unusable_context_lengths() -> None:
    def _with(value: Any) -> nn.Module:
        model = nn.Module()
        model.config = SimpleNamespace(max_context_length=value)
        return model

    assert _model_max_positions(_with(None)) is None
    assert _model_max_positions(_with("not-a-number")) is None
    assert _model_max_positions(_with(0)) is None
    assert _model_max_positions(_with(64)) == 64


def test_a_wrapped_distributed_model_is_recognised_only_by_a_real_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Wrapper(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

    wrapped = _Wrapper(nn.Linear(2, 2))
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", _Wrapper)
    assert trainer_module._is_distributed_module(wrapped) is True
    assert trainer_module._is_distributed_module(nn.Linear(2, 2)) is False
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kw: model)
    assert trainer_module._is_distributed_module(wrapped) is False


def test_trainer_reads_a_plain_mapping_config(tmp_path: Path) -> None:
    trainer = Trainer(
        _StubModel(),
        {
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "num_workers": 0,
            "mixed_precision": "none",
        },
        device="cpu",
    )
    assert trainer.config.batch_size == 2
    assert trainer.config.mixed_precision == "none"
    assert trainer.config.sequence_length == TrainingConfig().sequence_length
    assert trainer.checkpoint_manager.checkpoint_dir == Path(TrainingConfig().checkpoint_dir)


def test_trainer_rejects_a_config_whose_invariants_were_broken_afterwards() -> None:
    broken_accumulation = TrainingConfig()
    object.__setattr__(broken_accumulation, "gradient_accumulation_steps", 0)
    with pytest.raises(ValueError, match="gradient_accumulation_steps must be positive"):
        Trainer(_StubModel(), broken_accumulation, device="cpu")

    broken_batch = TrainingConfig()
    object.__setattr__(broken_batch, "batch_size", 0)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        Trainer(_StubModel(), broken_batch, device="cpu")


def test_trainer_takes_the_device_from_the_distributed_environment() -> None:
    optimizer = AdamW(nn.Linear(2, 2).parameters(), lr=1e-3)
    trainer = Trainer(
        nn.Module(),
        TrainingConfig(activation_checkpointing=False, mixed_precision="none"),
        device="cuda",
        distributed=DistributedEnvironment(world_size=1, device=torch.device("cuda")),
        optimizer=optimizer,
    )
    assert trainer.device == torch.device("cuda")
    assert trainer.scaler is None
    assert trainer.optimizer is optimizer
    assert trainer.scheduler.base_lrs == [1e-3]


def test_compile_model_routes_the_model_through_torch_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Compiled(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.module(*args, **kwargs)

    calls: list[Any] = []
    monkeypatch.setattr(
        torch, "compile", lambda model, **kwargs: (calls.append(model), _Compiled(model))[1]
    )
    model = _StubModel()
    trainer = Trainer(
        model,
        _training_config(tmp_path, compile_model=True),
        device="cpu",
    )
    assert calls == [model]
    assert isinstance(trainer.model, _Compiled)
    assert unwrap_model(trainer.model) is model
    assert len(trainer.optimizer.param_groups[0]["params"]) == len(list(model.parameters()))


def test_trainer_rejects_an_optimizer_it_cannot_use() -> None:
    config = TrainingConfig(activation_checkpointing=False, mixed_precision="none")
    with pytest.raises(TypeError, match=re.escape("optimizer must be a torch.optim.Optimizer")):
        Trainer(_StubModel(), config, device="cpu", optimizer=cast(Any, object()))
    frozen = _StubModel()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(ValueError, match="at least one trainable parameter"):
        Trainer(_StubModel(), config, device="cpu", optimizer=AdamW(frozen.parameters(), lr=1e-3))


def test_a_successful_fsdp_wrap_is_adopted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Sharded(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

    seen: list[dict[str, Any]] = []

    def _wrap(model: nn.Module, **kwargs: Any) -> nn.Module:
        seen.append(kwargs)
        return _Sharded(model)

    monkeypatch.setattr(trainer_module, "wrap_fsdp", _wrap)
    model = _StubModel()
    trainer = Trainer(model, _training_config(tmp_path, fsdp_enable=True), device="cpu")
    assert isinstance(trainer.model, _Sharded)
    assert unwrap_model(trainer.model) is model
    assert seen[0]["shard_grad_op"] is True
    assert seen[0]["mixed_precision"] is None
    assert len(trainer.optimizer.param_groups[0]["params"]) == len(list(model.parameters()))


def _trainer(
    tmp_path: Path,
    model: nn.Module | None = None,
    *,
    log_fn: Any = None,
    **overrides: Any,
) -> Trainer:
    return Trainer(
        model or _StubModel(),
        _training_config(tmp_path, **overrides),
        device="cpu",
        log_fn=log_fn,
    )


def test_global_step_property_tracks_the_applied_step(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    assert trainer.global_step == 0
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    assert trainer.optimizer_step() is True
    assert trainer.global_step == trainer.state.global_step == 1


def test_a_window_with_no_supervised_token_is_dropped_not_applied(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    before = [p.detach().clone() for p in trainer.model.parameters()]

    trainer.state.window_tokens = 0
    assert trainer.optimizer_step() is False
    assert trainer.state.skipped_steps == 1
    assert trainer.state.accumulated_steps == 0
    assert trainer.state.global_step == 0
    assert all(p.grad is None for p in trainer.model.parameters())
    for parameter, weight in zip(trainer.model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, weight)


def test_gradient_scaling_applies_the_exact_factor(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    before = {
        name: p.grad.detach().clone()
        for name, p in trainer.model.named_parameters()
        if p.grad is not None
    }
    assert before

    trainer._scale_gradients(1.0)
    for name, gradient in before.items():
        torch.testing.assert_close(gradient, dict(trainer.model.named_parameters())[name].grad)

    trainer._scale_gradients(0.5)
    for name, gradient in before.items():
        torch.testing.assert_close(
            dict(trainer.model.named_parameters())[name].grad, gradient * 0.5
        )

    trainer._scale_gradients(0.0)
    for name in before:
        assert torch.count_nonzero(dict(trainer.model.named_parameters())[name].grad) == 0


def test_fsdp_clipping_delegates_to_the_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, float]] = []

    class _FakeFSDP(nn.Module):
        @staticmethod
        def clip_grad_norm_(model: Any, maximum: float) -> torch.Tensor:
            calls.append((model, maximum))
            return torch.tensor(7.5)

    monkeypatch.setattr(trainer_module, "FullyShardedDataParallel", _FakeFSDP)
    trainer = _trainer(tmp_path)
    trainer.model.add_module("shard", _FakeFSDP())
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    before = {
        name: p.grad.detach().clone()
        for name, p in trainer.model.named_parameters()
        if p.grad is not None
    }

    assert trainer._clip_grad_norm(1e-8) == 7.5
    assert calls == [(trainer.model, 1e-8)]
    for name, gradient in before.items():
        torch.testing.assert_close(dict(trainer.model.named_parameters())[name].grad, gradient)


def test_a_non_finite_trailing_window_is_not_flushed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _trainer(tmp_path, log_every_steps=1, eval_every_steps=1)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    trainer.train_step({"input_ids": input_ids, "labels": input_ids.clone()})
    for parameter in trainer.model.parameters():
        if parameter.grad is not None:
            parameter.grad.fill_(float("nan"))
    trainer.state.global_step = 1
    checkpoints: list[Path] = []
    evaluated: list[Any] = []
    assert (
        trainer._close_accumulation_window(
            interval=1,
            limit=1,
            checkpoints=checkpoints,
            eval_fn=evaluated.append,
        )
        is False
    )
    assert capsys.readouterr().out == ""
    assert evaluated == []
    assert checkpoints == []
    assert trainer.state.skipped_steps == 1
    assert trainer.state.global_step == 1
    assert trainer.state.accumulated_steps == 0


def test_a_window_of_fully_masked_targets_is_not_a_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _trainer(tmp_path, log_every_steps=1, eval_every_steps=1, max_steps=1)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    result = trainer.train(
        _BatchStream(
            {
                "input_ids": input_ids,
                "labels": torch.full((1, 4), -100, dtype=torch.long),
            }
        ),
        max_steps=1,
    )
    assert result.global_step == 0
    assert result.skipped_steps == 0
    assert result.non_finite_losses == 0
    assert result.loss is None
    assert result.checkpoints == []
    assert capsys.readouterr().out == ""


def test_context_length_is_only_checked_when_the_model_declares_one(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer._max_positions_cache = 0
    trainer._check_context_length(torch.zeros(1, 4096, dtype=torch.long))

    trainer._max_positions_cache = 8
    with pytest.raises(ValueError, match="exceeds the model context length of 8"):
        trainer._check_context_length(torch.zeros(1, 16, dtype=torch.long))
    trainer._check_context_length(torch.zeros(1, 8, dtype=torch.long))


def test_after_step_only_fires_once_a_step_exists(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, eval_every_steps=1)
    checkpoints: list[Path] = []
    trainer.state.global_step = 0
    assert (
        trainer._after_step(1.0, interval=1, limit=1, checkpoints=checkpoints, eval_fn=None)
        is False
    )
    assert checkpoints == []

    evaluated: list[Any] = []
    trainer.state.global_step = 1
    assert (
        trainer._after_step(
            1.0, interval=0, limit=5, checkpoints=checkpoints, eval_fn=evaluated.append
        )
        is False
    )
    assert evaluated == [trainer]
    assert checkpoints == []


def test_logging_falls_back_to_stdout_without_a_log_callable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    silent = _trainer(tmp_path, log_every_steps=1)
    silent.state.global_step = 2
    silent._after_step(1.5, interval=0, limit=10, checkpoints=[], eval_fn=None)
    printed = capsys.readouterr().out
    assert "'step': 2" in printed
    assert "'loss': 1.5" in printed

    collected: list[dict[str, Any]] = []
    logged = _trainer(tmp_path, log_fn=collected.append, log_every_steps=1)
    logged.state.global_step = 2
    logged._after_step(1.5, interval=0, limit=10, checkpoints=[], eval_fn=None)
    assert capsys.readouterr().out == ""
    assert collected[0]["step"] == 2
    assert collected[0]["loss"] == pytest.approx(1.5)
    assert collected[0]["lr"] == pytest.approx(logged.learning_rate)


def test_epoch_budget_reuses_the_measured_epoch_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agreed: list[int] = []
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kw: model)
    monkeypatch.setattr(
        trainer_module, "all_reduce_min", lambda value: agreed.append(value) or value
    )
    trainer = _trainer(tmp_path, max_steps=4)
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))

    class _Sized(Dataset[dict[str, torch.Tensor]]):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.zeros(1, 4, dtype=torch.long) + index}

    trainer.state.min_epoch_batches = 7
    assert trainer._epoch_budget(_Sized()) == 7
    assert agreed == []


def test_a_dataset_that_cannot_report_its_length_is_refused_under_ddp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kw: model)
    trainer = _trainer(tmp_path, max_steps=4)
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    dataset = _UnsizedDataset()
    assert trainer._epoch_budget(dataset) is None
    with pytest.raises(ValueError, match="max_batches_per_epoch"):
        trainer._require_epoch_budget(dataset)
    capped = _trainer(tmp_path, max_steps=4, max_batches_per_epoch=2)
    capped.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    capped._require_epoch_budget(dataset)
    assert capped._epoch_budget(dataset) == 2


def test_a_non_finite_window_is_skipped_and_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _trainer(tmp_path, model=_FlakyLossModel(), max_steps=2, log_every_steps=1)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    result = trainer.train(
        _BatchStream(
            {"input_ids": input_ids, "labels": input_ids.clone()},
            {"input_ids": input_ids, "labels": input_ids.clone()},
        ),
        max_steps=2,
    )
    assert result.global_step == 1
    assert result.skipped_steps == 1
    assert result.non_finite_losses == 1
    assert math.isfinite(cast(float, result.loss))
    assert result.checkpoints == []
    assert capsys.readouterr().out.count("'step': 1") == 1


def test_a_rank_without_supervision_still_runs_a_zero_weight_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kw: model)
    model = _RecordingLabelsModel()
    trainer = _trainer(tmp_path, model=model, max_steps=4)
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    monkeypatch.setattr(
        trainer_module,
        "all_reduce_sum_many",
        lambda values: [v + 3 for v in values],
    )

    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.full((1, 4), -100, dtype=torch.long)
    trainer.train_step({"input_ids": input_ids, "labels": labels})

    assert torch.equal(labels, torch.full((1, 4), -100, dtype=torch.long))
    assert trainer.state.window_tokens == 3
    seen = model.seen_labels[0]
    assert seen[0, :-1].tolist() == [-100, -100, -100]
    assert seen[0, -1].item() == 4
    gradients = [
        parameter.grad for parameter in trainer.model.parameters() if parameter.grad is not None
    ]
    assert gradients and all(torch.count_nonzero(g) == 0 for g in gradients)
    assert trainer.optimizer_step() is True
    assert trainer.state.global_step == 1


def test_a_rank_with_supervision_is_not_zeroed_by_an_empty_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kw: model)
    model = _RecordingLabelsModel()
    trainer = _trainer(tmp_path, model=model, max_steps=4)
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    monkeypatch.setattr(trainer_module, "all_reduce_sum_many", lambda values: list(values))

    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = input_ids.clone()
    labels[0, 0] = -100
    trainer.train_step({"input_ids": input_ids, "labels": labels})

    assert trainer.state.window_tokens == 3
    gradients = [
        parameter.grad for parameter in trainer.model.parameters() if parameter.grad is not None
    ]
    assert gradients and any(torch.count_nonzero(g) > 0 for g in gradients)
    assert trainer.optimizer_step() is True
    assert trainer.state.global_step == 1


def test_resume_without_a_checkpoint_names_the_directory(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, max_steps=2)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with pytest.raises(RuntimeError, match="resume checkpoint does not exist") as excinfo:
        trainer.train(
            _BatchStream({"input_ids": input_ids, "labels": input_ids.clone()}), resume=True
        )
    assert str(trainer.checkpoint_manager.checkpoint_dir) in str(excinfo.value)
    assert excinfo.value.__cause__ is not None
    assert trainer.state.global_step == 0


def test_training_state_round_trips_the_scaler_and_counters(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.scaler = cast(Any, _RecordingScaler())
    state = trainer._training_state()
    assert state["scaler_state"] == {"scale": 8.0}
    assert "cuda_rng_state_all" not in state

    restored = _trainer(tmp_path)
    scaler = _RecordingScaler()
    restored.scaler = cast(Any, scaler)
    restored._restore_training_state(
        {
            "scaler_state": {"scale": 4.0},
            "batches_in_epoch": 2,
            "min_epoch_batches": 5,
            "total_loss": 1.5,
            "total_tokens": 7,
            "skipped_steps": 1,
            "non_finite_losses": 3,
        }
    )
    assert scaler.restored == {"scale": 4.0}
    assert restored.state.batches_in_epoch == 2
    assert restored.state.min_epoch_batches == 5
    assert restored.state.total_loss == pytest.approx(1.5)
    assert restored.state.total_tokens == 7
    assert restored.state.skipped_steps == 1
    assert restored.state.non_finite_losses == 3

    restored._restore_training_state(None)
    assert restored.state.total_tokens == 7
    assert restored.state.skipped_steps == 1


def test_evaluate_ignores_batches_without_supervision(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4]])
    metrics = trainer.evaluate(
        _BatchStream(
            {
                "input_ids": ids,
                "labels": torch.full((1, 4), -100, dtype=torch.long),
            },
            {"input_ids": ids, "labels": ids.clone()},
        )
    )
    assert metrics["examples"] == 3.0
    assert math.isfinite(metrics["loss"]) and metrics["loss"] > 0.0


def test_train_step_requires_input_ids(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    with pytest.raises(KeyError, match="input_ids"):
        trainer.train_step({"labels": torch.tensor([[1, 2, 3, 4]])})
    assert trainer.state.accumulated_steps == 0


def _one_batch_dataset() -> _BatchStream:
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    return _BatchStream({"input_ids": ids, "labels": ids.clone()})


def test_train_from_config_accepts_a_yaml_path(tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(_TRAIN_YAML + f"  checkpoint_dir: {tmp_path / 'ckpt'}\n", encoding="utf-8")
    result = train_from_config(path, dataset=_one_batch_dataset(), device="cpu")
    assert result.global_step == 1
    assert result.tokens_seen == 8


def test_train_from_config_accepts_a_mapping(tmp_path: Path) -> None:
    document = {
        "model": {
            "vocab_size": 32,
            "hidden_size": 32,
            "num_layers": 1,
            "num_attention_heads": 4,
            "shared_kv_heads": 4,
            "head_dimension": 8,
            "intermediate_size": 32,
            "max_context_length": 32,
        },
        "training": {
            "sequence_length": 8,
            "max_steps": 1,
            "warmup_steps": 0,
            "num_workers": 0,
            "activation_checkpointing": False,
            "mixed_precision": "none",
            "checkpoint_dir": str(tmp_path / "ckpt"),
        },
    }
    result = train_from_config(document, dataset=_one_batch_dataset(), device="cpu")
    assert result.global_step == 1


def test_train_from_config_needs_a_model_for_a_bare_training_config(
    tmp_path: Path,
) -> None:
    config = _training_config(tmp_path, max_steps=1)
    with pytest.raises(ValueError, match="a model with a model config is required"):
        train_from_config(config, dataset=_one_batch_dataset(), device="cpu")

    model = nexusForCausalLM(_tiny_model_config())
    result = train_from_config(config, model=model, dataset=_one_batch_dataset(), device="cpu")
    assert result.global_step == 1


def test_train_from_config_requires_a_dataset(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_model_config())
    with pytest.raises(ValueError, match="dataset is required for training"):
        train_from_config(_training_config(tmp_path, max_steps=1), model=model, device="cpu")


def test_train_from_config_leaves_a_run_alone_without_a_speed_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    ``speed_preset`` must not by default modify a run's configuration.

    The three fields a preset fills (precision, ``compile``, checkpointing) change
    both what is computed and the memory cost, so they may only be changed when
    the configuration asks for it.

    """

    import training.accelerator as accelerator

    def refuse(*args: object, **kwargs: object) -> object:
        pytest.fail("accelerate must not run when speed_preset is left at its default")

    monkeypatch.setattr(accelerator, "accelerate", refuse)
    result = train_from_config(
        _training_config(tmp_path, max_steps=1),
        model=nexusForCausalLM(_tiny_model_config()),
        dataset=_one_batch_dataset(),
        device="cpu",
    )
    assert result.global_step == 1
    assert result.speed is None


def test_train_from_config_applies_the_preset_before_building_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The preset must be filled in before ``Trainer.__init__``, not after.

    ``compile_model``, the loader's worker count, and checkpointing are read exactly
    once at construction, so a preset applied afterwards is a configuration that
    was skipped while the report still says the run is fast.

    """

    import training.accelerator as accelerator

    seen: dict[str, Any] = {}

    class _FakePath:
        def report(self) -> dict[str, Any]:
            return {"preset": "cpu_single"}

    def fake_accelerate(
        trainer: object, *, preset: object = None, profile: object = None, **kwargs: object
    ) -> object:
        seen["trainer"] = trainer
        seen["preset"] = getattr(preset, "name", None)
        return _FakePath()

    monkeypatch.setattr(accelerator, "accelerate", fake_accelerate)
    config = nexusConfig(
        model=_tiny_model_config(),
        training=_training_config(
            tmp_path,
            max_steps=1,
            num_workers=2,
            activation_checkpointing=True,
            speed_preset="cpu_single",
        ),
    )
    result = train_from_config(config, dataset=_one_batch_dataset(), device="cpu")

    captured = cast(Any, seen["trainer"])
    assert seen["preset"] == "cpu_single"
    assert captured.config.activation_checkpointing is False
    assert captured.config.num_workers == 0
    assert result.speed == {"preset": "cpu_single"}


def test_accelerate_reports_throughput_for_a_real_step(tmp_path: Path) -> None:
    r"""
    The ``accelerate`` clock must survive a real step.

    The binding chain is: the hook opens the window in ``_train_window``, the hook
    closes it in ``optimizer_step``, and the report reads the closed samples.

    """

    from training.accelerator import SpeedPreset, accelerate, detect_hardware

    trainer = Trainer(_StubModel(), _training_config(tmp_path, max_steps=1), device="cpu")
    profile = detect_hardware("cpu")
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        path = accelerate(trainer, preset=SpeedPreset.cpu_single(profile), profile=profile)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0]])
        trainer.train(_BatchStream({"input_ids": ids, "labels": ids.clone()}), max_steps=1)
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)
        torch.set_flush_denormal(False)

    report = path.report()
    assert report["preset"] == "cpu_single"
    assert report["settings"]["optimizer"] in {"fused", "foreach"}
    assert report["throughput"]["steps"] == 1
    assert report["throughput"]["tokens_per_second"] > 0


def test_unwrap_model_sees_through_torch_compile() -> None:
    r"""
    A compiled model must still answer questions about its forward signature.

    ``torch.compile`` wraps the original module in ``OptimizedModule``; stopping
    at that class, ``inspect.signature(forward)`` sees only ``(*args, **kwargs)``
    and the trainer loses the asynchronous token counting that compile just saved.

    """

    class _Inner(nn.Module):
        def forward(self, input_ids: torch.Tensor, supervised_count: int | None = None):
            del supervised_count
            return input_ids

    class _Optimized(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self._orig_mod = module

    inner = _Inner()
    assert unwrap_model(_Optimized(inner)) is inner


def test_a_compiled_run_writes_a_checkpoint_a_plain_model_can_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    ``compile_model`` must not leave the wrapper class name in the written weights.

    ``OptimizedModule`` stores state-dict keys under ``_orig_mod.*``. Writing those
    keys as-is means the checkpoint is only readable by a run that also compiles,
    while ``evaluate``, ``from_checkpoint`` and any non-compiling resume run cannot
    load a single weight.

    """

    class _Compiled(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self._orig_mod = module

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self._orig_mod(*args, **kwargs)

    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: _Compiled(model))
    config = nexusConfig(
        model=_tiny_model_config(),
        training=_training_config(
            tmp_path,
            max_steps=1,
            compile_model=True,
            save_final_checkpoint=True,
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_one_batch_dataset(), max_steps=1)
    checkpoint = result.checkpoints[-1]

    plain = nexusForCausalLM(_tiny_model_config())
    load_checkpoint(plain, path=checkpoint, load_optimizer=False)
    assert all(not key.startswith("_orig_mod.") for key in plain.state_dict())


def test_a_gpu_preset_fills_only_fields_left_at_their_defaults() -> None:
    r"""
    A preset fills the blanks, and on GPU it does not touch checkpointing.

    This is the rule that makes a preset usable on a hand-tuned configuration:
    any value other than the default is a deliberate choice. On GPU, saving memory
    with activation checkpointing remains the model runner's choice, because it
    depends on the free VRAM rather than the card type.

    """

    from training.accelerator import HardwareProfile, SpeedPreset, apply_speed_preset

    profile = HardwareProfile(
        device_type="cuda",
        device_name="fake-but-capable",
        world_size=1,
        cpu_count=16,
        physical_cores=8,
        cuda_capability=(8, 0),
        vram_bytes=24 * 1024**3,
    )
    preset = SpeedPreset.single_gpu_bf16(profile)
    base = TrainingConfig(num_workers=3, activation_checkpointing=True)
    tuned = apply_speed_preset(base, preset=preset, profile=profile)

    assert isinstance(tuned, TrainingConfig)
    assert tuned.num_workers == 3, "an explicit worker count must survive a preset"
    assert tuned.compile_model is True, "compile is off by default and the preset turns it on"
    assert tuned.mixed_precision == "bf16"
    assert tuned.activation_checkpointing is True, (
        "the GPU preset must not trade memory for speed behind the caller's back"
    )


def test_close_distributed_tears_the_process_group_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []
    monkeypatch.setattr(trainer_module, "destroy_distributed", lambda: closed.append("closed"))
    close_distributed()
    assert closed == ["closed"]


def test_jsonable_renders_every_metadata_shape(tmp_path: Path) -> None:
    @dataclass
    class _Point:
        x: int
        y: Path

    class _ToDict:
        def to_dict(self) -> dict[str, Any]:
            return {"scale": torch.float16}

    class _Opaque:
        def __repr__(self) -> str:
            return "<opaque>"

    assert _jsonable(tmp_path / "run") == str(tmp_path / "run")
    assert _jsonable(torch.bfloat16) == "torch.bfloat16"
    assert _jsonable(_Point(1, tmp_path)) == {"x": 1, "y": str(tmp_path)}
    assert _jsonable(_ToDict()) == {"scale": "torch.float16"}
    assert _jsonable(_Opaque()) == "<opaque>"
    assert _jsonable({"set": {1}}) == {"set": [1]}


def test_model_config_metadata_accepts_every_config_shape() -> None:
    def _with(config: Any) -> nn.Module:
        model = nn.Module()
        model.config = config
        return model

    assert _model_config(_with(None)) is None
    assert _model_config(_with({"vocab_size": 8})) == {"vocab_size": 8}

    @dataclass
    class _Config:
        vocab_size: int = 8

    assert _model_config(_with(_Config())) == {"vocab_size": 8}
    assert _model_config(_with(7)) is None


def test_tokenizer_metadata_uses_the_declared_backend_or_the_attributes(
    tmp_path: Path,
) -> None:
    assert _tokenizer_metadata(None) is None

    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=16))
    tokenizer.train_from_iterator(["alpha beta"], length=1)
    metadata = _tokenizer_metadata(tokenizer)
    assert metadata is not None
    assert metadata["config"]["vocab_size"] == 16
    assert metadata["vocab_size"] == tokenizer.vocab_size

    class _Duck:
        config = {"kind": "duck"}
        special_tokens = ("<pad>",)
        metadata = {"trained_on": "a.txt"}

        def vocab_size(self) -> int:
            return 4

    duck = cast(Any, _Duck())
    duck_metadata = _tokenizer_metadata(duck)
    assert duck_metadata == {
        "config": {"kind": "duck"},
        "metadata": {"trained_on": "a.txt"},
        "special_tokens": ["<pad>"],
        "vocab_size": 4,
    }
    assert _tokenizer_metadata(cast(Any, object())) is None


def test_saving_with_a_tokenizer_writes_its_metadata_sidecar(tmp_path: Path) -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=16))
    tokenizer.train_from_iterator(["alpha beta"], length=1)
    path = save_checkpoint(
        nexusForCausalLM(_tiny_model_config()),
        checkpoint_dir=tmp_path,
        tokenizer=tokenizer,
        step=1,
    )
    sidecar = json.loads((path / "tokenizer_metadata.json").read_text(encoding="utf-8"))
    assert sidecar["vocab_size"] == tokenizer.vocab_size
    assert sidecar["config"]["vocab_size"] == 16


def test_publish_replaces_a_previous_checkpoint_and_clears_stale_backups(
    tmp_path: Path,
) -> None:
    import os

    target = tmp_path / "checkpoint-00000001"
    target.mkdir()
    stale = tmp_path / f".{target.name}.old-{os.getpid()}"
    stale.mkdir()
    (stale / "metadata.json").write_text("{}", encoding="utf-8")
    staging = tmp_path / ".staging"
    staging.mkdir()
    (staging / "metadata.json").write_text('{"step": 2}', encoding="utf-8")

    _publish_directory(staging, target)

    assert json.loads((target / "metadata.json").read_text(encoding="utf-8")) == {"step": 2}
    assert not stale.exists()
    assert not staging.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


def test_a_failed_publish_restores_the_previous_checkpoint(tmp_path: Path) -> None:
    target = tmp_path / "checkpoint-00000001"
    target.mkdir()
    (target / "metadata.json").write_text('{"step": 1}', encoding="utf-8")
    unreachable = tmp_path / "missing" / "staging"

    with pytest.raises(OSError):
        _publish_directory(unreachable, target)

    assert json.loads((target / "metadata.json").read_text(encoding="utf-8")) == {"step": 1}
    assert not list(tmp_path.glob(f".{target.name}.old-*"))


def test_a_failed_file_save_keeps_the_published_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "run.pt"
    target.write_bytes(b"previous")

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(torch, "save", _fail)
    with pytest.raises(OSError, match="no space left"):
        save_checkpoint(nexusForCausalLM(_tiny_model_config()), path=target, step=1)
    assert target.read_bytes() == b"previous"
    assert not (tmp_path / "run.pt.tmp").exists()


def test_a_failed_directory_save_leaves_no_orphan_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "checkpoint-00000001"
    save_checkpoint(nexusForCausalLM(_tiny_model_config()), checkpoint_dir=target, step=1)

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(torch, "save", _fail)
    with pytest.raises(OSError, match="no space left"):
        save_checkpoint(nexusForCausalLM(_tiny_model_config()), checkpoint_dir=target, step=2)
    assert (target / "metadata.json").exists()
    assert not list(tmp_path.glob(f".{target.name}.*"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["LATEST", target.name]


def test_only_the_main_process_writes_a_flat_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    barriers: list[str] = []
    monkeypatch.setattr(checkpoint_module, "is_main_process", lambda: False)
    monkeypatch.setattr(checkpoint_module, "synchronize", lambda: barriers.append("sync"))
    target = tmp_path / "run.pt"
    assert save_checkpoint(nexusForCausalLM(_tiny_model_config()), path=target, step=1) == target
    assert not target.exists()
    assert barriers == ["sync"]


def test_a_flat_file_carries_the_optimizer_and_scheduler(tmp_path: Path) -> None:
    model = nexusForCausalLM(_tiny_model_config())
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = build_scheduler(optimizer, max_steps=4, warmup_steps=0)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    target = run_dir / "run.pt"
    save_checkpoint(model, path=target, step=3, optimizer=optimizer, scheduler=scheduler)
    payload = torch.load(target, map_location="cpu", weights_only=True)
    assert set(payload) == {"model", "optimizer", "scheduler", "metadata"}
    assert payload["metadata"]["step"] == 3
    (run_dir / "LATEST").write_text("run.pt", encoding="utf-8")

    restored = nexusForCausalLM(_tiny_model_config())
    restored_optimizer = AdamW(restored.parameters(), lr=1e-3)
    restored_scheduler = build_scheduler(restored_optimizer, max_steps=4, warmup_steps=0)
    result = resume_from_checkpoint(
        restored, run_dir, optimizer=restored_optimizer, scheduler=restored_scheduler
    )
    assert result.path == target
    assert result.metadata.step == 3
    assert result.optimizer_state_dict is not None
    assert result.scheduler_state_dict is not None
    assert restored_scheduler.base_lrs == [1e-3]
    torch.testing.assert_close(
        restored.get_parameter("embed_tokens.weight"),
        model.get_parameter("embed_tokens.weight"),
    )


def test_resolve_falls_back_to_the_newest_metadata_directory(tmp_path: Path) -> None:
    import os

    names = [f"checkpoint-{index:08d}" for index in range(1, 9)]
    for name in names:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "metadata.json").write_text("{}", encoding="utf-8")
    found = list(tmp_path.iterdir())
    newest = found[-2]
    for directory in found:
        stamp = 90 if directory == newest else 10
        os.utime(directory, ns=(stamp, stamp))
        os.utime(directory / "metadata.json", ns=(stamp, stamp))
    assert newest.stat().st_mtime_ns > found[-1].stat().st_mtime_ns
    assert _resolve_checkpoint(tmp_path) == newest
    assert latest_checkpoint(tmp_path) == newest

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no checkpoint metadata found"):
        _resolve_checkpoint(empty)


def test_canonicalize_passes_through_a_non_mapping_payload() -> None:
    payload = [("weight", torch.zeros(2))]
    assert _canonicalize_model_state(payload) is payload


def test_a_file_that_is_not_a_checkpoint_fails_loudly(tmp_path: Path) -> None:
    target = tmp_path / "junk.pt"
    torch.save([("not", "a state dict")], target)
    model = nexusForCausalLM(_tiny_model_config())
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match="not a state dict"):
        load_checkpoint(model, path=target)
    for name, weight in before.items():
        torch.testing.assert_close(dict(model.named_parameters())[name], weight)


def test_a_training_checkpoint_without_metadata_is_refused(tmp_path: Path) -> None:
    source = nexusForCausalLM(_tiny_model_config())
    directory = tmp_path / "checkpoint-00000004"
    directory.mkdir()
    torch.save(source.state_dict(), directory / "model.pt")
    torch.save({}, directory / TRAINING_STATE_FILENAME)
    model = nexusForCausalLM(_tiny_model_config())
    with pytest.raises(FileNotFoundError, match=re.escape("missing metadata.json")):
        load_checkpoint(model, path=directory)


def test_metadata_records_the_mixture_and_dataloader_state(tmp_path: Path) -> None:
    path = save_checkpoint(
        nexusForCausalLM(_tiny_model_config()),
        checkpoint_dir=tmp_path,
        step=2,
        data_mixture_version="mix-2024-05",
        dataloader_state={"epoch": 3, "batch": 7},
    )
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["data_mixture_version"] == "mix-2024-05"
    assert metadata["dataloader_state"] == {"epoch": 3, "batch": 7}


def test_convert_reads_a_flat_file_with_its_metadata(tmp_path: Path) -> None:
    source = nexusForCausalLM(_tiny_model_config())
    flat = tmp_path / "run.pt"
    torch.save({"model": source.state_dict(), "metadata": {"step": 7}}, flat)
    output = tmp_path / "converted.safetensors"
    result = convert_checkpoint(flat, output, target_format="safetensors")
    assert result == {"format": "safetensors", "path": str(output)}

    from safetensors import safe_open

    with safe_open(output, framework="pt", device="cpu") as handle:
        assert handle.metadata() == {"step": "7"}
        loaded = handle.get_tensor("embed_tokens.weight")
    torch.testing.assert_close(loaded, source.state_dict()["embed_tokens.weight"])


def test_convert_reports_a_missing_safetensors_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = nexusForCausalLM(_tiny_model_config())
    path = save_checkpoint(source, checkpoint_dir=tmp_path, step=1)
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.delitem(sys.modules, "safetensors.torch", raising=False)
    with pytest.raises(RuntimeError, match="safetensors is required"):
        convert_checkpoint(path, tmp_path / "out.safetensors", target_format="safetensors")


def test_convert_rejects_formats_it_cannot_write(tmp_path: Path) -> None:
    path = save_checkpoint(nexusForCausalLM(_tiny_model_config()), checkpoint_dir=tmp_path, step=1)
    with pytest.raises(RuntimeError, match="requires a model-specific exporter"):
        convert_checkpoint(path, tmp_path / "out.gguf", target_format="gguf")
    with pytest.raises(ValueError, match="unsupported checkpoint format: onnx"):
        convert_checkpoint(path, tmp_path / "out.onnx", target_format="onnx")


def _nexus_config() -> ModelConfig:
    from test_checkpoint import _nexus_tiny_config

    return _nexus_tiny_config()


def _write_nexus_file(path: Path, config: ModelConfig) -> dict[str, torch.Tensor]:
    from test_checkpoint import _write_nexus_safetensors

    tensors, _ = _write_nexus_safetensors(path, config)
    return tensors


def _qkv(model: nn.Module) -> torch.Tensor:
    return model.get_parameter("transformer.layers.0.attention.attention.qkv_proj.weight")


def test_a_missing_safetensors_checkpoint_is_named(tmp_path: Path) -> None:
    model = nexusForCausalLM(_nexus_config())
    with pytest.raises(FileNotFoundError, match="Hugging Face safetensors checkpoint not found"):
        loading_module.inspect_hf_nexus_moe_safetensors(model, tmp_path / "missing.safetensors")
    (tmp_path / "directory").mkdir()
    with pytest.raises(FileNotFoundError, match=re.escape("model.safetensors")):
        loading_module.inspect_hf_nexus_moe_safetensors(model, tmp_path / "directory")


def test_a_missing_safetensors_backend_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    _write_nexus_file(checkpoint, config)
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.delitem(sys.modules, "safetensors.torch", raising=False)
    with pytest.raises(RuntimeError, match="safetensors is required"):
        loading_module.inspect_hf_nexus_moe_safetensors(nexusForCausalLM(config), checkpoint)


def test_the_load_plan_requires_a_model_config(tmp_path: Path) -> None:
    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    _write_nexus_file(checkpoint, config)
    with pytest.raises(TypeError, match="model must expose a ModelConfig instance"):
        loading_module.inspect_hf_nexus_moe_safetensors(nn.Linear(2, 2), checkpoint)


def test_a_schema_mismatch_names_what_is_missing_and_what_is_unexpected() -> None:
    one_layer = replace(_nexus_config(), num_layers=1)
    model = nexusForCausalLM(one_layer)
    model.config = replace(_nexus_config(), num_layers=2, tie_embeddings=True)
    with pytest.raises(ValueError) as excinfo:
        loading_module._nexus_moe_load_plan(model)
    message = str(excinfo.value)
    assert "model does not match the nexus-MoE parameter schema" in message
    assert "missing: transform" in message and "layers.1" in message
    assert "unexpected: lm_head.weight" in message


def test_fused_source_shapes_follow_the_row_budget() -> None:
    config = _nexus_config()
    query = config.num_attention_heads * config.head_dimension
    kv = config.kv_dimension
    assert loading_module._nexus_source_shape((3, 5), 1, config) == ((3, 5),)
    assert loading_module._nexus_source_shape((query + 2 * kv,), 3, config) == (
        (query,),
        (kv,),
        (kv,),
    )
    assert loading_module._nexus_source_shape((query + 2 * kv, 7), 3, config) == (
        (query, 7),
        (kv, 7),
        (kv, 7),
    )
    assert loading_module._nexus_source_shape((1, 7), 3, config) == ((0, 0), (0, 0), (0, 0))


def test_a_checkpoint_replaced_while_opening_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    _write_nexus_file(checkpoint, config)
    tensors = _write_nexus_file(replacement, config)
    tensors["model.marker"] = torch.zeros(4096, dtype=torch.bfloat16)
    from safetensors.torch import save_file

    save_file(tensors, str(replacement), metadata={"format": "pt"})

    original_open = loading_module._open_hf_safetensors

    def _open_then_replace(path: Path) -> Any:
        handle = original_open(path)
        replacement.replace(checkpoint)
        return handle

    monkeypatch.setattr(loading_module, "_open_hf_safetensors", _open_then_replace)
    model = nexusForCausalLM(config)
    with pytest.raises(RuntimeError, match="checkpoint changed while opening"):
        loading_module.inspect_hf_nexus_moe_safetensors(model, checkpoint)


def test_a_tied_model_accepts_a_checkpoint_that_also_stores_the_head(tmp_path: Path) -> None:
    untied = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    from test_checkpoint import _write_nexus_safetensors

    _, expected = _write_nexus_safetensors(checkpoint, untied)
    model = nexusForCausalLM(replace(untied, tie_embeddings=True))
    inspection = loading_module.inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert "lm_head.weight" in inspection.expected_source_keys
    assert inspection.is_compatible
    loading_module.load_hf_nexus_moe_safetensors(model, checkpoint)
    state = model.state_dict()
    for key, value in expected.items():
        if key == "lm_head.weight":
            continue
        torch.testing.assert_close(state[key], value.to(dtype=state[key].dtype))


def test_a_shape_mismatch_is_reported_before_any_weight_moves(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors = _write_nexus_file(checkpoint, config)
    wrong = "model.layers.0.self_attn.q_proj.weight"
    tensors[wrong] = torch.zeros(3, 3, dtype=torch.bfloat16)
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})

    model = nexusForCausalLM(config)
    before = _qkv(model).detach().clone()
    inspection = loading_module.inspect_hf_nexus_moe_safetensors(model, checkpoint)
    assert not inspection.is_compatible
    assert set(inspection.shape_mismatches) == {wrong}
    expected = (config.num_attention_heads * config.head_dimension, config.hidden_size)
    assert inspection.shape_mismatches[wrong] == ((3, 3), expected)

    with pytest.raises(
        ValueError, match=re.escape("shape mismatch for model.layers.0.self_attn.q_proj")
    ):
        loading_module.load_hf_nexus_moe_safetensors(model, checkpoint)
    torch.testing.assert_close(_qkv(model), before)


def test_assigning_to_something_that_is_not_a_parameter_is_refused() -> None:
    model = nn.Module()
    model.block = nn.Module()
    model.block.register_buffer("scale", torch.zeros(2))
    with pytest.raises(TypeError, match="not a model parameter"):
        loading_module._assign_model_parameter(model, "block.scale", torch.ones(2))


def test_a_meta_model_cannot_be_left_partially_uninitialized(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors = _write_nexus_file(checkpoint, config)
    tensors.pop("model.layers.1.mlp.experts.1.up_proj.weight")
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})

    with torch.device("meta"):
        model = nexusForCausalLM(config)
    with pytest.raises(ValueError, match="cannot leave uninitialized meta parameters"):
        loading_module.load_hf_nexus_moe_safetensors(model, checkpoint, strict=False)


def test_a_meta_target_device_falls_back_to_cpu(tmp_path: Path) -> None:
    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    _write_nexus_file(checkpoint, config)
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    result = loading_module.load_hf_nexus_moe_safetensors(model, checkpoint, map_location="meta")
    assert result.target_device == torch.device("cpu")
    assert next(model.parameters()).device.type == "cpu"


def test_a_partial_load_reports_the_targets_it_skipped(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    config = _nexus_config()
    checkpoint = tmp_path / "model.safetensors"
    tensors = _write_nexus_file(checkpoint, config)
    missing = "model.layers.1.mlp.experts.1.up_proj.weight"
    target = "transformer.layers.1.mlp.experts.1.up_proj.weight"
    reference = tensors["model.embed_tokens.weight"].to(dtype=torch.float32)
    tensors.pop(missing)
    save_file(tensors, str(checkpoint), metadata={"format": "pt"})

    model = nexusForCausalLM(config)
    untouched = model.get_parameter(target).detach().clone()
    result = loading_module.load_hf_nexus_moe_safetensors(model, checkpoint, strict=False)
    assert target not in result.loaded_target_keys
    assert len(result.loaded_target_keys) == len(model.state_dict()) - 1
    torch.testing.assert_close(model.get_parameter(target), untouched)
    torch.testing.assert_close(model.get_parameter("embed_tokens.weight"), reference)


def _tool_config(**inference: Any) -> nexusConfig:
    return nexusConfig(
        model=ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=4,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
        ),
        inference=InferenceConfig(**inference),
    )


def test_cuda_metrics_are_reported_when_a_device_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"gpu-{index}")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index: 1024)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index: 2048)
    record = profile_forward(nn.Linear(4, 4), torch.ones(1, 4), repeats=1, warmup=0)
    assert record.metrics["available"] is True
    assert record.metrics["device_count"] == 2
    assert record.metrics["device_name"] == "gpu-0"
    assert record.metrics["memory_allocated_bytes"] == 1024
    assert record.metrics["memory_reserved_bytes"] == 2048


def test_accelerator_timing_is_bracketed_by_a_device_synchronization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CudaInput:
        def __init__(self) -> None:
            self.device = torch.device("cuda")

        def dim(self) -> int:
            return 2

        def size(self, index: int) -> int:
            return (2, 4)[index]

        def numel(self) -> int:
            return 8

    class _Ignoring(nn.Module):
        def forward(self, input_ids: Any) -> Any:
            return None

    seen: list[Any] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: seen.append(device))
    record = profile_forward(_Ignoring(), cast(Any, _CudaInput()), repeats=1, warmup=1)
    assert seen == [torch.device("cuda"), torch.device("cuda")]
    assert record.metrics["batch_size"] == 2
    assert record.metrics["sequence_length"] == 4
    assert record.metrics["tokens_per_second"] > 0.0


def test_profile_reports_a_checkpoint_that_exists_and_refuses_a_file_artifact(
    tmp_path: Path,
) -> None:
    config = _tool_config()
    checkpoint = tmp_path / "run"
    checkpoint.mkdir()
    artifact = run_profile_cli(config, checkpoint=str(checkpoint), output_dir=tmp_path / "out")
    ready = [record for record in artifact["records"] if record["name"] == "checkpoint"]
    assert ready[0]["status"] == "READY"
    assert ready[0]["metrics"]["path"] == str(checkpoint.resolve())

    blocker = tmp_path / "profile.json"
    blocker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="profile artifact path is not a directory"):
        run_profile_cli(config, output_dir=blocker)


def test_benchmark_environment_lists_the_cuda_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"gpu-{index}")
    artifact = run_benchmark_cli(_tool_config(), checkpoint=None, output_dir=tmp_path / "bench")
    environment = artifact["records"][0]["environment"]
    assert environment["cuda_available"] is True
    assert environment["cuda_version"] == torch.version.cuda
    assert environment["cuda_devices"] == ["gpu-0", "gpu-1"]


def test_a_failed_forward_latency_measurement_is_reported_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("no kernel for this shape")

    monkeypatch.setattr(benchmark_module, "profile_forward", _fail)
    artifact = run_benchmark_cli(
        _tool_config(),
        checkpoint=None,
        output_dir=tmp_path / "bench",
        model=nn.Linear(4, 4),
        input_ids=torch.ones(1, 4),
    )
    latency = [record for record in artifact["records"] if record["name"] == "forward_latency"]
    assert latency[0]["status"] == "BENCHMARKED"
    assert latency[0]["metrics"] == {"reason": "no kernel for this shape"}
    assert not benchmark_module.has_benchmarked_records(artifact)


def test_memory_report_refuses_an_unknown_weight_dtype() -> None:
    config = _tool_config(quantization="none")
    object.__setattr__(config.inference, "default_dtype", "fp8")
    with pytest.raises(ValueError, match="unsupported inference default_dtype: fp8"):
        weight_bytes_per_parameter(config)
    quantized = _tool_config(quantization="int4")
    object.__setattr__(quantized.inference, "default_dtype", "fp8")
    assert weight_bytes_per_parameter(quantized) == (0.5, "int4 weight quantization")


def test_memory_report_refuses_a_file_as_its_artifact_directory(tmp_path: Path) -> None:
    blocker = tmp_path / "memory_report.json"
    blocker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="memory report artifact path is not a directory"):
        run_memory_report_cli(_tool_config(), output_dir=blocker)


def test_module_hooks_sort_and_truncate_the_timings() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4))
    inputs = torch.ones(1, 4)

    with profile_module_hooks(model, limit=2) as timings:
        model(inputs)
    assert len(timings) == 2
    assert list(timings) == sorted(timings, key=timings.get, reverse=True)
    assert all(value >= 0.0 for value in timings.values())

    with profile_module_hooks(model, limit=None) as every:
        model(inputs)
    assert len(every) == 3
    assert set(every) >= set(timings)


def test_build_model_builds_the_decoder_stack() -> None:
    assert isinstance(cli_commands._build_model(_tiny_model_config()), nexusForCausalLM)


def test_an_evaluation_manifest_must_be_a_json_object(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(["language"]), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        cli_commands._load_dataset_manifest(str(path))


def _captured_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, tokenizer: str | None
) -> dict[str, Any]:
    import training.trainer.trainer as trainer

    captured: dict[str, Any] = {}

    def fake_train_from_config(_config: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return trainer.TrainingResult(global_step=1, tokens_seen=0, loss=0.0, elapsed_seconds=0.0)

    monkeypatch.setattr(cli, "_load_config", lambda _path: _train_config(tmp_path))
    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)
    assert (
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[str(dataset)],
                tokenizer=tokenizer,
                output=None,
                resume=False,
                architecture="nexus",
            )
        )
        == 0
    )
    return captured


def _train_config(tmp_path: Path) -> nexusConfig:
    return nexusConfig(model=_tiny_model_config(), training=_training_config(tmp_path, max_steps=1))


def _word_tokenizer() -> SimpleTokenizer:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=32))
    tokenizer.train_from_iterator(["hello world", "alpha beta", "gamma delta"])
    return tokenizer


def test_a_json_object_record_is_tokenized_from_its_text_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = _word_tokenizer()
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    dataset = tmp_path / "one.json"
    dataset.write_text(json.dumps({"content": "hello world"}), encoding="utf-8")

    captured = _captured_train(tmp_path, monkeypatch, str(dataset), "tokenizer")
    packed = list(captured["dataset"])
    encoded = tokenizer.encode("hello world", add_special_tokens=False)
    assert packed[0].input_ids[: len(encoded)] == encoded
    assert len(packed[0].input_ids) == _training_config(tmp_path).sequence_length


def test_a_json_list_record_is_tokenized_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = _word_tokenizer()
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    dataset = tmp_path / "many.json"
    dataset.write_text(json.dumps(["alpha beta", "gamma delta"]), encoding="utf-8")

    captured = _captured_train(tmp_path, monkeypatch, str(dataset), "tokenizer")
    packed = list(captured["dataset"])
    encoded = tokenizer.encode("alpha beta", add_special_tokens=False) + tokenizer.encode(
        "gamma delta", add_special_tokens=False
    )
    assert packed[0].input_ids[: len(encoded)] == encoded


def test_a_text_dataset_without_a_tokenizer_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import training.trainer.trainer as trainer

    dataset = tmp_path / "text.json"
    dataset.write_text(json.dumps({"text": "hello world"}), encoding="utf-8")
    monkeypatch.setattr(cli, "_load_config", lambda _path: _train_config(tmp_path))
    monkeypatch.setattr(
        trainer, "train_from_config", lambda *a, **k: pytest.fail("training must not start")
    )
    with pytest.raises(ValueError, match="a tokenizer is required for text dataset"):
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[str(dataset)],
                tokenizer=None,
                output=None,
                resume=False,
                architecture="nexus",
            )
        )


def test_benchmark_reports_success_once_a_record_was_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(_TRAIN_YAML, encoding="utf-8")
    measured = {"records": [{"name": "forward_latency", "status": "BENCHMARKED"}]}
    monkeypatch.setattr(benchmark_module, "run_benchmark_cli", lambda _config, **_kwargs: measured)
    output = tmp_path / "benchmark.json"
    code = cli.main(["benchmark", "--config", str(config_path), "--output", str(output)])
    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8")) == measured


def test_profile_reports_success_once_a_record_was_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(_TRAIN_YAML, encoding="utf-8")
    measured = {"records": [{"name": "forward_latency", "status": "BENCHMARKED"}]}
    monkeypatch.setattr(profile_module, "run_profile_cli", lambda _config, **_kwargs: measured)
    output = tmp_path / "profile.json"
    code = cli.main(["profile", "--config", str(config_path), "--output", str(output)])
    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8")) == measured


def test_convert_writes_the_requested_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(_TRAIN_YAML, encoding="utf-8")
    checkpoint = save_checkpoint(
        nexusForCausalLM(_tiny_model_config()), checkpoint_dir=tmp_path, step=1
    )
    output = tmp_path / "converted.safetensors"
    code = cli.main(
        [
            "convert",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert output.exists()
    assert json.loads(capsys.readouterr().out) == {
        "format": "safetensors",
        "path": str(output),
    }


def test_convert_refuses_a_checkpoint_that_is_not_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(_TRAIN_YAML, encoding="utf-8")
    code = cli.main(
        [
            "convert",
            "--config",
            str(config_path),
            "--checkpoint",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "out.safetensors"),
        ]
    )
    assert code == 1
    assert "checkpoint not found" in capsys.readouterr().err


def test_serve_rejects_a_port_outside_the_valid_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--port must be between 1 and 65535"):
        cli._serve(
            Namespace(
                host="127.0.0.1",
                port=0,
                config="cfg.yaml",
                checkpoint=str(tmp_path),
                tokenizer=None,
                device=None,
                api_key=None,
                max_prompt_tokens=None,
                max_body_bytes=None,
                max_output_tokens=None,
                max_queue_size=None,
            )
        )
    with pytest.raises(ValueError, match="got 70000"):
        cli._serve(
            Namespace(
                host="127.0.0.1",
                port=70000,
                config="cfg.yaml",
                checkpoint=str(tmp_path),
                tokenizer=None,
                device=None,
                api_key=None,
                max_prompt_tokens=None,
                max_body_bytes=None,
                max_output_tokens=None,
                max_queue_size=None,
            )
        )


def test_chat_requires_an_existing_model_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model directory does not exist"):
        cli._chat(
            Namespace(
                model=str(tmp_path / "missing"),
                prompt="hi",
                max_new_tokens=4,
                temperature=0.0,
                device=None,
                dtype="bfloat16",
                raw=False,
            )
        )


def _chat_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "hf-model"
    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps(_tiny_model_config().to_dict()), encoding="utf-8"
    )
    return directory


class _RecordingTokenizer:
    r"""Records exactly the text the command hands to the tokenizer."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        self.encoded.append(text)
        return [1, 2, 3]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(int(value)) for value in ids)


def test_chat_wraps_the_prompt_and_prints_only_the_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import inference.engine.engine as engine_module

    directory = _chat_directory(tmp_path)
    tokenizer = _RecordingTokenizer()
    seen: dict[str, Any] = {}

    class _Engine:
        def __init__(self, model_config: Any, inference_config: Any, **kwargs: Any) -> None:
            seen["config"] = model_config
            seen["inference"] = inference_config
            seen.update(kwargs)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            seen["prompt"] = input_ids
            seen["generate"] = kwargs
            return torch.cat([input_ids, torch.tensor([[5, 6]])], dim=1)

    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    monkeypatch.setattr(engine_module, "InferenceEngine", _Engine)
    code = cli.main(
        [
            "chat",
            "--model",
            str(directory),
            "--prompt",
            "hello world",
            "--max-new-tokens",
            "2",
            "--temperature",
            "0.0",
        ]
    )
    assert code == 0
    assert seen["prompt"].tolist() == [[1, 2, 3]]
    assert capsys.readouterr().out.strip() == "5 6"
    assert tokenizer.encoded[0].startswith("<|im_start|>system")
    assert "hello world" in tokenizer.encoded[0]
    assert tokenizer.encoded[0].endswith("<|im_start|>assistant\n")
    assert seen["generate"] == {"max_new_tokens": 2, "temperature": 0.0}
    assert seen["inference"].block_size == 8
    assert seen["checkpoint"] == str(directory)


def test_chat_raw_prompt_is_sent_unwrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inference.engine.engine as engine_module

    directory = _chat_directory(tmp_path)
    tokenizer = _RecordingTokenizer()

    class _Engine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            del kwargs
            return torch.cat([input_ids, torch.tensor([[5]])], dim=1)

    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    monkeypatch.setattr(engine_module, "InferenceEngine", _Engine)
    assert (
        cli.main(
            [
                "chat",
                "--model",
                str(directory),
                "--prompt",
                "hello world",
                "--raw",
                "--max-new-tokens",
                "1",
            ]
        )
        == 0
    )
    assert tokenizer.encoded == ["hello world"]


def test_the_train_command_passes_the_run_parameters_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A run's knobs are parameters, not edits to the config file.

    A fine-tuning phase must run its own peak, on its own number of steps, with its
    own floor and warmup. Editing the YAML per phase means the file no longer says
    what the run is, and the checkpoint written then records a schedule that drifts
    from the one the run is about to use.

    """

    import training.trainer.trainer as trainer

    captured: dict[str, Any] = {}

    def fake_train_from_config(config: object, **kwargs: object) -> object:
        captured["config"] = config
        captured.update(kwargs)
        return trainer.TrainingResult(global_step=1, tokens_seen=0, loss=0.0, elapsed_seconds=0.0)

    tokenizer = _word_tokenizer()
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: tokenizer)
    monkeypatch.setattr(cli, "_load_config", lambda _path: _train_config(tmp_path))
    monkeypatch.setattr(trainer, "train_from_config", fake_train_from_config)
    dataset = tmp_path / "one.json"
    dataset.write_text(json.dumps({"content": "hello world"}), encoding="utf-8")

    assert (
        cli._train(
            Namespace(
                config="cfg.yaml",
                dataset=[str(dataset)],
                tokenizer="tokenizer",
                output=None,
                resume=True,
                reset_step=True,
                max_steps=2000,
                learning_rate=3e-4,
                warmup_steps=200,
                min_lr_ratio=0.03,
                clip_grad_norm=0.0,
                mixed_precision="bf16",
                num_workers=3,
                seed=7,
            )
        )
        == 0
    )
    config = captured["config"]
    assert config.training.max_steps == 2000
    assert config.training.learning_rate == pytest.approx(3e-4)
    assert config.training.warmup_steps == 200
    assert config.training.min_lr_ratio == pytest.approx(0.03)
    assert config.training.clip_grad_norm == 0.0
    assert config.training.mixed_precision == "bf16"
    assert config.training.num_workers == 3
    assert config.training.seed == 7
    assert captured["reset_step"] is True
    assert captured["resume"] is True


def test_the_module_entry_point_exits_with_the_command_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(_TRAIN_YAML, encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nexus",
            "convert",
            "--config",
            str(config_path),
            "--checkpoint",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "out.safetensors"),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("llm.cli", run_name="__main__")
    assert excinfo.value.code == 1


def test_the_cuda_generator_state_is_stored_when_an_accelerator_is_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A checkpoint written on a multi-GPU machine carries every CUDA generator.

    Here there is no accelerator, so this branch is reached by making
    ``torch.cuda`` report that one exists. Writing only the CPU generators would
    restore the model on a machine with dropout and routing that consumed a
    different random CUDA stream, and the run would silently diverge from the
    run it was resumed from.

    """

    streams = [torch.full((8,), index, dtype=torch.uint8) for index in (1, 2)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: list(streams))
    state = _trainer(tmp_path)._training_state()
    assert state["cuda_rng_state_all"] == streams
    assert torch.equal(state["torch_rng_state"], torch.get_rng_state())


def test_the_cuda_generator_state_is_restored_only_when_the_device_count_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Restoring CUDA RNG state must match the machine; otherwise skip it.

    Loading a state list of the wrong length would leave the generators on the
    machine they were originally used on, so the mismatch is deliberately left
    alone.

    """

    restored: list[list[torch.Tensor]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "set_rng_state_all", lambda states: restored.append(list(states))
    )
    trainer = _trainer(tmp_path)
    streams = [torch.full((8,), index, dtype=torch.uint8) for index in (1, 2)]

    trainer._restore_training_state({"cuda_rng_state_all": streams})
    assert len(restored) == 1
    assert len(restored[0]) == 2
    assert all(state.dtype == torch.uint8 for state in restored[0])

    restored.clear()
    trainer._restore_training_state({"cuda_rng_state_all": streams[:1]})
    trainer._restore_training_state({"cuda_rng_state_all": "not-a-list"})
    assert restored == []
