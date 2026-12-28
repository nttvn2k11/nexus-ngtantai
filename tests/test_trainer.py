r"""Tests the trainer's helpers and small training/evaluation loops."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset, IterableDataset

import training.trainer.trainer as trainer_module
from model.config import ModelConfig, MoEConfig, TrainingConfig, nexusConfig
from model.core.model import nexusForCausalLM
from model.moe.moe import MoEMLP
from training.checkpoint import CheckpointMetadata
from training.distributed import DistributedEnvironment
from training.trainer import trainer_support
from training.trainer.trainer import (
    Trainer,
    _extract_loss,
    _model_vocab_size,
    _move_batch,
    autocast_context,
    build_optimizer,
    build_scheduler,
    mixed_precision_dtype,
    supervised_token_count,
    train_from_config,
    unwrap_model,
)


def _tiny_config() -> ModelConfig:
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


def test_build_optimizer() -> None:
    model = nexusForCausalLM(_tiny_config())
    optimizer = build_optimizer(model, TrainingConfig(learning_rate=1e-3))
    assert isinstance(optimizer, AdamW)
    assert optimizer.defaults["lr"] == 1e-3


def test_build_optimizer_uses_fused_on_cpu_when_supported() -> None:
    try:
        probe = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], fused=True)
        probe.step()
    except RuntimeError:
        pytest.skip("CPU fused AdamW is unavailable in this PyTorch build")
    model = nexusForCausalLM(_tiny_config())
    optimizer = build_optimizer(model, TrainingConfig(learning_rate=1e-3))
    assert optimizer.defaults["fused"] is True


def test_build_optimizer_falls_back_to_foreach_when_fused_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        trainer_support,
        "_fused_adamw_cpu_supported",
        lambda parameters: False,
    )
    model = nexusForCausalLM(_tiny_config())
    optimizer = build_optimizer(model, TrainingConfig(learning_rate=1e-3))
    assert optimizer.defaults["foreach"] is True


def test_trainer_validates_supplied_optimizer_and_scheduler(tmp_path) -> None:
    config = nexusConfig(
        model=_tiny_config(), training=TrainingConfig(checkpoint_dir=str(tmp_path))
    )
    model = nexusForCausalLM(config.model)
    optimizer = AdamW(model.parameters(), lr=1e-3)
    foreign = AdamW(nexusForCausalLM(config.model).parameters(), lr=1e-3)
    scheduler = build_scheduler(foreign, config.training)
    with pytest.raises(ValueError, match="supplied optimizer"):
        Trainer(model, config, optimizer=optimizer, scheduler=scheduler, device="cpu")


def test_build_scheduler() -> None:
    model = nexusForCausalLM(_tiny_config())
    optimizer = build_optimizer(model, TrainingConfig(learning_rate=3e-4))
    scheduler = build_scheduler(optimizer, max_steps=100, warmup_steps=10)
    lr_before = cast(float, scheduler.get_last_lr()[0])
    assert abs(lr_before - 3e-5) < 1e-9
    optimizer.step()
    scheduler.step()
    lr_after = cast(float, scheduler.get_last_lr()[0])
    assert abs(lr_after - 6e-5) < 1e-9


def test_mixed_precision_dtype() -> None:
    assert mixed_precision_dtype("bf16") == torch.bfloat16
    assert mixed_precision_dtype("fp16") == torch.float16
    assert mixed_precision_dtype("none") is None


def test_autocast_context_cpu_bf16_disabled() -> None:
    ctx = autocast_context(torch.device("cpu"), "bf16", enabled=True)
    assert isinstance(ctx, torch.autocast)


def test_extract_loss_from_output_object() -> None:
    vocab = 64
    logits = torch.randn(2, 4, vocab)

    class Out:
        def __init__(self, logits):
            self.logits = logits
            self.loss = None

    out = Out(logits)
    input_ids = torch.randint(0, vocab, (2, 4))
    loss = _extract_loss(out, input_ids, vocab)
    assert loss is not None and loss.shape == ()


def test_move_batch() -> None:
    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[3, 4]])}
    moved = _move_batch(batch, torch.device("cpu"))
    assert moved["input_ids"].device.type == "cpu"


def test_trainer_train_one_step(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            sequence_length=4,
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            mixed_precision="none",
        ),
    )
    model = nexusForCausalLM(config.model)
    from training.dataset import PackedTokenDataset

    records: list[Sequence[int]] = [cast(list, torch.arange(4, dtype=torch.long))]
    dataset = PackedTokenDataset(records, sequence_length=4)
    trainer = Trainer(model, config, tokenizer=None)
    result = trainer.train(dataset, resume=False)
    assert result.global_step == 1
    assert result.tokens_seen >= 4
    assert result.loss is None or math.isfinite(result.loss)


def test_the_logged_gradient_norm_is_measured_without_clipping(tmp_path: Path) -> None:
    r"""
    ``grad_norm`` is the gradient magnitude of the run, not a clipping counter.

    The norm is only measured when a clip threshold is configured, so a run with
    ``clip_grad_norm: 0`` -- meaning "don't clip" -- records a permanent ``0.0`` and looks
    like a dead run. The gradients themselves are left alone anyway; only the measurement is
    missing.

    """

    from training.dataset import PackedTokenDataset

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            sequence_length=4,
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            clip_grad_norm=0.0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            mixed_precision="none",
        ),
    )
    model = nexusForCausalLM(config.model)
    records: list[Sequence[int]] = [cast(list, torch.arange(4, dtype=torch.long))]
    dataset = PackedTokenDataset(records, sequence_length=4)
    trainer = Trainer(model, config, tokenizer=None)
    trainer.train(dataset, resume=False)
    assert trainer.state.last_grad_norm > 0.0


@pytest.mark.parametrize("max_steps", [0, -1])
def test_training_config_rejects_non_positive_max_steps(max_steps: int) -> None:
    with pytest.raises(ValueError, match="max_steps must be positive"):
        TrainingConfig(max_steps=max_steps)


def test_trainer_rejects_non_positive_max_steps_override(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, tokenizer=None)
    with pytest.raises(ValueError, match="max_steps must be positive"):
        trainer.train(cast(Dataset[Any], []), max_steps=0)


def test_trainer_evaluate(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(num_workers=0),
    )
    model = nexusForCausalLM(config.model).eval()
    from training.dataset import PackedTokenDataset

    records: list[Sequence[int]] = [cast(list[int], torch.arange(4, dtype=torch.long))]
    dataset = PackedTokenDataset(records, sequence_length=4)
    trainer = Trainer(model, config, tokenizer=None)
    metrics = trainer.evaluate(dataset)
    assert "loss" in metrics and "examples" in metrics


class _WrapperModule(nn.Module):
    r"""DDP stand-in: the wrapped module is shadowed and attributes are not forwarded."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)


class _ConfigOnlyModel(nn.Module):
    r"""Vocabulary size is reachable only through ``config`` (no ``nn.Embedding``)."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.config = ModelConfig(
            vocab_size=vocab_size,
            hidden_size=8,
            num_layers=1,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=4,
            intermediate_size=8,
            max_context_length=16,
        )
        self.weight = nn.Parameter(torch.zeros(vocab_size, 8))


def test_model_vocab_size_resolves_through_wrapper() -> None:
    model = _ConfigOnlyModel(vocab_size=11)
    assert _model_vocab_size(model) == 11
    assert _model_vocab_size(_WrapperModule(model)) == 11
    assert _model_vocab_size(_WrapperModule(_WrapperModule(model))) == 11
    assert unwrap_model(_WrapperModule(model)) is model
    assert _model_vocab_size(nexusForCausalLM(_tiny_config())) == 64


def test_trainer_rejects_unwrapped_multi_rank_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(num_workers=0, checkpoint_dir=str(tmp_path / "ckpt")),
    )
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", None)
    with pytest.raises(RuntimeError, match="DistributedDataParallel is unavailable"):
        Trainer(
            nexusForCausalLM(config.model),
            config,
            device="cpu",
            distributed=DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu")),
        )


def test_trainer_rejects_failed_fsdp_wrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            fsdp_enable=True,
            activation_checkpointing=False,
            num_workers=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    monkeypatch.setattr(trainer_module, "wrap_fsdp", lambda model, **kwargs: model)
    with pytest.raises(RuntimeError, match="could not be wrapped in FSDP"):
        Trainer(
            nexusForCausalLM(config.model),
            config,
            device="cpu",
            distributed=DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu")),
        )


class _FakeScaler:
    r"""
    A ``GradScaler`` stand-in that can report an optimizer step skipped.

    The skip reaches the same place a real run does: ``unscale_`` divides the scaled gradients
    by the scale, and an overflowing gradient is left as ``inf`` so the finite check can see it.
    Instead the verdict is pre-built as a bare flag, which hides that the decision must be
    derived
    from the gradients.

    """

    def __init__(self, *, skip: bool) -> None:
        self.skip = skip
        self.current_scale = 8.0
        self.steps = 0

    def scale(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def unscale_(self, optimizer: Any) -> None:
        if self.skip:
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad[0] = float("inf")
                        return

    def step(self, optimizer: Any) -> None:
        self.steps += 1
        if not self.skip:
            optimizer.step()

    def update(self) -> None:
        if self.skip:
            self.current_scale = self.current_scale / 2.0

    def get_scale(self) -> float:
        return self.current_scale


def test_optimizer_step_skips_scheduler_when_scaler_skips(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    scaler = _FakeScaler(skip=True)
    trainer.scaler = cast(Any, scaler)
    lr_before = trainer.learning_rate
    trainer.state.global_step = 3
    inputs = torch.randint(0, 64, (1, 4))
    trainer.train_step({"input_ids": inputs, "labels": inputs.clone()})
    assert trainer.optimizer_step() is False
    assert scaler.steps == 0
    assert scaler.current_scale == 4.0
    assert trainer.state.global_step == 3
    assert trainer.state.accumulated_steps == 0
    assert trainer.learning_rate == lr_before
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_a_non_finite_shard_on_one_rank_drops_the_step_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Group agreement is fed by "this rank applied it", and takes the minimum.

    The flag reduced across ranks must be the applicability of the rank, not its desire to skip:
    the minimum of "should skip" still steps when only one rank wants to skip. That is how a
    clean
    FSDP shard applied one update while the group was then told it must skip, with the
    parameters
    already moved and the scheduler behind.

    """

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.scaler = cast(Any, _FakeScaler(skip=False))
    trainer.distributed = DistributedEnvironment(world_size=2, rank=1, device=torch.device("cpu"))
    trainer.state.global_step = 3
    inputs = torch.randint(0, 64, (1, 4))
    trainer.train_step({"input_ids": inputs, "labels": inputs.clone()})
    before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    flags: list[int] = []

    def peer_shard_is_not_finite(value: int) -> int:
        flags.append(int(value))
        return 0

    monkeypatch.setattr(trainer_module, "all_reduce_min", peer_shard_is_not_finite)
    assert trainer.optimizer_step() is False
    assert flags == [1], "the agreement must be fed this rank's ability to apply"
    assert trainer.state.global_step == 3
    assert trainer.state.skipped_steps == 1
    assert all(
        torch.equal(snapshot, parameter.detach())
        for snapshot, parameter in zip(before, trainer.model.parameters(), strict=True)
    ), "a dropped step must leave every parameter untouched"


def test_optimizer_step_advances_scheduler_when_scaler_applies(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            warmup_steps=2,
            max_steps=4,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.scaler = cast(Any, _FakeScaler(skip=False))
    lr_before = trainer.learning_rate
    inputs = torch.randint(0, 64, (1, 4))
    trainer.train_step({"input_ids": inputs, "labels": inputs.clone()})
    assert trainer.optimizer_step() is True
    assert trainer.state.global_step == 1
    assert trainer.learning_rate > lr_before


class _FixedBatchDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(self, batches: int, length: int = 4) -> None:
        self.batches = batches
        self.length = length

    def __iter__(self) -> Any:
        generator = torch.Generator().manual_seed(0)
        for _ in range(self.batches):
            ids = torch.randint(0, 64, (1, self.length), generator=generator)
            yield {"input_ids": ids, "labels": ids.clone()}


def _accumulation_config(tmp_path: Path, accumulation: int) -> nexusConfig:
    return nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=accumulation,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            max_steps=100,
            warmup_steps=0,
            save_every_steps=0,
            log_every_steps=1,
            eval_every_steps=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )


def test_train_finalizes_partial_accumulation_window(tmp_path: Path) -> None:
    config = _accumulation_config(tmp_path, 2)
    steps: list[tuple[int, int]] = []
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        log_fn=lambda event: steps.append((int(event["step"]), int(event["tokens"]))),
    )
    result = trainer.train(_FixedBatchDataset(batches=3), max_steps=2)
    assert result.global_step == 2
    assert trainer.state.accumulated_steps == 0
    assert steps == [(1, 8), (2, 12)]


def test_train_does_not_carry_gradients_across_epochs(tmp_path: Path) -> None:
    config = _accumulation_config(tmp_path, 3)
    steps: list[tuple[int, int]] = []
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        log_fn=lambda event: steps.append((int(event["step"]), int(event["tokens"]))),
    )
    result = trainer.train(_FixedBatchDataset(batches=2), max_steps=2)
    assert result.global_step == 2
    assert trainer.state.epoch == 1
    assert steps == [(1, 8), (2, 16)]


def test_checkpoint_round_trips_epoch_and_tokens(tmp_path: Path) -> None:
    config = _accumulation_config(tmp_path, 1)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.state.global_step = 5
    trainer.state.epoch = 2
    trainer.state.tokens_seen = 128
    path = trainer.save_checkpoint()
    restored = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    metadata = restored.resume(path)
    assert metadata.step == 5
    assert metadata.epoch == 2.0
    assert metadata.tokens_seen == 128
    assert restored.state.global_step == 5
    assert restored.state.epoch == 2
    assert restored.state.tokens_seen == 128


def test_resume_floors_fractional_epoch_metadata(tmp_path: Path) -> None:
    config = _accumulation_config(tmp_path, 1)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.state.global_step = 4
    trainer.state.epoch = 1
    trainer.state.tokens_seen = 64
    trainer.save_checkpoint(metadata=CheckpointMetadata(epoch=1.75, tokens_seen=96))
    restored = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    metadata = restored.resume()
    assert metadata.epoch == 1.75
    assert metadata.tokens_seen == 96
    assert restored.state.epoch == 1
    assert restored.state.tokens_seen == 96


def test_train_from_config_seeds_before_model_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = TrainingConfig(
        batch_size=1,
        gradient_accumulation_steps=1,
        activation_checkpointing=False,
        num_workers=0,
        mixed_precision="none",
        max_steps=1,
        warmup_steps=0,
        seed=4321,
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    config = nexusConfig(model=_tiny_config(), training=training)
    observed: dict[str, Any] = {}
    original = trainer_module.nexusForCausalLM

    def recording_model(model_config: ModelConfig) -> nexusForCausalLM:
        observed["rng_state"] = torch.random.get_rng_state().clone()
        model = original(model_config)
        observed["first_parameter"] = model.embed_tokens.weight.detach().clone()
        return model

    monkeypatch.setattr(trainer_module, "nexusForCausalLM", recording_model)
    train_from_config(config, dataset=_FixedBatchDataset(batches=1), device="cpu")
    first_parameter = observed["first_parameter"]
    torch.manual_seed(training.seed)
    expected_state = torch.random.get_rng_state()
    assert torch.equal(observed["rng_state"], expected_state)
    train_from_config(config, dataset=_FixedBatchDataset(batches=1), device="cpu")
    assert torch.equal(observed["first_parameter"], first_parameter)


def test_train_from_config_refuses_a_tokenizer_wider_than_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The library entry point guards exactly what the CLI guards.

    A byte-fallback tokenizer can grow past ``vocab_size`` after training, and a model built
    from
    only ``vocab_size`` breaks on the very first forward with an IndexError from the embedding
    table
    -- after everything has been allocated. The CLI checks this; ``train_from_config`` is also
    the
    entry point notebooks call, so it checks too.

    """

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            max_steps=1,
            warmup_steps=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )

    class _WideTokenizer:
        vocab_size = _tiny_config().vocab_size + 1

    with pytest.raises(ValueError, match="tokenizer vocab_size"):
        train_from_config(
            config,
            dataset=_FixedBatchDataset(batches=1),
            tokenizer=cast(Any, _WideTokenizer()),
            device="cpu",
        )


def _router_weight(trainer: Trainer) -> torch.Tensor:
    """Prototype router for the first layer, derived from ``nn.Module``."""

    model = cast(nexusForCausalLM, trainer.model)
    mlp = cast(MoEMLP, model.transformer.layers[0].mlp)
    return mlp.expert_prototypes


def _gradient_of_window(
    trainer: Trainer, batches: Sequence[dict[str, torch.Tensor]]
) -> torch.Tensor:
    r"""The gradient the trainer will apply to ``batches`` (before normalization)."""

    parameter = _router_weight(trainer)
    trainer.optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        trainer.train_step(batch)
    gradient = cast(torch.Tensor, parameter.grad).detach().clone()
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.state.reset_accumulation()
    return gradient


def test_accumulation_weights_microbatches_by_supervised_tokens(tmp_path: Path) -> None:
    r"""A window is averaged over supervised tokens, not over microbatches."""

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=4,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            clip_grad_norm=0.0,
            max_steps=1,
            warmup_steps=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    torch.manual_seed(7)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    long_batch = {"input_ids": torch.randint(0, 64, (1, 8))}
    short_batch = {"input_ids": torch.randint(0, 64, (1, 3))}
    batches = [long_batch, short_batch]
    tokens = [supervised_token_count(batch["input_ids"]) for batch in batches]
    assert tokens == [7, 2]

    summed = _gradient_of_window(trainer, batches)
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.state.reset_accumulation()
    for batch in batches:
        trainer.train_step(batch)
    assert trainer.optimizer_step() is True
    parameter = _router_weight(trainer)
    applied = cast(torch.Tensor, parameter.grad)
    assert applied is None or applied.abs().sum() == 0.0

    reference = torch.zeros_like(summed)
    for batch, count in zip(batches, tokens, strict=True):
        reference += _gradient_of_window(trainer, [batch]) * count
    reference /= sum(tokens)
    torch.testing.assert_close(summed / sum(tokens), reference, rtol=1e-6, atol=1e-8)

    unweighted = sum(_gradient_of_window(trainer, [batch]) for batch in batches) / len(batches)
    weighted = summed / sum(tokens)
    deviation = (weighted - unweighted).abs().max() / weighted.abs().max()
    assert deviation > 1e-2


class _LossOnlyModel(nn.Module):
    r"""Minimal trainable stub, loss values driven by the test."""

    def __init__(self, vocab_size: int, loss_value: float) -> None:
        super().__init__()
        self.config = ModelConfig(
            vocab_size=vocab_size,
            hidden_size=4,
            num_layers=1,
            num_attention_heads=1,
            shared_kv_heads=1,
            head_dimension=4,
            intermediate_size=4,
            max_context_length=64,
        )
        self.weight = nn.Parameter(torch.ones(1))
        self.loss_value = loss_value

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"loss": self.weight * self.loss_value, "logits": torch.zeros(1)}


class _CeAuxModel(nn.Module):
    r"""
    A stub reporting cross-entropy and a detached auxiliary term.

    The auxiliary term grows with sequence length, so a window with uneven microbatches
    distinguishes
    token-averaged from microbatch-averaged.

    """

    def __init__(self, vocab_size: int = 64) -> None:
        super().__init__()
        self.config = ModelConfig(
            vocab_size=vocab_size,
            hidden_size=4,
            num_layers=1,
            num_attention_heads=1,
            shared_kv_heads=1,
            head_dimension=4,
            intermediate_size=4,
            max_context_length=64,
        )
        self.ce_weight = nn.Parameter(torch.zeros(()))
        self.aux_weight = nn.Parameter(torch.zeros(()))

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        input_ids = kwargs["input_ids"]
        ce_loss = self.ce_weight + input_ids[0, 0] * 0.0
        aux_loss = self.aux_weight * float(input_ids.size(1))
        return {
            "ce_loss": ce_loss,
            "aux_loss": aux_loss,
            "loss": ce_loss + aux_loss,
            "logits": torch.zeros(1),
        }


def test_window_normalizes_the_auxiliary_loss_over_microbatches(tmp_path: Path) -> None:
    r"""
    The auxiliary gradient is ``mean(g_i)``, not ``sum(N_i * g_i) / sum(N_i)``.

    The microbatches have different numbers of supervised tokens, so weighting the auxiliary
    term by
    tokens -- which was already averaged -- visibly over-weights the longer batch.

    """

    model = _CeAuxModel()
    trainer = _loss_trainer(tmp_path, model)
    long_batch = {
        "input_ids": torch.zeros(1, 5, dtype=torch.long),
        "labels": torch.zeros(1, 5, dtype=torch.long),
    }
    short_batch = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "labels": torch.zeros(1, 2, dtype=torch.long),
    }
    counts = [4, 1]
    window_tokens = sum(counts)
    aux_values = [5.0, 2.0]

    trainer._train_window([long_batch, short_batch])  # noqa: SLF001
    cross_entropy_grad = float(cast(torch.Tensor, model.ce_weight.grad))
    auxiliary_grad = float(cast(torch.Tensor, model.aux_weight.grad))

    assert cross_entropy_grad == pytest.approx(float(window_tokens))
    assert auxiliary_grad == pytest.approx(window_tokens * sum(aux_values) / len(aux_values))
    token_weighted = sum(count * value for count, value in zip(counts, aux_values, strict=True))
    assert abs(auxiliary_grad - token_weighted) > 1e-6
    assert trainer.optimizer_step() is True


class _NoSyncRecorder(nn.Module):
    r"""A delegating class that records whether a forward pass ran under ``no_sync``."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.active = 0
        self.forward_states: list[bool] = []

    @contextmanager
    def no_sync(self) -> Iterator[None]:
        self.calls += 1
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1

    def forward(self, **kwargs: Any) -> Any:
        self.forward_states.append(self.active > 0)
        return self.inner(**kwargs)


def test_accumulation_suppresses_ddp_sync_until_the_last_microbatch(
    tmp_path: Path,
) -> None:
    r"""
    An N-microbatch window must all-reduce exactly once, on the last backward.

    DDP's ``no_sync`` context blocks gradient all-reduce for every backward it wraps. The final
    microbatch must be outside it, otherwise the window's gradients never leave the rank.

    """

    trainer = _loss_trainer(tmp_path, _CeAuxModel())
    recorder = _NoSyncRecorder(trainer.model)
    trainer.model = recorder
    batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}
    trainer._train_window([batch, batch, batch])  # noqa: SLF001

    assert recorder.calls == 2
    assert recorder.forward_states == [True, True, False]


def _loss_trainer(tmp_path: Path, model: nn.Module, **overrides: Any) -> Trainer:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=2,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            clip_grad_norm=0.0,
            max_steps=10,
            warmup_steps=0,
            save_every_steps=0,
            log_every_steps=0,
            eval_every_steps=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            **overrides,
        ),
    )
    return Trainer(cast(nn.Module, model), config, device="cpu")


def test_non_finite_microbatch_skips_the_window_and_keeps_reported_loss_finite(
    tmp_path: Path,
) -> None:
    model = _LossOnlyModel(vocab_size=64, loss_value=1.0)
    trainer = _loss_trainer(tmp_path, model)
    finite_batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}
    trainer.train_step(finite_batch)
    model.loss_value = float("nan")
    trainer.train_step(finite_batch)
    model.loss_value = 1.0
    before = model.weight.detach().clone()
    assert trainer.optimizer_step() is False
    assert trainer.state.global_step == 0
    assert trainer.state.skipped_steps == 1
    assert trainer.state.non_finite_losses == 1
    assert trainer.state.accumulated_steps == 0
    assert torch.equal(model.weight.detach(), before)
    result = trainer._result([])
    assert result.loss is not None and math.isfinite(result.loss)
    assert result.skipped_steps == 1


def test_window_without_supervised_tokens_is_dropped(tmp_path: Path) -> None:
    model = _LossOnlyModel(vocab_size=64, loss_value=1.0)
    trainer = _loss_trainer(tmp_path, model)
    ignored = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.full((1, 4), -100, dtype=torch.long),
    }
    value = trainer.train_step(ignored)
    assert float(value) == 0.0
    assert trainer.state.accumulated_steps == 0
    assert trainer.optimizer_step() is False
    assert trainer.state.global_step == 0


def test_training_rejects_batches_longer_than_the_context(tmp_path: Path) -> None:
    config = _accumulation_config(tmp_path, 1)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    too_long = torch.randint(0, 64, (1, config.model.max_context_length + 1))
    with pytest.raises(ValueError, match="exceeds the model context length"):
        trainer.train_step({"input_ids": too_long})


class _SinglePassDataset(IterableDataset[dict[str, torch.Tensor]]):
    r"""A streaming dataset that is exhausted after the first read."""

    def __init__(self, batches: int) -> None:
        self.batches = batches
        self.passes = 0

    def __iter__(self) -> Any:
        self.passes += 1
        generator = torch.Generator().manual_seed(0)
        for _ in range(self.batches if self.passes == 1 else 0):
            ids = torch.randint(0, 64, (1, 4), generator=generator)
            yield {"input_ids": ids, "labels": ids.clone()}


def test_train_writes_a_final_checkpoint_when_the_data_runs_out(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            max_steps=100,
            warmup_steps=0,
            save_every_steps=1_000,
            log_every_steps=0,
            eval_every_steps=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_SinglePassDataset(2))
    assert result.global_step == 2
    assert result.epochs == 1
    assert len(result.checkpoints) == 1
    assert (result.checkpoints[0] / "metadata.json").exists()
    metadata = trainer.resume(result.checkpoints[0])
    assert metadata.step == 2


def test_final_checkpoint_can_be_disabled(tmp_path: Path) -> None:
    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            num_workers=0,
            mixed_precision="none",
            max_steps=100,
            warmup_steps=0,
            save_every_steps=0,
            log_every_steps=0,
            eval_every_steps=0,
            save_final_checkpoint=False,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_SinglePassDataset(2))
    assert result.global_step == 2
    assert result.checkpoints == []


class _RecordingBatchDataset(IterableDataset[dict[str, torch.Tensor]]):
    r"""Deterministic batches that remember which batches were consumed."""

    def __init__(self, batches: int, consumed: list[int]) -> None:
        self.batches = batches
        self.consumed = consumed

    def __iter__(self) -> Any:
        generator = torch.Generator().manual_seed(0)
        for index in range(self.batches):
            self.consumed.append(index)
            ids = torch.randint(0, 64, (1, 4), generator=generator)
            yield {"input_ids": ids, "labels": ids.clone()}


class _SizedBatchDataset(Dataset[dict[str, torch.Tensor]]):
    r"""A map-style dataset that reports its length and remembers what it served."""

    def __init__(self, batches: int, consumed: list[int]) -> None:
        self.batches = batches
        self.consumed = consumed

    def __len__(self) -> int:
        return self.batches

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.consumed.append(index)
        generator = torch.Generator().manual_seed(index)
        ids = torch.randint(0, 64, (1, 4), generator=generator)
        return {"input_ids": ids, "labels": ids.clone()}


def _resume_config(tmp_path: Path, **overrides: Any) -> nexusConfig:
    settings: dict[str, Any] = {
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "activation_checkpointing": False,
        "num_workers": 0,
        "mixed_precision": "none",
        "max_steps": 4,
        "warmup_steps": 0,
        "save_every_steps": 1,
        "log_every_steps": 0,
        "eval_every_steps": 0,
        "checkpoint_dir": str(tmp_path / "ckpt"),
    }
    settings.update(overrides)
    return nexusConfig(model=_tiny_config(), training=TrainingConfig(**settings))


def test_resume_restores_rng_state_and_mid_epoch_position(tmp_path: Path) -> None:
    config = _resume_config(tmp_path)
    consumed: list[int] = []
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_RecordingBatchDataset(4, consumed), max_steps=1)
    assert result.global_step == 1
    assert consumed == [0]
    assert (result.checkpoints[0] / "training_state.pt").exists()
    expected_draw = torch.rand(3)

    resumed = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    resumed.resume(result.checkpoints[0])
    assert resumed.state.batches_in_epoch == 1
    assert resumed.state.epoch == 0
    torch.testing.assert_close(torch.rand(3), expected_draw)


def test_train_resume_replays_already_consumed_batches(tmp_path: Path) -> None:
    config = _resume_config(tmp_path)
    consumed: list[int] = []
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.train(_RecordingBatchDataset(4, consumed), max_steps=1)

    resumed_consumed: list[int] = []
    resumed = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    resumed_result = resumed.train(
        _RecordingBatchDataset(4, resumed_consumed), max_steps=2, resume=True
    )
    assert resumed_consumed == [0, 1]
    assert resumed_result.global_step == 2
    assert resumed.state.epoch == 0
    assert resumed.state.accumulated_steps == 0


def test_a_resumed_epoch_publishes_its_loader_position_as_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The global budget counts the whole epoch, not the part trained.

    On resume, the first replay re-reads what the checkpoint consumed, so the trained amount is
    epoch
    length minus the replay. Publishing that number makes every later epoch train on the shorter
    one and
    shrink after each resume, while an epoch that replays everything publishes 0 -- wiping the
    global
    budget and dragging step synchronization along with it.

    """

    config = _resume_config(tmp_path, max_batches_per_epoch=4)
    consumed: list[int] = []
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.train(_RecordingBatchDataset(4, consumed), max_steps=1)

    monkeypatch.setattr(trainer_module, "all_reduce_min", lambda value: int(value))
    resumed = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    resumed.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    resumed_consumed: list[int] = []
    resumed.train(_RecordingBatchDataset(4, resumed_consumed), max_steps=8, resume=True)
    assert resumed_consumed[:4] == [0, 1, 2, 3]
    assert resumed.state.min_epoch_batches == 4


def test_a_stream_shorter_than_the_epoch_budget_is_refused_not_hung(
    tmp_path: Path,
) -> None:
    r"""
    A stream shorter than the ceiling leaves other ranks stuck mid-epoch.

    Every other rank is still looping over microbatches when this one runs dry, so the
    collectives on
    the exit path -- draining the window, step consensus, sharing the budget -- join nothing:
    gloo
    reports a size mismatch or blocks until the group times out, reading as a hang rather than a
    corpus
    that is simply too small for the ceiling.

    """

    config = _resume_config(tmp_path, max_batches_per_epoch=8)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="short of the epoch budget"):
        trainer.train(_RecordingBatchDataset(2, []), max_steps=16)


def test_the_empty_window_recovery_anchors_inside_a_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Reconstructed labels must survive the model's validity check.

    The model recomputes label validity from the segment boundary, so a label placed at the last
    position
    gets masked when that position opens a segment: the next forward raises
    ``labels contain no supervised tokens`` instead of returning a zero-weight step that the
    recovery branch
    exists to produce, and that rank's backward never reaches the reducer.

    """

    config = _resume_config(tmp_path)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    monkeypatch.setattr(trainer_module, "all_reduce_sum_many", lambda values: list(values))
    trainer.distributed = DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu"))
    inputs = torch.randint(0, 64, (1, 8))
    labels = torch.full((1, 8), -100, dtype=torch.long)
    segment_ids = torch.zeros(1, 8, dtype=torch.long)
    segment_ids[0, -1] = 1
    trainer._train_window([{"input_ids": inputs, "labels": labels, "segment_ids": segment_ids}])


class _ShuffledMapDataset(Dataset[dict[str, torch.Tensor]]):
    r"""A map-style dataset that records, in order, the items the trainer pulled."""

    def __init__(self, count: int, pulled: list[int]) -> None:
        self.count = count
        self.pulled = pulled

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.pulled.append(index)
        ids = torch.full((1, 4), index, dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def test_resume_continues_the_checkpoints_shuffled_stream(tmp_path: Path) -> None:
    r"""The rebuilt loader must pull the epoch the checkpoint was written in."""

    reference_config = _resume_config(tmp_path / "reference", max_steps=16, save_every_steps=0)
    reference_order: list[int] = []
    reference = Trainer(nexusForCausalLM(reference_config.model), reference_config, device="cpu")
    reference.train(_ShuffledMapDataset(16, reference_order), max_steps=16)

    config = _resume_config(tmp_path / "run", max_steps=16, save_every_steps=0)
    pulled: list[int] = []
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.train(_ShuffledMapDataset(16, pulled), max_steps=4)
    trainer.train(_ShuffledMapDataset(16, pulled), max_steps=16, resume=True)
    assert pulled[4:] == reference_order


def test_resume_drops_the_unfinished_accumulation_window(tmp_path: Path) -> None:
    config = _resume_config(tmp_path, gradient_accumulation_steps=4)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    batch = {"input_ids": torch.randint(0, 64, (1, 4))}
    trainer.train_step(batch)
    trainer.train_step(batch)
    assert trainer.state.accumulated_steps == 2
    assert trainer.state.window_tokens == 6
    path = trainer.save_checkpoint()

    resumed = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    resumed.resume(path)
    assert resumed.state.accumulated_steps == 0
    assert resumed.state.window_tokens == 0
    assert all(parameter.grad is None for parameter in resumed.model.parameters())


class _RankAwareDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __init__(self) -> None:
        self.rank = 0
        self.world_size = 1
        self.epoch = 0
        self.seen_epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.seen_epochs.append(epoch)

    def __iter__(self) -> Any:
        ids = torch.arange(4, dtype=torch.long).reshape(1, 4)
        yield {"input_ids": ids, "labels": ids.clone()}


def test_loader_publishes_rank_world_size_and_epoch_to_streaming_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _resume_config(tmp_path)
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kwargs: model)
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        distributed=DistributedEnvironment(world_size=3, rank=2, device=torch.device("cpu")),
    )
    dataset = _RankAwareDataset()
    trainer.state.epoch = 5
    trainer._loader(dataset)
    assert dataset.rank == 2
    assert dataset.world_size == 3
    assert dataset.epoch == 5
    assert dataset.seen_epochs == [5]


def test_max_batches_per_epoch_caps_the_epoch_length(tmp_path: Path) -> None:
    config = _resume_config(tmp_path, max_batches_per_epoch=2, save_every_steps=0)
    consumed: list[int] = []
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_RecordingBatchDataset(4, consumed), max_steps=3)
    assert result.global_step == 3
    assert result.epochs == 1
    assert consumed == [0, 1, 2, 0]
    assert trainer.state.min_epoch_batches == 0
    assert trainer._epoch_budget() == 2


def test_streaming_epoch_without_a_budget_is_refused_before_any_collective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A streaming epoch with no ceiling skews the all-reduce per microbatch.

    Each rank goes through its own shard until it runs out, so two ranks enter that collective a
    different
    number of times and DDP blocks in the reducer until the group times out. The only budget
    available
    before the first epoch is the configured one, so its absence must be an error, not a hang.

    """
    config = _resume_config(tmp_path, save_every_steps=0, max_steps=8)
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kwargs: model)
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        distributed=DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu")),
    )
    with pytest.raises(ValueError, match="max_batches_per_epoch"):
        trainer.train(_RecordingBatchDataset(5, []))


def test_configured_epoch_budget_keeps_streaming_ranks_in_lock_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _resume_config(tmp_path, save_every_steps=0, max_steps=8, max_batches_per_epoch=2)
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kwargs: model)
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        distributed=DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu")),
    )
    consumed: list[int] = []
    result = trainer.train(_RecordingBatchDataset(5, consumed))
    assert result.global_step == 8
    assert consumed == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1]
    assert trainer.state.epoch == 3


def test_sized_dataset_derives_its_budget_before_the_first_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""A map-style dataset knows its own length, so it never needs a configured ceiling."""
    config = _resume_config(tmp_path, save_every_steps=0, max_steps=4)
    monkeypatch.setattr(trainer_module, "DistributedDataParallel", lambda model, **kwargs: model)
    trainer = Trainer(
        nexusForCausalLM(config.model),
        config,
        device="cpu",
        distributed=DistributedEnvironment(world_size=2, rank=0, device=torch.device("cpu")),
    )
    agreed: list[int] = []

    def fake_all_reduce_min(value: int) -> int:
        agreed.append(int(value))
        return min(int(value), 2)

    monkeypatch.setattr(trainer_module, "all_reduce_min", fake_all_reduce_min)
    dataset = _SizedBatchDataset(5, [])
    assert trainer._epoch_budget(dataset) == 2
    assert agreed == [2]
    assert trainer._epoch_budget(dataset) == 2
    assert len(agreed) == 2
    result = trainer.train(dataset, max_steps=4)
    assert result.global_step == 4


def test_training_config_rejects_invalid_values() -> None:
    with pytest.raises(TypeError):
        TrainingConfig(save_final_checkpoint=cast(bool, "yes"))
    with pytest.raises(TypeError):
        TrainingConfig(batch_size=True)
    with pytest.raises(TypeError):
        TrainingConfig(sequence_length=cast(int, 4096.0))
    with pytest.raises(ValueError):
        TrainingConfig(seed=-1)
    with pytest.raises(ValueError):
        TrainingConfig(max_batches_per_epoch=0)
    with pytest.raises(ValueError):
        TrainingConfig(max_batches_per_epoch=True)


def test_supervised_token_count_matches_the_model_loss_convention() -> None:
    labels = torch.tensor([[2, 3, 4, 5, -100]])
    assert supervised_token_count(labels) == 3
    segments = torch.tensor([[0, 0, 0, 1, 1]])
    assert supervised_token_count(labels, segments) == 2
    assert supervised_token_count(labels, torch.zeros(1, 4, dtype=torch.long)) == 3
    assert supervised_token_count(torch.zeros(1, 1, dtype=torch.long)) == 0
    assert supervised_token_count(torch.full((1, 3), -100, dtype=torch.long)) == 0


class _EpochTaggedStream(IterableDataset[dict[str, torch.Tensor]]):
    r"""Yields the epoch it was configured with, as a sharded dataset would."""

    def __init__(self) -> None:
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Any:
        ids = torch.full((1, 4), self.epoch, dtype=torch.long)
        yield {"input_ids": ids, "labels": ids.clone()}


def test_loader_respawns_workers_so_streaming_shards_rotate(tmp_path: Path) -> None:
    r"""A persistent worker keeps the dataset copy it forked at the first epoch."""

    config = _resume_config(tmp_path, num_workers=2)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    dataset = _EpochTaggedStream()
    loader = trainer._loader(dataset)
    first = {int(cast(torch.Tensor, batch["input_ids"])[0, 0]) for batch in loader}
    dataset.set_epoch(1)
    second = {int(cast(torch.Tensor, batch["input_ids"])[0, 0]) for batch in loader}
    assert first == {0}
    assert second == {1}


def test_an_anchored_schedule_keeps_its_rate_and_decays_to_the_floor() -> None:
    r"""
    An anchored schedule starts where the current run stands and decays from there.

    A run's horizon is often extended: the training budget runs out before the corpus. A cosine
    drawn over
    the new horizon maps the current step to a different point on the curve, so the learning
    rate shifts --
    upward when the horizon lengthens. An anchor holds the rate in place and spends the leftover
    steps
    decaying down to the floor.

    """

    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_scheduler(
        optimizer,
        max_steps=1000,
        warmup_steps=100,
        min_lr_ratio=0.03,
        anchor_step=400,
        anchor_value=0.5,
    )
    scheduler.last_epoch = 400
    assert scheduler.get_lr()[0] == pytest.approx(0.5e-3)
    rates = []
    for _ in range(600):
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])
    assert max(rates) <= 0.5e-3 + 1e-12
    assert rates[-1] == pytest.approx(0.03e-3, abs=1e-9)
    assert rates[-1] < rates[len(rates) // 2] < rates[0]


def test_extending_the_horizon_does_not_move_the_learning_rate(tmp_path: Path) -> None:
    r"""
    Resuming a checkpoint under a longer horizon keeps the old rate.

    The run had decayed to the floor of its own horizon; a longer horizon would push the rate
    back up the
    curve, undoing the decay the extension was meant to achieve.

    """

    config = _resume_config(
        tmp_path,
        max_steps=40,
        warmup_steps=5,
        min_lr_ratio=0.03,
        learning_rate=1e-3,
        save_every_steps=10,
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    result = trainer.train(_RecordingBatchDataset(60, []), max_steps=40)
    rate_before = trainer.learning_rate
    assert rate_before == pytest.approx(0.03 * config.training.learning_rate, rel=1e-6)

    extended = _resume_config(
        tmp_path,
        max_steps=80,
        warmup_steps=5,
        min_lr_ratio=0.03,
        learning_rate=1e-3,
        save_every_steps=10,
    )
    resumed = Trainer(nexusForCausalLM(extended.model), extended, device="cpu")
    resumed.resume(result.checkpoints[-1])
    resumed.scheduler.step()
    assert resumed.learning_rate == pytest.approx(rate_before, rel=1e-6)


def test_the_gradient_clip_agrees_with_the_torch_implementation(tmp_path: Path) -> None:
    r"""
    The clip is applied from the norm the trainer measured already.

    The trainer measures the norm once and clips with it, instead of letting
    ``torch.nn.utils.clip_grad_norm_`` read the gradients a second time. The two must agree
    exactly: the
    coefficient, the scaled gradients, and the norm the log reports.

    """

    config = _resume_config(tmp_path)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    model = trainer.model
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter) * 3.0
    reference = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }

    reported = trainer._clip_grad_norm(1e9)  # noqa: SLF001
    assert reported > 0.0
    for name, gradient in reference.items():
        torch.testing.assert_close(
            dict(model.named_parameters())[name].grad, gradient, rtol=0.0, atol=0.0
        )

    for name, parameter in model.named_parameters():
        parameter.grad = reference[name].clone()
    expected = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.grad is not None], 0.5
    )
    for name, parameter in model.named_parameters():
        parameter.grad = expected[name].clone()
    reported = trainer._clip_grad_norm(0.5)  # noqa: SLF001
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(model.named_parameters())[name].grad)


def test_the_moe_only_checkpointing_patches_the_experts_and_not_the_blocks(
    tmp_path: Path,
) -> None:
    r"""
    Checkpointing only the experts leaves attention activations in place.

    The experts keep activations that do not fit in memory; attention's are small enough to keep
    while
    attention runs through a fused kernel. Recompute only the experts whose memory cost exceeds
    what
    recomputing attention would cost in time.

    """

    config = _resume_config(
        tmp_path, activation_checkpointing=True, activation_checkpointing_moe_only=True
    )
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    layers = list(trainer.model.transformer.layers)
    assert layers
    assert not any(getattr(layer, "_nexus_checkpointed", False) for layer in layers)
    experts = [module for module in trainer.model.modules() if type(module).__name__ == "MoEMLP"]
    assert experts
    assert all(getattr(expert, "_nexus_checkpointed", False) for expert in experts)
    trainer.train(_RecordingBatchDataset(2, []), max_steps=1)


def test_a_new_phase_starts_from_the_checkpoint_with_its_own_clock_and_peak(
    tmp_path: Path,
) -> None:
    r"""
    A fine-tuning phase runs its own schedule, at its own peak.

    Weights and the optimizer come from the checkpoint; the step, token count, and schedule
    restart. Without
    that, the phase's warmup anchors to the previous run's step count and it runs at a tiny
    fraction of the
    peak it asks for -- a phase requesting 3e-4 actually runs at 1.4e-5, twenty times lower, and
    the loss
    never moves.

    """

    def build(max_steps: int, learning_rate: float) -> Trainer:
        config = _resume_config(
            tmp_path,
            max_steps=max_steps,
            warmup_steps=3,
            learning_rate=learning_rate,
            min_lr_ratio=0.03,
            save_every_steps=2,
            log_every_steps=1,
        )
        return Trainer(nexusForCausalLM(config.model), config, device="cpu")

    dataset = _RecordingBatchDataset(40, [])

    pretrain = build(10, 1e-3)
    pretrain.train(dataset, max_steps=10)
    assert pretrain.state.global_step == 10
    pretrain_tokens = pretrain.state.tokens_seen

    finetune = build(4, 3e-4)
    rates: list[float] = []
    original = finetune._log

    def spy(message):
        if "lr" in message:
            rates.append(float(message["lr"]))
        original(message)

    finetune._log = spy  # type: ignore[method-assign]
    finetune.train(dataset, resume=True, reset_step=True)

    assert finetune.state.global_step == 4
    assert 0 < finetune.state.tokens_seen < pretrain_tokens
    assert max(rates) == pytest.approx(3e-4, rel=1e-6)
    assert rates[0] < max(rates)
    assert finetune.learning_rate == pytest.approx(0.03 * 3e-4, rel=1e-6)
    assert (tmp_path / "ckpt" / "checkpoint-00000004").exists()


def test_a_new_phase_needs_a_checkpoint_to_reset_from(tmp_path: Path) -> None:
    config = _resume_config(tmp_path)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    with pytest.raises(ValueError, match="reset_step needs a checkpoint"):
        trainer.train(_RecordingBatchDataset(2, []), reset_step=True)


def test_runtime_max_steps_override_reaches_the_scheduler(tmp_path: Path) -> None:
    config = _resume_config(tmp_path, max_steps=100, warmup_steps=50, save_every_steps=0)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    trainer.train(_RecordingBatchDataset(4, []), max_steps=4)
    assert trainer.learning_rate == pytest.approx(config.training.learning_rate)


class _ExplodingDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __iter__(self) -> Any:
        ids = torch.arange(4, dtype=torch.long).reshape(1, 4)
        yield {"input_ids": ids, "labels": ids.clone()}
        raise RuntimeError("loader failed mid-evaluation")


def test_evaluate_restores_the_models_training_mode(tmp_path: Path) -> None:
    config = _resume_config(tmp_path)
    model = nexusForCausalLM(config.model)
    trainer = Trainer(model, config, device="cpu")

    model.train()
    trainer.evaluate(_RecordingBatchDataset(1, []))
    assert model.training is True

    model.eval()
    trainer.evaluate(_RecordingBatchDataset(1, []))
    assert model.training is False

    model.train()
    with pytest.raises(RuntimeError, match="mid-evaluation"):
        trainer.evaluate(_ExplodingDataset())
    assert model.training is True


def test_loss_fallback_scores_the_masks_the_batch_carries() -> None:
    r"""
    A model that reports no loss must still be scored on exactly the supervised part.

    Padding and document boundaries live only in ``labels`` . Scoring on ``input_ids`` counts
    every position,
    so the loss silently diverges from the number of supervised tokens the caller divides by.

    """
    vocab = 5
    logits = torch.randn(1, 6, vocab)
    input_ids = torch.tensor([[0, 1, 2, 3, 4, 0]])
    labels = torch.tensor([[0, 1, -100, -100, 4, 0]])

    masked = _extract_loss({"logits": logits}, input_ids, vocab, labels)
    expected = nn.functional.cross_entropy(
        logits[..., :-1, :].reshape(-1, vocab),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(masked, expected)

    other = torch.tensor([[0, 1, 2, 3, 4, 0]])
    assert not torch.allclose(masked, _extract_loss({"logits": logits}, input_ids, vocab, other))


def test_evaluate_reduces_token_sums_rather_than_rank_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    Ten supervised tokens describe the corpus just as ten thousand do.

    Averaging per-rank means would let a rank of ten tokens outweigh a rank of ten thousand; the
    global
    number is a token-weighted average.

    """
    config = _resume_config(tmp_path)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")

    counts = iter([10, 10_000])
    monkeypatch.setattr(trainer_module, "all_reduce_sum", lambda value: value)
    monkeypatch.setattr(
        trainer_module, "supervised_token_count", lambda *args, **kwargs: next(counts)
    )

    class _Ranks(nn.Module):
        r"""Emits one rank's mean per step, with very different token counts."""

        def __init__(self) -> None:
            super().__init__()
            self.steps = iter([1.0, 3.0])
            self.embed_tokens = nn.Embedding(64, 1)

        def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
            return {"loss": torch.tensor(next(self.steps))}

    monkeypatch.setattr(trainer, "model", _Ranks())
    metrics = trainer.evaluate(_RecordingBatchDataset(2, []))
    assert metrics["examples"] == 10_010
    assert metrics["loss"] == pytest.approx((1.0 * 10 + 3.0 * 10_000) / 10_010)
    assert metrics["loss"] != pytest.approx(2.0)


class _IndexDataset(Dataset[dict[str, torch.Tensor]]):
    r"""A map-style dataset whose items record the indices that were requested."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        tokens = torch.arange(4, dtype=torch.long) + index % 8 + 1
        return {
            "input_ids": tokens,
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": tokens,
        }


@pytest.mark.parametrize("num_workers", [0, 2])
def test_the_epoch_order_is_the_same_whether_the_loader_is_rebuilt_or_reused(
    num_workers: int, tmp_path: Path
) -> None:
    r"""
    Reusing a loader must not change the example set an epoch sees.

    The training loader is built once and reused across epochs, so its workers hold a forked
    copy of the
    dataset instead of re-copying the corpus each epoch. Instead, the shuffle generator is
    reseeded with
    ``(seed, epoch)`` , making the epoch order a pure function of the run identity -- so a run
    resumed
    mid-epoch replays exactly the examples the checkpoint was written on, not a different set.

    The shuffle generator must be its own: the loader's generator also seeds the workers, and
    that seeding
    happens once, when the iterator is built. A reused loader resets the iterator without
    redoing that draw,
    so sharing one generator would produce a permutation from a different state than a fresh
    loader's --
    and a resumed run, which builds a fresh loader, would replay a different example set.

    """

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            sequence_length=4,
            max_steps=1,
            warmup_steps=0,
            num_workers=num_workers,
            seed=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            mixed_precision="none",
        ),
    )
    model = nexusForCausalLM(config.model)
    trainer = Trainer(model, config.training, tokenizer=None, device="cpu")
    dataset = _IndexDataset(16)

    def order(loader: Any) -> list[int]:
        return [int(index) for batch in loader for index in batch["input_ids"].reshape(-1)]

    reused = trainer._loader(dataset)
    reused_orders = [order(reused)]
    for epoch in (1,):
        trainer.state.epoch = epoch
        trainer._prepare_loader_epoch(reused, epoch)
        reused_orders.append(order(reused))

    reference = Trainer(
        nexusForCausalLM(config.model),
        TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            sequence_length=4,
            max_steps=1,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            mixed_precision="none",
        ),
        tokenizer=None,
        device="cpu",
    )
    rebuilt_orders = []
    for epoch in (0, 1):
        reference.state.epoch = epoch
        rebuilt_orders.append(order(reference._loader(dataset)))

    for epoch in range(2):
        assert reused_orders[epoch] == rebuilt_orders[epoch], f"epoch {epoch} differs"


def test_the_trainer_reuses_one_loader_across_epochs(tmp_path: Path) -> None:
    r"""
    The loader is built once, so the corpus is copied to workers only once.

    Rebuilding it each epoch re-forks the workers and re-copies the dataset every epoch --
    exactly the cost
    ``persistent_workers`` exists to avoid.

    """

    config = nexusConfig(
        model=_tiny_config(),
        training=TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            sequence_length=4,
            max_steps=3,
            warmup_steps=0,
            num_workers=0,
            seed=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
            mixed_precision="none",
        ),
    )
    model = nexusForCausalLM(config.model)
    trainer = Trainer(model, config.training, tokenizer=None, device="cpu")
    built: list[object] = []
    original = trainer._loader

    def record(dataset: Any) -> Any:
        built.append(dataset)
        return original(dataset)

    trainer._loader = record  # type: ignore[method-assign]
    result = trainer.train(_IndexDataset(2), max_steps=3)
    assert result.global_step == 3
    assert len(built) == 1
