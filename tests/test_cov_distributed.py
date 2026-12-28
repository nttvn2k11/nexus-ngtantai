r"""
Tests the distributed paths that a single-process CPU run still reaches.

The multi-rank paths cannot be reached here: there is no GPU, and FSDP refuses to wrap on CPU
with ``FSDP needs a non-CPU accelerator device`` . What is being tested is the decision logic
around them -- which backend is chosen, which device, which rank wins, what happens when an
optional dependency is missing. Those are branches of this very module, and they are exactly the
branches that silently pick the wrong thing on a real cluster.

Everything that needs a live process group is run against a fake ``dist`` that records the
calls, so the assertions are about this code's choices, not about gloo.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import re
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import training.distributed as distributed
from training.distributed import (
    CheckpointWrapper,
    DistributedEnvironment,
    _fsdp_mixed_precision,
    _sharding_strategy,
    destroy_distributed,
    enable_activation_checkpointing,
    fsdp_is_available,
    get_default_device,
    get_distributed_environment,
    initialize_distributed,
    is_main_process,
    set_seed,
)


class _FakeDist:
    r"""Records what the module asked torch.distributed to do."""

    def __init__(self, *, initialized: bool, world_size: int = 4, rank: int = 1) -> None:
        self.initialized = initialized
        self._world_size = world_size
        self._rank = rank
        self.init_calls: list[dict[str, Any]] = []
        self.destroyed = False
        self.barriered = False

    def is_available(self) -> bool:
        return True

    def is_backend_available(self, backend: str) -> bool:
        return backend in {"gloo", "nccl"}

    def is_initialized(self) -> bool:
        return self.initialized

    def get_world_size(self) -> int:
        return self._world_size

    def get_rank(self) -> int:
        return self._rank

    def get_backend(self) -> str:
        return "gloo"

    def init_process_group(self, **kwargs: Any) -> None:
        self.init_calls.append(kwargs)
        self.initialized = True

    def destroy_process_group(self) -> None:
        self.destroyed = True
        self.initialized = False

    def barrier(self) -> None:
        self.barriered = True


@pytest.fixture
def fake_dist(monkeypatch: pytest.MonkeyPatch) -> _FakeDist:
    stub = _FakeDist(initialized=False)
    monkeypatch.setattr(distributed, "dist", stub)
    return stub


def test_fsdp_availability_follows_the_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""A torch build without FSDP must report exactly that, not guess."""

    assert fsdp_is_available() is (distributed.FullyShardedDataParallel is not None)
    monkeypatch.setattr(distributed, "FullyShardedDataParallel", None)
    assert fsdp_is_available() is False


def test_the_default_device_follows_whatever_accelerator_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    CPU is a fallback, not an assumption.

    This machine has no accelerator, so without a monkeypatch the CUDA and MPS
    branches would never run and a change in priority order would go unnoticed.
    """

    assert get_default_device() == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_default_device() == torch.device("cuda")


def test_set_seed_reseeds_every_accelerator_when_one_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    A CUDA run needs to seed the CUDA generators, not just the CPU generator.

    Without this, a request passing ``device="cuda"`` would seed the selected
    device but leave other CUDA devices on another thread, so runs would not
    be reproducible.
    """

    seeded: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: seeded.append(seed))
    set_seed(17, "cuda")
    assert seeded == [17, 17], "expected the global and the selected-device reseed"


def test_set_seed_without_an_accelerator_seeds_only_the_cpu_generators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""No accelerator means no reseeding, and no crash either."""

    called: list[int] = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: called.append(seed))
    set_seed(3, "cuda")
    assert called == []


def test_initialize_falls_back_to_a_local_environment_without_torch_distributed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""A torch build without distributed must not error when running a single process."""

    monkeypatch.setattr(distributed, "dist", None)
    environment = initialize_distributed()
    assert environment.world_size == 1
    assert environment.rank == 0
    assert environment.backend is None


def test_initialize_keeps_a_single_process_local(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""WORLD_SIZE=1 must not build a group; there is nothing to coordinate."""

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")
    environment = initialize_distributed()
    assert (environment.world_size, environment.rank) == (1, 0)
    assert environment.local_rank == 3, "LOCAL_RANK is still reported for later use"


def test_initialize_creates_the_group_with_the_environment_rank(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Rank and world size come from the launcher, not from defaults."""

    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    initialize_distributed(init_method="file:///tmp/pg")
    assert len(fake_dist.init_calls) == 1
    call = fake_dist.init_calls[0]
    assert call["world_size"] == 4
    assert call["rank"] == 2
    assert call["init_method"] == "file:///tmp/pg"


def test_initialize_reuses_an_existing_group(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Re-initializing an already initialized group will destroy it and hang."""

    fake_dist.initialized = True
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "1")
    environment = initialize_distributed()
    assert fake_dist.init_calls == []
    assert environment.rank == 1


def test_the_backend_is_nccl_only_when_a_gpu_is_present(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Choosing nccl on a CPU machine is the bug this prevents."""

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("nexus_DIST_INIT_METHOD", raising=False)
    initialize_distributed()
    assert fake_dist.init_calls[0]["backend"] == "gloo"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    fake_dist.initialized = False
    initialize_distributed()
    assert fake_dist.init_calls[1]["backend"] == "nccl"


def test_an_explicit_backend_argument_wins(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    initialize_distributed(backend="gloo")
    assert fake_dist.init_calls[0]["backend"] == "gloo"


def test_the_init_method_argument_beats_the_environment(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""An explicitly passed init_method must not be overridden by stale environment variables."""

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("nexus_DIST_INIT_METHOD", "env://from-env")
    initialize_distributed(init_method="file:///tmp/explicit")
    assert fake_dist.init_calls[0]["init_method"] == "file:///tmp/explicit"


def test_an_unavailable_backend_is_refused_by_name(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""The error must name the backend, otherwise a cluster incident cannot be diagnosed."""

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(distributed.dist, "is_backend_available", lambda name: False)
    with pytest.raises(RuntimeError, match="distributed backend is unavailable: bogus"):
        initialize_distributed(backend="bogus")


def test_the_environment_snapshot_reads_the_live_group(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""After initialization, the snapshot must reflect the group, not the defaults."""

    fake_dist.initialized = True
    monkeypatch.setenv("LOCAL_RANK", "2")
    environment = get_distributed_environment()
    assert (environment.world_size, environment.rank) == (4, 1)
    assert environment.local_rank == 2
    assert environment.backend is None, "a snapshot need not claim a backend it did not read"


def test_the_environment_snapshot_without_a_group_is_local(
    fake_dist: _FakeDist,
) -> None:
    environment = get_distributed_environment()
    assert environment.is_distributed is False
    assert environment.world_size == 1


def test_the_snapshot_pins_the_local_rank_on_a_gpu(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    On GPU, the device must be this process's, not just ``"cuda"``.

    Returning the same default device from every rank is how two ranks write to
    the same GPU, and it breaks deep inside the collective call without a useful
    message.
    """

    fake_dist.initialized = True
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    environment = get_distributed_environment()
    assert environment.device == torch.device("cuda", 2)


def test_main_process_follows_the_group_rank(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Only rank 0 may write checkpoints; every other rank must stay out."""

    fake_dist.initialized = True
    fake_dist._rank = 0
    assert is_main_process() is True
    fake_dist._rank = 3
    assert is_main_process() is False


def test_main_process_without_a_group_is_true() -> None:
    r"""A single process is, by definition, the main process."""

    assert is_main_process() is True


def test_main_process_without_a_group_follows_the_launcher_world_size(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A worker in a multi-process run must not declare itself the main process.

    The group may not be built yet when it is asked, but the launcher-set
    ``WORLD_SIZE``/``RANK`` already say enough; skipping them would let every
    rank write.
    """

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    assert is_main_process() is True
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    assert is_main_process() is False
    monkeypatch.setenv("RANK", "0")
    assert is_main_process() is True


def test_a_foreign_lock_file_does_not_suppress_the_only_process(
    fake_dist: _FakeDist, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    r"""
    Another run on the same machine must not make this run skip checkpoints.

    The old machine-wide lock is held until the main process exits, so a second
    run sees a live PID and quietly writes nothing. With no group and no
    launcher environment variables there are no sibling processes to contend
    with, so the answer must be true regardless of the file another process left behind.
    """

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    (tmp_path / "nexus_main_process.lock").write_text("1", encoding="utf-8")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    assert is_main_process() is True


def test_destroying_is_a_no_op_when_there_is_nothing_to_destroy(
    fake_dist: _FakeDist,
) -> None:
    r"""Destroying a group that was never built must not raise."""

    destroy_distributed()
    assert fake_dist.destroyed is False


def test_destroying_tears_the_group_down(fake_dist: _FakeDist) -> None:
    fake_dist.initialized = True
    destroy_distributed()
    assert fake_dist.destroyed is True


def test_the_sharding_strategy_reflects_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""SHARD_GRAD_OP and FULL_SHARD save different amounts; the caller chooses."""

    from torch.distributed.fsdp import ShardingStrategy

    assert _sharding_strategy(True) == ShardingStrategy.SHARD_GRAD_OP
    assert _sharding_strategy(False) == ShardingStrategy.FULL_SHARD
    monkeypatch.setattr(distributed, "ShardingStrategy", None)
    with pytest.raises(RuntimeError, match=re.escape("torch.distributed.fsdp is not available")):
        _sharding_strategy(True)


def test_mixed_precision_is_none_when_fsdp_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""When FSDP is absent, mixed precision must be turned off, not raise."""

    monkeypatch.setattr(distributed, "MixedPrecision", None)
    assert _fsdp_mixed_precision(torch.bfloat16) is None


def test_a_bare_fp16_dtype_reduces_gradients_in_fp32() -> None:
    r"""
    All-reducing fp16 gradients overflows, so they are reduced in fp32.

    This is the only accuracy rule that is not a straight pass-through, and
    getting it wrong turns a long distributed run into NaN gradients with no
    local signal.
    """

    policy = _fsdp_mixed_precision(torch.float16)
    assert policy.param_dtype == torch.float16
    assert policy.reduce_dtype == torch.float32
    assert policy.buffer_dtype == torch.float16
    bfloat = _fsdp_mixed_precision(torch.bfloat16)
    assert bfloat.reduce_dtype == torch.bfloat16


def test_an_existing_policy_object_is_passed_through() -> None:
    r"""Re-wrapping a policy would silently drop the caller's settings."""

    from torch.distributed.fsdp import MixedPrecision

    policy = MixedPrecision(param_dtype=torch.bfloat16)
    assert _fsdp_mixed_precision(policy) is policy


def test_a_dict_policy_is_expanded() -> None:
    assert _fsdp_mixed_precision({"param_dtype": torch.bfloat16}).param_dtype is (torch.bfloat16)


def test_an_object_policy_keeps_all_three_dtypes() -> None:
    r"""
    Duck-typed policies are read field by field; a missing field stays None.

    Using the param dtype as the default for a missing ``reduce_dtype`` would
    be a silent behavior change for anyone passing an incomplete policy.
    """

    class Policy:
        param_dtype = torch.float16
        reduce_dtype = None
        buffer_dtype = None

    policy = _fsdp_mixed_precision(Policy())
    assert policy.param_dtype == torch.float16
    assert policy.reduce_dtype is None


class _NoLayers(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class _PicklableLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _PicklableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_PicklableLayer()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def test_activation_checkpointing_finds_layers_under_a_transformer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""The default lookup is ``model.transformer.layers``."""

    class Core(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = Core()

    model = Wrapper()
    assert isinstance(model.transformer.layers[0], CheckpointWrapper) is False
    enable_activation_checkpointing(model)
    assert all(getattr(layer, "_nexus_checkpointed", False) for layer in model.transformer.layers)
    assert not any(isinstance(module, CheckpointWrapper) for module in model.modules())


def test_activation_checkpointing_falls_back_to_layers_on_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""A model without a ``transformer`` attribute still has layers to wrap."""

    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

    model = Wrapper()
    enable_activation_checkpointing(model)
    assert getattr(model.layers[0], "_nexus_checkpointed", False) is True
    assert not isinstance(model.layers[0], CheckpointWrapper)


def test_activation_checkpointing_leaves_a_model_without_layers_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""There being nothing to wrap is not an error; the model is returned unchanged."""

    model = _NoLayers()
    assert enable_activation_checkpointing(model) is model
    assert not any(isinstance(m, CheckpointWrapper) for m in model.modules())


def test_activation_checkpointing_is_idempotent() -> None:
    r"""
    Wrapping twice must not stack two wrappers around the same layer.

    Double wrapping recomputes the layer and stores two activation sets, exactly
    the memory the caller said it was trading away.
    """

    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

    model = Wrapper()
    enable_activation_checkpointing(model)
    first = model.layers[0]
    patched = first.forward
    enable_activation_checkpointing(model)
    assert model.layers[0] is first, "the already-wrapped layer was replaced"
    assert model.layers[0].forward is patched, "forward was checkpointed twice"


def test_activation_checkpointing_checkpoints_the_layer_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""The saving must be real, not just a renamed forward pass."""

    calls: list[Any] = []

    def _checkpoint(fn: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs.pop("use_reentrant", None))
        return fn(*args, **kwargs)

    monkeypatch.setattr(distributed, "checkpoint", _checkpoint)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    model = Model()
    enable_activation_checkpointing(model)
    x = torch.randn(2, 4, requires_grad=True)
    with torch.enable_grad():
        model(x).sum().backward()
    assert calls == [False], calls


def test_a_checkpointed_model_reloads_its_own_state_dict() -> None:
    r"""
    Checkpoints must not rename parameters.

    Wrapping a layer in a module registered under the name ``module`` hides that
    name from ``state_dict`` but not from the load-time traversal, which rebuilds
    every prefix from the module tree: a checkpoint written by an already-wrapped
    model comes back as ``...layers.0.module.attention...`` and
    ``load_state_dict(strict=True)`` reports every parameter missing. A model
    that cannot reload its own weights cannot proceed.
    """

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_norm = nn.LayerNorm(4)
            self.attention = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.attention(self.input_norm(x))

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    trained = Model()
    enable_activation_checkpointing(trained)
    state = trained.state_dict()
    assert not any(".module." in key for key in state), sorted(state)[:3]

    fresh = Model()
    enable_activation_checkpointing(fresh)
    fresh.load_state_dict(state, strict=True)


def test_a_checkpointed_model_survives_a_deep_copy() -> None:
    r"""
    A deep copy must train the copy, not the original model.

    A previously patched forward was a closure over the very layer it was built
    from, and ``copy.deepcopy`` copies functions by reference: the copy still
    calls the *original* layer, so the copy trains the original model, reports
    no gradients of its own, and the model is not picklable at all.
    """

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    model = Model()
    enable_activation_checkpointing(model)
    clone = copy.deepcopy(model)
    x = torch.randn(2, 4)
    clone(x).sum().backward()
    assert all(parameter.grad is not None for parameter in clone.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_a_checkpointed_model_can_be_pickled() -> None:
    r"""A patched forward must survive ``torch.save`` of the whole model."""

    model = _PicklableModel()
    enable_activation_checkpointing(model)
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)
    x = torch.randn(2, 4)
    torch.testing.assert_close(restored(x), model(x))


def test_an_error_inside_a_checkpointed_layer_reaches_the_caller() -> None:
    r"""
    An error inside a layer must not surface as a checkpoint error.

    The ``use_reentrant`` flag is requested by calling ``checkpoint`` inside a
    ``try`` block that also catches the ``TypeError`` the layer itself raises and
    turns it into a second, unrelated error about keyword arguments. The real
    message is lost, and the fallback branch re-runs the layer before re-raising.
    """

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor, *, scale: float = 1.0) -> torch.Tensor:
            raise TypeError("attention: expected a float32 tensor, got bfloat16")

    layer = Layer()
    enable_activation_checkpointing(layer, layers=[layer])
    with pytest.raises(TypeError, match="expected a float32 tensor"):
        layer(torch.zeros(1, 4))


def test_activation_checkpointing_is_skipped_without_torch_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""A torch without checkpoint returns the model instead of raising."""

    monkeypatch.setattr(distributed, "checkpoint", None)
    model = _NoLayers()
    assert enable_activation_checkpointing(model) is model


def test_the_checkpoint_wrapper_still_runs_the_layer() -> None:
    r"""Wrapping must not change the numbers, only the memory usage."""

    torch.manual_seed(0)
    layer = nn.Linear(4, 4)
    x = torch.randn(2, 4)
    wrapped = CheckpointWrapper(layer)
    assert torch.equal(wrapped(x), layer(x))


def test_the_checkpoint_wrapper_passes_through_under_no_grad() -> None:
    r"""Inference has no activations to save; the wrapper must skip the path."""

    layer = nn.Linear(4, 4)
    wrapped = CheckpointWrapper(layer)
    x = torch.randn(2, 4)
    with torch.no_grad():
        assert torch.equal(wrapped(x), layer(x))


def test_the_checkpoint_wrapper_retries_without_use_reentrant() -> None:
    r"""
    An old torch that rejects that keyword must still be able to checkpoint.

    Falling back to the reentrant call preserves the memory saving on torch
    builds that predate the non-reentrant one.
    """

    seen: list[dict[str, Any]] = []

    def _checkpoint(fn: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        if "use_reentrant" in kwargs:
            raise TypeError("use_reentrant is not supported")
        return fn(*args, **kwargs)

    layer = nn.Linear(4, 4)
    x = torch.randn(2, 4, requires_grad=True)
    with torch.no_grad():
        pytest.importorskip("torch")
        import training.distributed as module

        original = module.checkpoint
        module.checkpoint = _checkpoint
        try:
            wrapped = CheckpointWrapper(layer)
            with torch.enable_grad():
                out = wrapped(x)
        finally:
            module.checkpoint = original
    assert len(seen) == 2
    assert "use_reentrant" in seen[0]
    assert "use_reentrant" not in seen[1]
    assert out.shape == x.shape


def test_the_environment_snapshot_is_frozen() -> None:
    r"""The Trainer reads this once; modifying it mid-run is a silent error."""

    environment = DistributedEnvironment(world_size=2, rank=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        environment.rank = 0  # type: ignore[misc]


class _StubFSDP(nn.Module):
    r"""
    Substitute ``FullyShardedDataParallel`` so the decision logic is testable.

    FSDP itself refuses to wrap anything on a machine without an accelerator,
    so a real class cannot be constructed here. Every meaningful branch in
    ``training/distributed.py`` is a choice *about* the arguments passed to
    FSDP, and those choices are what this test exercises.
    """

    recorded: list[dict[str, Any]] = []
    fail_on_use_orig_params = False
    opt_state_dict_result: Any = "converted"

    def __init__(self, module: nn.Module, **kwargs: Any) -> None:
        super().__init__()
        self.module = module
        type(self).recorded.append(kwargs)
        if type(self).fail_on_use_orig_params and "use_orig_params" in kwargs:
            raise TypeError("use_orig_params is not supported")

    @classmethod
    def optim_state_dict(cls, model: Any, optimizer: Any) -> Any:
        return cls.opt_state_dict_result

    @classmethod
    def optim_state_dict_to_load(cls, model: Any, optimizer: Any, state: Any) -> Any:
        return {"converted": True}

    @staticmethod
    @contextlib.contextmanager
    def state_dict_type(model: Any, kind: Any, config: Any) -> Any:
        _StubFSDP.state_dict_kind = kind
        _StubFSDP.state_dict_config = config
        yield


@pytest.fixture
def stub_fsdp(monkeypatch: pytest.MonkeyPatch) -> type[_StubFSDP]:
    _StubFSDP.recorded = []
    _StubFSDP.fail_on_use_orig_params = False
    monkeypatch.setattr(distributed, "FullyShardedDataParallel", _StubFSDP)
    monkeypatch.setattr(distributed, "StateDictType", _StubStateDictType)
    monkeypatch.setattr(distributed, "FullStateDictConfig", _StubStateDictConfig)
    return _StubFSDP


class _StubStateDictType:
    FULL_STATE_DICT = "FULL_STATE_DICT"


class _StubStateDictConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def test_wrapping_stays_off_without_a_process_group(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP]
) -> None:
    r"""Single-process training must not attempt to shard anything."""

    model = nn.Linear(4, 4)
    assert distributed.wrap_fsdp(model) is model
    assert _StubFSDP.recorded == []


def test_wrapping_shards_a_real_group(fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP]) -> None:
    r"""The whole argument set passed to FSDP is exactly as assembled."""

    fake_dist.initialized = True
    model = nn.Linear(4, 4)
    wrapped = distributed.wrap_fsdp(model, mixed_precision=torch.bfloat16, cpu_offload=True)
    assert isinstance(wrapped, _StubFSDP)
    assert _StubFSDP.recorded[0]["use_orig_params"] is True
    assert _StubFSDP.recorded[0]["cpu_offload"] is not None
    assert _StubFSDP.recorded[0]["mixed_precision"].param_dtype is torch.bfloat16


def test_wrapping_an_already_wrapped_model_is_a_no_op(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP]
) -> None:
    r"""Double wrapping would shard a wrapper, and that is how FSDP state is lost."""

    fake_dist.initialized = True
    once = distributed.wrap_fsdp(nn.Linear(4, 4))
    assert distributed.wrap_fsdp(once) is once
    assert len(_StubFSDP.recorded) == 1


def test_the_auto_wrap_policy_defaults_to_the_transformer_block_type(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Auto-wrapping decoder-layer types is what makes memory scale with depth."""

    fake_dist.initialized = True
    monkeypatch.setattr(distributed, "transformer_auto_wrap_policy", lambda kwargs: object())
    distributed.wrap_fsdp(nn.Linear(4, 4))
    assert "auto_wrap_policy" in _StubFSDP.recorded[0]


def test_a_caller_supplied_auto_wrap_policy_wins(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""If the caller already chose its own policy, it must not be replaced."""

    fake_dist.initialized = True
    monkeypatch.setattr(distributed, "transformer_auto_wrap_policy", lambda kwargs: object())
    sentinel = object()
    distributed.wrap_fsdp(nn.Linear(4, 4), auto_wrap_policy=sentinel)
    assert _StubFSDP.recorded[0]["auto_wrap_policy"] is sentinel


def test_a_torch_without_use_orig_params_is_retried_without_it(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP]
) -> None:
    r"""
    Old torch rejects the keyword; dropping it must not break wrapping.

    Losing the retry means training cannot start on those builds at all,
    instead of merely running without the parameter patching.
    """

    fake_dist.initialized = True
    _StubFSDP.fail_on_use_orig_params = True
    wrapped = distributed.wrap_fsdp(nn.Linear(4, 4))
    assert isinstance(wrapped, _StubFSDP)
    assert len(_StubFSDP.recorded) == 2
    assert "use_orig_params" not in _StubFSDP.recorded[1]


def test_a_full_state_dict_view_is_used_for_a_wrapped_model(
    stub_fsdp: type[_StubFSDP],
) -> None:
    r"""Saving a sharded model needs a gathered view, or the file is useless."""

    wrapped = _StubFSDP(nn.Linear(4, 4))
    state = distributed.fsdp_model_state_dict(wrapped)
    assert state is not None
    assert _StubFSDP.state_dict_kind == "FULL_STATE_DICT"
    assert _StubFSDP.state_dict_config.kwargs == {"offload_to_cpu": True, "rank0_only": True}


def test_an_unwrapped_model_still_saves_its_own_state() -> None:
    r"""For a plain model, the context must do nothing instead of crashing."""

    model = nn.Linear(4, 4)
    assert set(distributed.fsdp_model_state_dict(model)) == {"weight", "bias"}


def test_optimizer_state_is_gathered_for_a_wrapped_model(
    stub_fsdp: type[_StubFSDP],
) -> None:
    r"""Sharded optimizer state is unreadable unless gathered first."""

    wrapped = _StubFSDP(nn.Linear(4, 4))
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    assert distributed.fsdp_optimizer_state_dict(wrapped, optimizer) == "converted"


def test_optimizer_state_falls_back_when_fsdp_refuses(
    stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""A refusal must fall back to a local state dict and must not lose the optimizer."""

    def _boom(model: Any, optimizer: Any) -> Any:
        raise RuntimeError("not a real FSDP module")

    monkeypatch.setattr(_StubFSDP, "optim_state_dict", staticmethod(_boom))
    wrapped = _StubFSDP(nn.Linear(4, 4))
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    state = distributed.fsdp_optimizer_state_dict(wrapped, optimizer)
    assert state is optimizer.state_dict() or "param_groups" in state


def test_optimizer_state_is_local_for_an_unwrapped_model() -> None:
    model = nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    assert "param_groups" in distributed.fsdp_optimizer_state_dict(model, optimizer)


def test_loading_optimizer_state_converts_for_a_wrapped_model(
    stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""A resumed run must load the converted form, not the raw sharded form."""

    loaded: list[Any] = []
    wrapped = _StubFSDP(nn.Linear(4, 4))
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    monkeypatch.setattr(optimizer, "load_state_dict", lambda state, **kw: loaded.append(state))
    distributed.load_fsdp_optimizer_state(wrapped, optimizer, {"raw": True})
    assert loaded == [{"converted": True}]


def test_loading_optimizer_state_falls_back_when_conversion_fails(
    stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Falling back to a raw dict still runs, and that beats not running at all."""

    def _boom(model: Any, optimizer: Any, state: Any) -> Any:
        raise TypeError("unexpected state format")

    loaded: list[Any] = []
    monkeypatch.setattr(_StubFSDP, "optim_state_dict_to_load", staticmethod(_boom))
    wrapped = _StubFSDP(nn.Linear(4, 4))
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    monkeypatch.setattr(optimizer, "load_state_dict", lambda state, **kw: loaded.append(state))
    distributed.load_fsdp_optimizer_state(wrapped, optimizer, {"raw": True})
    assert loaded == [{"raw": True}]


def test_an_explicit_cuda_device_without_an_index_falls_back_to_local_rank(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    ``device="cuda"`` carries no index, but FSDP still needs a specific one.

    Passing ``None`` as the device id makes FSDP pick rank 0 on every rank, so
    they all land on one GPU. Local rank is the only correct fallback.
    """

    fake_dist.initialized = True
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    distributed.wrap_fsdp(nn.Linear(4, 4), device="cuda")
    assert _StubFSDP.recorded[0]["device_id"] == 3


def test_an_explicit_cuda_device_with_an_index_keeps_it(
    fake_dist: _FakeDist, stub_fsdp: type[_StubFSDP], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""An index the caller states is theirs; local rank must not win."""

    fake_dist.initialized = True
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    distributed.wrap_fsdp(nn.Linear(4, 4), device="cuda:1")
    assert _StubFSDP.recorded[0]["device_id"] == 1
