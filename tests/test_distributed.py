r"""
Tests for distributed utilities (CPU-only when there is no torch.distributed).

Independent code paths are checked by standing inside a process group: without
one, every helper is a homogeneous function, so assertions based on a homogeneous
function prove nothing. These tests put a recording fake behind ``dist`` and
assert the collective operation each helper emits, i.e. the part that must hold
on a real multi-rank run.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import training.distributed as distributed_module
from training.distributed import (
    DistributedEnvironment,
    MixedPrecision,
    _fsdp_mixed_precision,
    all_reduce_mean,
    all_reduce_min,
    all_reduce_min_many,
    all_reduce_sum,
    get_default_device,
    initialize_distributed,
    is_main_process,
    set_seed,
    synchronize,
    wrap_fsdp,
)


class _RecordingDist:
    r"""
    A process group records the collectives and aggregates them across two ranks.

    It applies a real reduction to a doubled value, so a helper that emits the
    wrong operator, or forgets to divide by the world size, gives a clearly
    different result instead of the local value it would still produce when run
    independently.

    """

    WORLD_SIZE = 2

    def __init__(self, world_size: int = 2) -> None:
        self.world_size = world_size
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def get_world_size(self) -> int:
        return self.world_size

    def get_rank(self) -> int:
        return 0

    def get_backend(self) -> str:
        return "gloo"

    def barrier(self) -> None:
        self.calls.append(("barrier", ""))

    def all_reduce(self, tensor: torch.Tensor, op: object = None) -> None:
        name = "sum" if op is self.ReduceOp.SUM else "min"
        self.calls.append(("all_reduce", name))
        if name == "sum":
            tensor.mul_(2)
        else:
            tensor.fill_(min(tensor.item(), 1))

    class ReduceOp:
        SUM = "sum"
        MIN = "min"


@pytest.fixture
def recording_dist(monkeypatch: pytest.MonkeyPatch) -> _RecordingDist:
    fake = _RecordingDist()
    monkeypatch.setattr(distributed_module, "dist", fake)
    return fake


def test_all_reduce_mean_divides_the_sum_by_the_world_size(recording_dist: _RecordingDist) -> None:
    assert all_reduce_mean(3.0) == pytest.approx(3.0)
    assert ("all_reduce", "sum") in recording_dist.calls


def test_all_reduce_mean_clamps_a_tensor_input(recording_dist: _RecordingDist) -> None:
    assert all_reduce_mean(torch.tensor(3.0)) == pytest.approx(3.0)


def test_all_reduce_sum_keeps_the_total_and_the_tensor(recording_dist: _RecordingDist) -> None:
    value = torch.tensor([1.0, 10.0])
    result = all_reduce_sum(value)
    assert torch.equal(result, torch.tensor([2.0, 20.0]))
    assert torch.equal(value, torch.tensor([1.0, 10.0])), "the caller's tensor was mutated"


def test_all_reduce_min_uses_a_minimum_not_a_sum(recording_dist: _RecordingDist) -> None:
    assert all_reduce_min(1) == 1
    assert ("all_reduce", "min") in recording_dist.calls


def test_all_reduce_min_many_keeps_one_minimum_per_element(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    The whole window goes in one collective, and the minimum is per element.

    Merging the whole window is only correct when each microbatch keeps its own
    result: a global min would assign the same count to every microbatch, and the
    subsequent grad normalization would then divide every microbatch by the wrong
    value, not by its smallest.

    """

    peer = torch.tensor([4, 2, 9])

    class _PerElementDist:
        class ReduceOp:
            SUM = "sum"
            MIN = "min"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_available(self) -> bool:
            return True

        def is_initialized(self) -> bool:
            return True

        def all_reduce(self, tensor: torch.Tensor, op: object = None) -> None:
            assert op is self.ReduceOp.MIN
            self.calls.append("min")
            tensor.copy_(torch.minimum(tensor, peer))

    fake = _PerElementDist()
    monkeypatch.setattr(distributed_module, "dist", fake)
    assert all_reduce_min_many([6, 5, 7]) == [4, 2, 7]
    assert fake.calls == ["min"], "the window must be reduced in exactly one collective"


def test_helpers_are_the_identity_without_a_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(distributed_module, "dist", None)
    assert all_reduce_mean(3.0) == 3.0
    assert all_reduce_min(7) == 7
    assert all_reduce_min_many([3, 4]) == [3, 4]
    assert torch.equal(all_reduce_sum(torch.tensor([1.0, 2.0])), torch.tensor([1.0, 2.0]))
    synchronize()
    assert is_main_process() is True


def test_synchronize_issues_a_barrier(recording_dist: _RecordingDist) -> None:
    synchronize()
    assert recording_dist.calls == [("barrier", "")]


def test_default_device_follows_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.backends, "mps", SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert get_default_device().type == "mps"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_default_device().type == "cuda"

    monkeypatch.setattr(
        torch.backends, "mps", SimpleNamespace(is_available=lambda: False), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_default_device().type == "cpu"


def test_distributed_environment_defaults() -> None:
    env = DistributedEnvironment()
    assert env.world_size == 1
    assert env.rank == 0
    assert not env.is_distributed


def test_environment_is_distributed_only_beyond_one_rank() -> None:
    assert DistributedEnvironment(world_size=2, rank=0).is_distributed
    assert not DistributedEnvironment(world_size=1, rank=0).is_distributed


def test_initialize_distributed_reports_the_single_rank_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(distributed_module, "dist", _RecordingDist())
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    env = initialize_distributed()
    assert (env.world_size, env.rank) == (1, 0)
    assert not env.is_distributed


def test_initialize_distributed_reads_the_launcher_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""``torchrun`` sets these variables; a run that ignores them will train on a single rank."""
    monkeypatch.setattr(distributed_module, "dist", _RecordingDist())
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    env = initialize_distributed(backend="gloo")
    assert env.world_size == 2
    assert env.local_rank == 1
    assert env.backend == "gloo"


def test_set_seed_is_reproducible_and_restored() -> None:
    random_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    try:
        set_seed(1234)
        a = torch.randint(0, 100, (10,))
        first = random.random()
        set_seed(1234)
        b = torch.randint(0, 100, (10,))
        assert torch.equal(a, b)
        assert random.random() == first
        with pytest.raises(ValueError):
            set_seed(-1)
    finally:
        random.setstate(random_state)
        torch.random.set_rng_state(torch_state)


def test_wrap_fsdp_is_identity_without_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(distributed_module, "FullyShardedDataParallel", None)
    model = torch.nn.Linear(2, 2)
    assert wrap_fsdp(model) is model


@pytest.mark.skipif(MixedPrecision is None, reason="torch.distributed.fsdp is required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fsdp_mixed_precision_applies_requested_dtype(dtype: torch.dtype) -> None:
    policy = _fsdp_mixed_precision(dtype)
    assert MixedPrecision is not None
    assert isinstance(policy, MixedPrecision)
    assert policy.param_dtype is dtype
    assert policy.buffer_dtype is dtype
    expected_reduce = torch.float32 if dtype == torch.float16 else dtype
    assert policy.reduce_dtype is expected_reduce


@pytest.mark.skipif(MixedPrecision is None, reason="torch.distributed.fsdp is required")
def test_fsdp_mixed_precision_passes_through_explicit_policy() -> None:
    assert MixedPrecision is not None
    policy = MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16
    )
    assert _fsdp_mixed_precision(policy) is policy
    from_dict: Any = _fsdp_mixed_precision({"param_dtype": torch.bfloat16})
    assert isinstance(from_dict, MixedPrecision)
    assert from_dict.param_dtype is torch.bfloat16
    assert _fsdp_mixed_precision(None) is None
