"""Declares shared state used across Trainer mixins."""

from __future__ import annotations

from typing import Any

from training.trainer.trainer_deps import TrainerDependencies


class _TrainerState:
    def __getattr__(self, name: str) -> Any:
        """Return ``Any`` for attributes/methods of other mixins and forward to the next class.

        Mixins are composed into a complete class at runtime so each mixin can call
        attributes of other mixins that mypy cannot see; meanwhile ``nn.Module.__getattr__``
        (if present in the MRO) must still receive queries so parameter, buffer, and
        submodule access continues to work.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    _deps: TrainerDependencies
    _autotuned: Any
    _compile_checked: Any
    _compile_pending: Any
    _fsdp_wrapped: Any
    _last_logged_step: Any
    _last_saved_step: Any
    _loader_dataset: Any
    _loader_generator: Any
    _loader_sampler: Any
    _max_positions_cache: Any
    _model_in_train_mode: Any
    _route_bias_layers: Any
    _schedule_anchor: Any
    _scheduler_max_steps: Any
    _supervised_count_model: Any
    _supervised_count_supported: Any
    _tally_supported: Any
    _vocab_size_cache: Any
    autotune_report: Any
    checkpoint_manager: Any
    compile_error: Any
    compile_status: Any
    compile_verified: Any
    config: Any
    device: Any
    distributed: Any
    log_fn: Any
    model: Any
    optimizer: Any
    scaler: Any
    scheduler: Any
    state: Any
    tokenizer: Any
