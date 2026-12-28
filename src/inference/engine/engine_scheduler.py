"""Continuous multi-request scheduling and background scheduler loop for InferenceEngine."""

from __future__ import annotations

from concurrent.futures import Future
from threading import Thread, current_thread

import torch

from inference.batching import (
    GenerationRequest,
    GenerationResult,
    RequestState,
)
from inference.engine.engine_state import _EngineState


class _EngineSchedulerMixin(_EngineState):
    def _start_scheduler(self) -> None:
        with self._scheduler_lock:
            thread = self._scheduler_thread
            if thread is not None and not thread.is_alive():
                self._scheduler_thread = None
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            self._scheduler_stop.clear()
            self._scheduler_thread = Thread(
                target=self._scheduler_loop,
                name="nexus-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def start_scheduler(self) -> None:
        self._start_scheduler()

    def stop_scheduler(self, timeout: float = 5.0) -> None:
        with self._scheduler_lock:
            self._scheduler_stop.set()
            self._scheduler_wakeup.set()
            self.batcher.wake()
            thread = self._scheduler_thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout=timeout)
        with self._slot_lock:
            while self.batcher.pending:
                state = self.batcher.pop()
                if state is None:
                    break
                self._complete_state(state, error=RuntimeError("scheduler stopped"))
        with self._scheduler_lock:
            if self._scheduler_thread is thread and (thread is None or not thread.is_alive()):
                self._scheduler_thread = None

    def submit(self, request: GenerationRequest) -> Future[GenerationResult]:
        if request.prefix_embeds is not None:
            raise ValueError(
                "submit() does not serve prefix_embeds; "
                "use generate_batch() for multimodal requests"
            )
        future: Future[GenerationResult] = Future()
        with self._result_lock:
            if request.request_id in self._pending_results:
                raise ValueError(f"duplicate request_id: {request.request_id}")
            self._completed_results.pop(request.request_id, None)
            self._pending_results[request.request_id] = future
        try:
            self.batcher.add(request)
        except Exception as exc:
            with self._result_lock:
                self._pending_results.pop(request.request_id, None)
            future.set_exception(exc)
            raise
        self._start_scheduler()
        return future

    def generate_async(self, request: GenerationRequest) -> Future[GenerationResult]:
        return self.submit(request)

    def wait_for_result(self, request_id: str, timeout: float | None = None) -> GenerationResult:
        with self._result_lock:
            future = self._pending_results.get(request_id)
            if future is None:
                future = self._completed_results.pop(request_id, None)
        if future is None:
            raise KeyError(f"unknown request_id: {request_id}")
        result = future.result(timeout=timeout)
        with self._result_lock:
            self._completed_results.pop(request_id, None)
        return result

    def _complete_state(self, state: RequestState, *, error: BaseException | None = None) -> None:
        state.finished = True
        if error is not None:
            state.finish_reason = "error"
            state.error = str(error)
        with self._result_lock:
            future = self._pending_results.pop(state.request.request_id, None)
            if future is not None:
                self._completed_results[state.request.request_id] = future
                while len(self._completed_results) > 1024:
                    self._completed_results.popitem(last=False)
        if future is not None and not future.done():
            if error is None:
                future.set_result(state.to_result())
            else:
                future.set_exception(error)

    def _scheduler_loop(self) -> None:
        try:
            self._scheduler_work()
        finally:
            with self._scheduler_lock:
                if self._scheduler_thread is current_thread():
                    self._scheduler_thread = None

    def _fail_active_states(
        self,
        active: list[tuple[int, RequestState]],
        error: BaseException,
    ) -> None:
        for slot, state in active:
            try:
                self._complete_state(state, error=error)
            finally:
                self._release_sequence_slot(slot)
        active.clear()

    def _scheduler_work(self) -> None:
        active: list[tuple[int, RequestState]] = []
        dense_past: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        dense_ids: list[int] | None = None
        dense_offset: int | None = None
        while True:
            stopping = self._scheduler_stop.is_set()
            if stopping and not active and self.batcher.pending == 0:
                break
            try:
                admitted = [] if stopping else self.batcher.admit([state for _, state in active])
            except BaseException as exc:
                self._fail_active_states(active, exc)
                raise
            if admitted:
                prepared: list[tuple[int, RequestState]] = []
                for state in admitted:
                    try:
                        slot = self._acquire_sequence_slot()
                    except Exception as exc:
                        self._complete_state(state, error=exc)
                        continue
                    if state.total_length + state.request.max_new_tokens > self.max_context:
                        state.finished = True
                        state.finish_reason = "context_length"
                        state.error = "prompt plus max_new_tokens exceeds configured max context"
                        self._complete_state(state)
                        self._release_sequence_slot(slot)
                    else:
                        prepared.append((slot, state))
                if prepared:
                    if self.lookahead_config is not None and not active and len(prepared) == 1:
                        slot, state = prepared[0]
                        try:
                            with self._generation_lock:
                                result = self._generate_lookahead(state.request)[0]
                            state.generated_ids = list(result.generated_ids)
                            state.finished = True
                            state.finish_reason = result.finish_reason
                            state.request.metadata.update(result.metadata)
                        except Exception as exc:
                            self._complete_state(state, error=exc)
                        else:
                            self._complete_state(state)
                        finally:
                            self._release_sequence_slot(slot)
                        continue
                    slots = [slot for slot, _ in prepared]
                    states = [state for _, state in prepared]
                    try:
                        with self._generation_lock:
                            prefixes = [
                                self._longest_prefix(state.request.prompt_ids) for state in states
                            ]
                            self._prefill(states, slots, prefixes)
                    except Exception as exc:
                        for slot, state in prepared:
                            self._complete_state(state, error=exc)
                            self._release_sequence_slot(slot)
                    else:
                        for slot, state in prepared:
                            if state.finished:
                                self._complete_state(state)
                                self._release_sequence_slot(slot)
                            else:
                                active.append((slot, state))

            if active:
                try:
                    with self._generation_lock:
                        dense_past, dense_offset = self._decode_batch(
                            active,
                            dense_past=dense_past,
                            dense_ids=dense_ids,
                            dense_offset=dense_offset,
                        )
                    dense_ids = [slot for slot, _ in active] if dense_past is not None else None
                except Exception as exc:
                    for slot, state in active:
                        self._complete_state(state, error=exc)
                        self._release_sequence_slot(slot)
                    active.clear()
                    dense_past = None
                    dense_ids = None
                    dense_offset = None
                    continue

                try:
                    for index in range(len(active) - 1, -1, -1):
                        slot, state = active[index]
                        if not state.finished:
                            continue
                        self._complete_state(state)
                        del active[index]
                        self._release_sequence_slot(slot)
                except BaseException as exc:
                    self._fail_active_states(active, exc)
                    raise
                if len(active) != len(dense_ids or []):
                    dense_past = None
                    dense_ids = None
                    dense_offset = None
                continue

            if self.batcher.pending == 0:
                if stopping:
                    break
                try:
                    self.batcher.wait_for_work()
                except BaseException as exc:
                    self._fail_active_states(active, exc)
                    raise
            elif stopping:
                while True:
                    try:
                        pending_state = self.batcher.pop()
                    except BaseException as exc:
                        self._fail_active_states(active, exc)
                        raise
                    if pending_state is None:
                        break
                    self._complete_state(pending_state, error=RuntimeError("scheduler stopped"))
                break
            elif not admitted and not active:
                pending_state = self.batcher.pop()
                if pending_state is not None:
                    self._complete_state(
                        pending_state,
                        error=RuntimeError("request exceeds inference max_total_tokens"),
                    )
