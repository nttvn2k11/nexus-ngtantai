"""Asynchronous CPU-to-device prefetch for the training loop.

``Trainer._train_window`` copies each microbatch to the device right before the
forward pass. On CUDA, that copy runs interleaved between forward/backward steps,
so the next step must wait for it to finish before starting. This module keeps a
background thread copying the next batch on a separate stream; the main loop only
waits on the event of the batch it is about to use, and the copy of the following
batch has already run in parallel.

On CPU there is nothing to overlap, and a copy thread only competes with the
matmul for cores, so the CPU path is pass-through: ``depth=0`` (or a non-CUDA
device) builds no thread.

``transfer`` is an injectable hook: by default it is the stream copy above, and
tests (and paths with custom kernels) can pass a different function without CUDA.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import torch

Transfer = Callable[[Mapping[str, Any], torch.device], Mapping[str, Any]]


def prefetch_to_device(
    batches: Iterable[Mapping[str, Any]],
    device: torch.device | str,
    depth: int = 0,
    *,
    transfer: Transfer | None = None,
) -> Iterator[Mapping[str, Any]]:
    """Wrap a batch iterable, prefetching up to ``depth`` microbatches to the device.

    Returns a generator so ``finally`` closes the thread if the loop ends early
    (``train()`` returns mid-epoch). When prefetch is off, the original iterable is
    passed through unchanged.
    """
    selected = torch.device(device)
    if depth <= 0 or (selected.type != "cuda" and transfer is None):
        yield from batches
        return
    prefetcher = _CudaPrefetcher(batches, selected, depth, transfer=transfer)
    try:
        yield from prefetcher
    finally:
        prefetcher.close()


class _CudaPrefetcher:
    """Background thread + bounded queue + dedicated device stream.

    The producer never hard-blocks: each queue put uses a short timeout and checks
    the stop flag, so ``close()`` from the main thread always exits even if the
    consumer has stopped reading. Both exceptions and end-of-stream signals go
    through the same queue, preserving order with batches.
    """

    def __init__(
        self,
        batches: Iterable[Mapping[str, Any]],
        device: torch.device,
        depth: int,
        *,
        transfer: Transfer | None = None,
    ) -> None:
        self._batches = batches
        self._device = device
        self._depth = max(1, int(depth))
        self._transfer = transfer
        self._queue: queue.Queue[tuple[str, Any, Any]] = queue.Queue(maxsize=self._depth)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._error: BaseException | None = None

    def __iter__(self) -> _CudaPrefetcher:
        return self

    def __next__(self) -> Mapping[str, Any]:
        self._ensure_started()
        while True:
            if self._closed:
                raise StopIteration
            try:
                kind, payload, event = self._queue.get(timeout=0.1)
            except queue.Empty:
                error = self._error
                if error is not None:
                    self._error = None
                    self.close()
                    raise error from None
                thread = self._thread
                if thread is not None and not thread.is_alive():
                    raise StopIteration from None
                continue
            if kind == "error":
                self.close()
                raise payload
            if kind == "end":
                self.close()
                raise StopIteration
            batch = payload
            if event is not None:
                current = torch.cuda.current_stream(self._device)
                current.wait_event(event)
                for value in batch.values():
                    if isinstance(value, torch.Tensor):
                        value.record_stream(current)
            return batch

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(
            target=self._run,
            name="nexus-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        iterator: Iterator[Mapping[str, Any]] | None = None
        try:
            iterator = iter(self._batches)
            if self._transfer is None:
                with torch.cuda.device(self._device):
                    stream = torch.cuda.Stream(device=self._device)
                    for batch in iterator:
                        if self._stop.is_set():
                            break
                        with torch.cuda.stream(stream):
                            moved = _move_batch(batch, self._device)
                            event = torch.cuda.Event()
                            event.record(stream)
                        if not self._put(("batch", moved, event)):
                            break
            else:
                for batch in iterator:
                    if self._stop.is_set():
                        break
                    transferred = self._transfer(batch, self._device)
                    if not self._put(("batch", transferred, None)):
                        break
        except BaseException as error:  # noqa: BLE001
            if not self._stop.is_set():
                self._error = error
                self._put(("error", error, None))
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
            self._put(("end", None, None))

    def _put(self, item: tuple[str, Any, Any]) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def close(self) -> None:
        """Stop the thread, never waiting forever and callable multiple times."""

        if self._closed:
            return
        self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)


def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


__all__ = ["prefetch_to_device"]
