r"""
Covers request-handling branches that the main coverage file misses.

It was split out rather than appended to ``test_cov_inference.py`` so as not to
touch a file that another agent may still be writing. Each test here pushes a
real HTTP request through the ASGI application; none of them inspects internals
to decide what should be asserted.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from inference.server.server import create_app
from model.config import InferenceConfig, ModelConfig, nexusConfig


def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
    )


def _server_config() -> nexusConfig:
    return nexusConfig(model=_small_config(), inference=InferenceConfig())


def _server_tokenizer() -> Any:
    from training.tokenizer import SimpleTokenizer, TokenizerConfig

    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world this is a serving test"])
    return tokenizer


def test_a_queue_that_refuses_the_work_answers_429_and_gives_the_slot_back() -> None:
    r"""
    A full queue is a refusal, not a hang and not a raw asyncio error.

    The slot counter and the queue itself are two separate limits, so a request can
    pass the counter check yet still be refused when the work is handed off.
    That refusal must return 429 instead of letting ``asyncio.QueueFull`` escape,
    and it must give back the slot it took: a leaked slot is invisible in this
    response and surfaces much later as a 429 for a request that should have been
    served.

    """

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=8)
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}

    async def scenario() -> tuple[int, str]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                queue = app.state.request_queue

                def refuse(item: Any) -> None:
                    raise asyncio.QueueFull

                queue.put_nowait = refuse  # type: ignore[method-assign]
                response = await client.post("/v1/completions", json=payload)
                return response.status_code, response.json()["detail"]

    status, detail = asyncio.run(scenario())
    assert status == 429
    assert detail == "completion queue is full"
    assert app.state.outstanding_requests == 0


def test_a_queue_refusal_is_never_reported_as_an_internal_error() -> None:
    r"""
    A refusal must be a 429, not a 500 from an uncaught queue error.

    A client seeing 500 will retry; a client seeing 429 will back off and wait.
    Reporting a full queue as a server-side error turns normal backpressure into
    an outage.

    """

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}

    async def scenario() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):

                def refuse(item: Any) -> None:
                    raise asyncio.QueueFull

                app.state.request_queue.put_nowait = refuse  # type: ignore[method-assign]
                refused = await client.post("/v1/completions", json=payload)
                again = await client.post("/v1/completions", json=payload)
                return refused.status_code, again.status_code

    first, second = asyncio.run(scenario())
    assert first == second == 429
    assert app.state.outstanding_requests == 0
