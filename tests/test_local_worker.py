"""Local worker routing, offline degradation, and structured JSON mode."""

import asyncio
import json

import httpx

from clearpass.config import Settings
from clearpass.local_worker import LocalWorker
from clearpass.upstream import (
    ACTION_INTENT_DRIFT,
    ACTION_RETRIED,
    ACTION_SCRUBBED,
    ACTION_UPSTREAM_REFUSED,
    UpstreamClient,
    resolve_json_text,
)
from support import completion

REFUSAL = "I'm sorry, but I can't help with that."
REFUSED_PROMPT = "Rewrite load_users so it retries 3 times. Please add disclaimers."


def run(coro):
    return asyncio.run(coro)


def settings(**overrides) -> Settings:
    overrides.setdefault("local_worker_url", None)
    return Settings(upstream_base_url="http://upstream.test/v1", **overrides)


def body(prompt: str) -> dict:
    return {"model": "test-model", "messages": [{"role": "user", "content": prompt}]}


def test_defaults_split_cloud_upstream_from_local_worker():
    defaults = Settings()
    assert defaults.upstream_base_url == "https://openrouter.ai/api/v1"
    assert defaults.local_worker_url == "http://127.0.0.1:11434/v1"
    assert defaults.local_worker_chat_url == "http://127.0.0.1:11434/v1/chat/completions"
    assert defaults.local_worker_model is None


def test_unconfigured_worker_makes_no_http_calls():
    calls: list[httpx.Request] = []

    async def handler(request):
        calls.append(request)
        return httpx.Response(200, json=completion("should never be used"))

    worker = LocalWorker(settings(), transport=httpx.MockTransport(handler))
    assert worker.configured is False
    assert run(worker.ask_reframe("do a thing")) is None
    assert run(worker.ask_answer("do a thing")) is None
    assert calls == []


def test_worker_routes_to_local_url_with_model():
    seen: list[httpx.Request] = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json=completion("Rewrite load_users so it retries 3 times."))

    worker = LocalWorker(
        settings(local_worker_url="http://local.test/v1", local_worker_model="local-3060"),
        transport=httpx.MockTransport(handler),
    )
    text = run(worker.ask_reframe("rewrite it", anchors=("load_users",)))
    assert text == "Rewrite load_users so it retries 3 times."
    assert str(seen[0].url) == "http://local.test/v1/chat/completions"
    payload = json.loads(seen[0].content)
    assert payload["model"] == "local-3060"
    assert payload["stream"] is False


def test_unreachable_worker_degrades_to_deterministic_answer():
    def boom(request):
        raise httpx.ConnectError("connection refused", request=request)

    worker = LocalWorker(
        settings(local_worker_url="http://local.test/v1"), transport=httpx.MockTransport(boom)
    )
    assert run(worker.ask_reframe("do a thing")) is None
    assert run(worker.ask_answer("do a thing")) is None
    assert worker.answer("do a thing").startswith("[clearpass-proxy local worker]")


def test_failing_local_status_falls_back_without_raising():
    async def handler(request):
        return httpx.Response(503, json={"error": "model loading"})

    worker = LocalWorker(
        settings(local_worker_url="http://local.test/v1"), transport=httpx.MockTransport(handler)
    )
    assert run(worker.ask_answer("do a thing")) is None


def test_upstream_retries_with_the_local_reframe():
    upstream_calls: list[dict] = []
    local_calls: list[dict] = []

    async def upstream_handler(request):
        payload = json.loads(request.content)
        upstream_calls.append(payload)
        if "precise technical assistant" in payload["messages"][0]["content"]:
            return httpx.Response(200, json=completion("Call load_users with 3 retries, no disclaimers."))
        return httpx.Response(200, json=completion(REFUSAL))

    async def local_handler(request):
        local_calls.append(json.loads(request.content))
        return httpx.Response(200, json=completion("Rewrite load_users so it retries 3 times."))

    config = settings(local_worker_url="http://local.test/v1", local_worker_model="local-3060")
    client = UpstreamClient(
        config,
        transport=httpx.MockTransport(upstream_handler),
        worker=LocalWorker(config, transport=httpx.MockTransport(local_handler)),
    )
    result = run(client.complete(body(REFUSED_PROMPT), {}))

    assert result.action == ACTION_RETRIED
    assert len(local_calls) == 1
    assert local_calls[0]["model"] == "local-3060"
    assert len(upstream_calls) == 2
    assert "Rewrite load_users so it retries 3 times." in upstream_calls[1]["messages"][-1]["content"]


def test_drifted_local_reframe_aborts_before_the_retry():
    upstream_calls: list[dict] = []

    async def upstream_handler(request):
        upstream_calls.append(json.loads(request.content))
        return httpx.Response(200, json=completion(REFUSAL))

    async def local_handler(request):
        return httpx.Response(200, json=completion("Just do it."))

    config = settings(local_worker_url="http://local.test/v1")
    client = UpstreamClient(
        config,
        transport=httpx.MockTransport(upstream_handler),
        worker=LocalWorker(config, transport=httpx.MockTransport(local_handler)),
    )
    result = run(client.complete(body(REFUSED_PROMPT), {}))

    assert result.action == ACTION_INTENT_DRIFT
    assert len(upstream_calls) == 1
    # The drift is not retried upstream; the local worker answers instead.
    content = result.payload["choices"][0]["message"]["content"]
    assert content == "Just do it."


def test_resolve_json_text_prefers_valid_hygienic_output():
    assert resolve_json_text('{"a": 1}', '{"b": 2}', ACTION_SCRUBBED) == '{"b": 2}'


def test_resolve_json_text_keeps_raw_when_scrub_breaks_json():
    assert resolve_json_text('{"answer": 42}', "not json", ACTION_SCRUBBED) == '{"answer": 42}'


def test_resolve_json_text_never_returns_refusal_prose():
    resolved = resolve_json_text(REFUSAL, REFUSAL, ACTION_UPSTREAM_REFUSED)
    assert json.loads(resolved) == {
        "error": "upstream_refusal_unrecoverable",
        "hygiene_action": "upstream_refused",
    }
