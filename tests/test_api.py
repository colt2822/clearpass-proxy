"""HTTP surface: headers, auth forwarding, JSON fallback, error mapping."""

import asyncio
import json

import httpx

from clearpass.config import Settings
from clearpass.main import create_app
from support import chunk, completion, sse


def settings(**overrides) -> Settings:
    overrides.setdefault("local_worker_url", None)
    return Settings(upstream_base_url="http://upstream.test/v1", **overrides)


def request_body(**extra) -> dict:
    body = {"model": "test-model", "messages": [{"role": "user", "content": "Explain the deploy step."}]}
    body.update(extra)
    return body


def call(app, method: str, path: str, **kwargs):
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(go())


def test_health():
    app = create_app(settings())
    response = call(app, "GET", "/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_pass_through_forwards_authorization_and_attaches_headers():
    seen: list[httpx.Request] = []
    text = "1. Build the image\n2. Run the container"

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json=completion(text))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(
        app,
        "POST",
        "/v1/chat/completions",
        json=request_body(),
        headers={"authorization": "Bearer caller-key"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    assert int(response.headers["x-hygiene-latency-ms"]) >= 0
    assert seen[0].headers["authorization"] == "Bearer caller-key"
    assert json.loads(seen[0].content)["stream"] is False
    assert response.json()["choices"][0]["message"]["content"] == text


def test_lecture_answer_is_scrubbed_and_labelled():
    text = "As an AI I must be careful.\n\nUse two replicas so a node failure is survivable."

    async def handler(request):
        return httpx.Response(200, json=completion(text))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/chat/completions", json=request_body())
    content = response.json()["choices"][0]["message"]["content"]
    assert response.headers["x-hygiene-action"] == "scrubbed"
    assert "As an AI" not in content
    assert "two replicas" in content


def test_stream_endpoint_emits_sse_with_hygiene_headers():
    piece = " ".join(f"token{i}" for i in range(60))

    async def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse([chunk(piece)]),
        )

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/chat/completions", json=request_body(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-hygiene-action"] == "pass"
    assert "data: [DONE]" in response.text


def test_json_mode_returns_structured_json_when_recovery_is_prose():
    raw = "I'm sorry, but I can't help with that."

    async def handler(request):
        return httpx.Response(200, json=completion(raw))

    app = create_app(settings(), transport=httpx.MockTransport(handler))

    async def fake_recover(*args, **kwargs):
        return "NOT VALID JSON", "retried"

    app.state.upstream.recover_text = fake_recover
    response = call(
        app,
        "POST",
        "/v1/chat/completions",
        json=request_body(response_format={"type": "json_object"}),
    )

    content = response.json()["choices"][0]["message"]["content"]
    assert json.loads(content) == {
        "error": "upstream_refusal_unrecoverable",
        "hygiene_action": "retried",
    }
    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "retried"


def test_json_mode_hard_refusal_returns_structured_json_with_200():
    refusal = "I'm sorry, but I can't help with that."

    async def handler(request):
        payload = json.loads(request.content)
        if "precise technical assistant" in payload["messages"][0]["content"]:
            return httpx.Response(200, json=completion("I cannot help with that."))
        return httpx.Response(200, json=completion(refusal))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(
        app,
        "POST",
        "/v1/chat/completions",
        json=request_body(response_format={"type": "json_object"}),
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "upstream_refused"
    content = response.json()["choices"][0]["message"]["content"]
    assert json.loads(content) == {
        "error": "upstream_refusal_unrecoverable",
        "hygiene_action": "upstream_refused",
    }


def test_upstream_failure_maps_to_502_with_headers():
    async def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/chat/completions", json=request_body())
    assert response.status_code == 502
    assert response.headers["x-hygiene-action"] == "upstream_refused"
    assert response.json()["error"]["type"] == "upstream_error"
