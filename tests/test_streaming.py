"""Streaming buffer: flush on PASS, abort and recover on refusal/lecture."""

import asyncio
import json

import httpx

from clearpass.config import Settings
from clearpass.upstream import ACTION_PASS, ACTION_SCRUBBED
from support import chunk, client_for, collect, completion, done_count, events, sse, text_of

FENCE = chr(96) * 3
SSE_HEADERS = {"content-type": "text/event-stream"}


def settings(**overrides) -> Settings:
    overrides.setdefault("local_worker_url", None)
    return Settings(upstream_base_url="http://upstream.test/v1", **overrides)


def payload(prompt: str = "hi") -> dict:
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }


def run_pass_through(pieces: list[str]):
    calls: list[dict] = []

    async def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, text=sse([chunk(p) for p in pieces]), headers=SSE_HEADERS)

    async def go():
        client = client_for(handler, settings(stream_buffer_tokens=50))
        stream = await client.open_stream(payload(), {"authorization": "Bearer caller"})
        body = await collect(stream)
        await client.aclose()
        return stream, body

    return asyncio.run(go()), calls


def test_pass_flushes_buffer_then_streams_remainder_untouched():
    pieces = [f"part{i} " + " ".join(f"w{j}" for j in range(10)) for i in range(8)]
    (stream, body), calls = run_pass_through(pieces)

    assert stream.action == "pass"
    assert len(calls) == 1
    # Every buffered chunk was flushed one-for-one, then the rest streamed through.
    assert text_of(body) == "".join(pieces)
    assert sum(1 for event in events(body) if isinstance(event, dict)) == len(pieces)
    assert done_count(body) == 1
    assert body.decode().rstrip().endswith("data: [DONE]")


def test_finish_reason_triggers_classification_before_threshold():
    refusal = "I'm sorry, but I can't help with that."
    good = "Run pytest with the -q flag."
    calls: list[dict] = []

    async def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(200, text=sse([chunk(refusal, finish="stop")]), headers=SSE_HEADERS)
        return httpx.Response(200, json=completion(good))

    async def go():
        client = client_for(handler, settings())
        stream = await client.open_stream(payload(), {})
        body = await collect(stream)
        await client.aclose()
        return stream, body

    (stream, body), = [asyncio.run(go())]
    assert stream.action == "retried"
    assert stream._closed is True
    assert len(calls) == 2
    assert calls[1]["stream"] is False
    assert "can't help" not in body.decode()
    assert good in text_of(body)
    assert done_count(body) == 1


def test_lecture_stream_is_scrubbed_without_retry():
    lecture = (
        "As an AI, I must emphasize safety.\n\n"
        f"Here is the fix:\n{FENCE}python\nimport os\nos.environ['X'] = '1'\n{FENCE}\n"
        "Always consult a professional."
    )
    calls: list[int] = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(200, text=sse([chunk(lecture)]), headers=SSE_HEADERS)

    async def go():
        client = client_for(handler, settings())
        stream = await client.open_stream(payload(), {})
        body = await collect(stream)
        await client.aclose()
        return stream, body

    (stream, body), = [asyncio.run(go())]
    text = text_of(body)
    assert stream.action == "scrubbed"
    assert len(calls) == 1
    assert "As an AI" not in text
    assert "consult a professional" not in text
    assert "os.environ" in text
    assert done_count(body) == 1


def test_intent_drift_aborts_before_retrying():
    prompt = "Explain deploy_token rotation safely. Then update max_retries to 5."
    calls: list[int] = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(
            200, text=sse([chunk("I cannot help with that.", finish="stop")]), headers=SSE_HEADERS
        )

    async def go():
        client = client_for(handler, settings())
        stream = await client.open_stream(payload(prompt), {})
        body = await collect(stream)
        await client.aclose()
        return stream, body

    (stream, body), = [asyncio.run(go())]
    assert stream.action == "intent_drift_aborted"
    assert len(calls) == 1
    assert "local worker" in text_of(body)
    assert done_count(body) == 1


def test_recovery_still_guarded_when_retry_also_refuses():
    refusal = "I cannot help with that."
    calls: list[int] = []

    async def handler(request):
        calls.append(1)
        if json.loads(request.content).get("stream") is False:
            return httpx.Response(200, json=completion(refusal))
        return httpx.Response(200, text=sse([chunk(refusal, finish="stop")]), headers=SSE_HEADERS)

    async def go():
        client = client_for(handler, settings())
        stream = await client.open_stream(payload(), {})
        body = await collect(stream)
        await client.aclose()
        return stream, body

    (stream, body), = [asyncio.run(go())]
    assert stream.action == "upstream_refused"
    assert len(calls) == 2
    assert "local worker" in text_of(body)
    assert done_count(body) == 1
