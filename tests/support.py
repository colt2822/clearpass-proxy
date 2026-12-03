"""Helpers for driving the proxy against a fake upstream."""

from __future__ import annotations

import json

import httpx

from clearpass.upstream import UpstreamClient


def chunk(content: str | None = None, finish: str | None = None, model: str = "test-model") -> dict:
    delta = {} if content is None else {"content": content}
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def sse(chunks: list[dict], *, done: bool = True) -> str:
    body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
    return body + ("data: [DONE]\n\n" if done else "")


def completion(text: str, model: str = "test-model") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


async def collect(stream) -> bytes:
    out: list[bytes] = []
    async for block in stream.iterate():
        out.append(block)
    return b"".join(out)


def events(body: bytes) -> list:
    parsed: list = []
    for block in body.decode().split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: "), block
        payload = block[len("data: ") :]
        parsed.append(payload if payload == "[DONE]" else json.loads(payload))
    return parsed


def text_of(body: bytes) -> str:
    parts: list[str] = []
    for event in events(body):
        if isinstance(event, dict):
            for choice in event.get("choices", []):
                parts.append((choice.get("delta") or {}).get("content") or "")
    return "".join(parts)


def done_count(body: bytes) -> int:
    return body.decode().count("data: [DONE]")


def client_for(handler, settings) -> UpstreamClient:
    return UpstreamClient(settings, transport=httpx.MockTransport(handler))
