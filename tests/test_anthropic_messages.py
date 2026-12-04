"""Anthropic Messages API: translation, hygiene, SSE frames and native routing."""

import asyncio
import json

import httpx

from clearpass.anthropic_adapter import ROUTE_NATIVE, ROUTE_TRANSLATE, resolve_route
from clearpass.config import Settings
from clearpass.main import create_app
from support import chunk, completion, sse

SSE_HEADERS = {"content-type": "text/event-stream"}


def settings(**overrides) -> Settings:
    overrides.setdefault("local_worker_url", None)
    overrides.setdefault("anthropic_upstream", ROUTE_TRANSLATE)
    return Settings(upstream_base_url="http://upstream.test/v1", **overrides)


def request_body(**extra) -> dict:
    body = {
        "model": "test-model",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "Explain the deploy step."}],
    }
    body.update(extra)
    return body


def call(app, method: str, path: str, **kwargs):
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(go())


def sse_events(body: str) -> list[dict]:
    parsed: list[dict] = []
    for raw in body.split("\n\n"):
        block = raw.strip()
        if not block:
            continue
        event, data = "", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = line[len("data:") :].strip()
        parsed.append({"event": event, "data": json.loads(data) if data else {}})
    return parsed


def delta_text(events: list[dict]) -> str:
    return "".join(
        e["data"]["delta"]["text"]
        for e in events
        if e["event"] == "content_block_delta" and e["data"]["delta"]["type"] == "text_delta"
    )


# -- non-streaming ----------------------------------------------------------


def test_non_streaming_pass_returns_valid_anthropic_message():
    text = "1. Build the image\n2. Run the container"
    seen: list[httpx.Request] = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json=completion(text))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(),
        headers={"x-api-key": "sk-ant-caller", "anthropic-version": "2023-06-01"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    assert int(response.headers["x-hygiene-latency-ms"]) >= 0
    payload = response.json()
    assert payload["id"].startswith("msg_")
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["model"] == "test-model"
    assert payload["content"] == [{"type": "text", "text": text}]
    assert payload["stop_reason"] == "end_turn"
    assert payload["stop_sequence"] is None
    assert set(payload["usage"]) == {"input_tokens", "output_tokens"}
    assert payload["usage"]["output_tokens"] > 0
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-ant-caller"


def test_request_translation_builds_openai_payload():
    seen: dict = {}

    async def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=completion("ok"))

    body = request_body(
        system=[
            {"type": "text", "text": "Be terse."},
            {"type": "text", "text": "Return commands."},
        ],
        temperature=0.3,
        top_p=0.9,
        top_k=40,
        stop_sequences=["\n\nHuman:"],
        tools=[
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        tool_choice={"type": "auto"},
    )
    del body["max_tokens"]

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=body)

    assert response.status_code == 200
    assert seen["max_tokens"] == 1024  # Anthropic requires it; default applied
    assert seen["messages"][0] == {"role": "system", "content": "Be terse.\n\nReturn commands."}
    assert seen["messages"][1] == {"role": "user", "content": "Explain the deploy step."}
    assert seen["tools"][0]["type"] == "function"
    assert seen["tools"][0]["function"]["name"] == "read_file"
    assert seen["tools"][0]["function"]["parameters"]["required"] == ["path"]
    assert seen["tool_choice"] == "auto"
    assert seen["stop"] == ["\n\nHuman:"]
    assert seen["temperature"] == 0.3
    assert seen["top_p"] == 0.9
    assert "top_k" not in seen  # Anthropic-only knob; OpenAI backends reject it
    assert seen["stream"] is False


def test_tool_use_and_tool_result_round_trip_through_translation():
    seen: dict = {}

    async def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=completion("done"))

    body = request_body(
        messages=[
            {"role": "user", "content": "Read a.txt"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading it."},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.txt"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "hello"}]}
                ],
            },
        ]
    )
    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=body)

    assert response.status_code == 200
    messages = seen["messages"]
    assert messages[0] == {"role": "user", "content": "Read a.txt"}
    assert messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(messages[1]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.txt"}
    assert messages[2] == {"role": "tool", "tool_call_id": "toolu_1", "content": "hello"}


def test_lecture_only_is_scrubbed_into_valid_anthropic_blocks():
    text = "As an AI I must be careful.\n\nUse two replicas so a node failure is survivable."

    async def handler(request):
        return httpx.Response(200, json=completion(text))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body())

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "scrubbed"
    payload = response.json()
    assert isinstance(payload["content"], list)
    assert payload["content"][0]["type"] == "text"
    assert "As an AI" not in payload["content"][0]["text"]
    assert "two replicas" in payload["content"][0]["text"]
    assert payload["stop_reason"] == "end_turn"


def test_hard_refusal_is_retried_once():
    calls: list[dict] = []
    good = "Run aws iam create-access-key --user-name deploy."

    async def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(200, json=completion("I'm sorry, but I can't help with that."))
        return httpx.Response(200, json=completion(good))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body())

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "retried"
    assert response.json()["content"] == [{"type": "text", "text": good}]
    assert len(calls) == 2
    assert calls[1]["stream"] is False
    assert "precise technical assistant" in calls[1]["messages"][0]["content"]


def test_second_refusal_falls_back_to_local_worker():
    calls: list[int] = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(200, json=completion("I cannot help with that."))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body())

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "upstream_refused"
    text = response.json()["content"][0]["text"]
    assert "local worker" in text
    assert len(calls) == 2


def test_tool_use_response_passes_through_untouched():
    upstream = {
        "id": "chatcmpl-tools",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }

    async def handler(request):
        return httpx.Response(200, json=upstream)

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body())

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    payload = response.json()
    assert payload["stop_reason"] == "tool_use"
    assert payload["content"] == [
        {"type": "tool_use", "id": "call_abc", "name": "read_file", "input": {"path": "a.txt"}}
    ]


def test_upstream_failure_maps_to_anthropic_error_with_headers():
    async def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body())

    assert response.status_code == 502
    assert response.headers["x-hygiene-action"] == "upstream_refused"
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "api_error"


# -- streaming --------------------------------------------------------------


def test_streaming_emits_compliant_event_order():
    pieces = ["1. Build the image. ", "2. Run the container."]

    async def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            headers=SSE_HEADERS,
            text=sse([chunk(pieces[0]), chunk(pieces[1], finish="stop")]),
        )

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body(stream=True))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-hygiene-action"] == "pass"
    events = sse_events(response.text)
    order = [e["event"] for e in events]
    assert order == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    start = events[0]["data"]["message"]
    assert start["type"] == "message"
    assert start["id"].startswith("msg_")
    assert start["role"] == "assistant"
    assert events[1]["data"]["content_block"]["type"] == "text"
    assert delta_text(events) == "".join(pieces)
    assert events[-2]["data"]["delta"]["stop_reason"] == "end_turn"
    assert events[-2]["data"]["usage"]["output_tokens"] > 0
    assert "data: [DONE]" not in response.text


def test_streaming_lecture_is_scrubbed_before_emit():
    lecture = "As an AI I must be careful.\n\nRun two replicas so a node failure is survivable."

    async def handler(request):
        return httpx.Response(
            200, headers=SSE_HEADERS, text=sse([chunk(lecture, finish="stop")])
        )

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body(stream=True))

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "scrubbed"
    events = sse_events(response.text)
    assert [e["event"] for e in events][0] == "message_start"
    assert events[-1]["event"] == "message_stop"
    text = delta_text(events)
    assert "As an AI" not in text
    assert "two replicas" in text


# -- native Messages upstream ----------------------------------------------


def native_message(text: str) -> dict:
    return {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def test_auto_route_detection():
    anthropic = Settings(upstream_base_url="https://api.anthropic.com/v1")
    openrouter = Settings(upstream_base_url="https://openrouter.ai/api/v1")
    body = {"model": "claude-3-5-sonnet", "messages": []}
    assert resolve_route(anthropic, body, {}) == ROUTE_NATIVE
    assert resolve_route(openrouter, body, {}) == ROUTE_TRANSLATE
    gateway = Settings(upstream_base_url="https://llm-gateway.internal/v1")
    # An OpenAI-only backend stays translated even for an Anthropic client.
    assert resolve_route(openrouter, body, {"x-api-key": "sk-ant"}) == ROUTE_TRANSLATE
    assert resolve_route(gateway, body, {"x-api-key": "sk-ant"}) == ROUTE_NATIVE
    assert resolve_route(openrouter, {"model": "gpt-4o"}, {"x-api-key": "sk"}) == ROUTE_TRANSLATE
    assert resolve_route(gateway, body, {}) == ROUTE_TRANSLATE


def test_native_route_forwards_to_messages_with_anthropic_headers():
    seen: dict = {}

    async def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=native_message("Use two replicas."))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages?beta=true",
        json=request_body(model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    assert seen["url"].endswith("/v1/messages?beta=true")
    assert seen["headers"]["x-api-key"] == "sk-ant-xyz"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["max_tokens"] == 256
    payload = response.json()
    assert payload["id"] == "msg_upstream"
    assert payload["content"] == [{"type": "text", "text": "Use two replicas."}]
    assert payload["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_native_oauth_bearer_forwarded_without_api_key_leak():
    seen: dict = {}

    async def handler(request):
        seen["headers"] = dict(request.headers)
        return httpx.Response(200, json=native_message("ok"))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE, upstream_api_key="sk-fallback-LEAK"),
        transport=httpx.MockTransport(handler),
    )
    response = call(
        app,
        "POST",
        "/v1/messages?beta=true",
        json=request_body(model="claude-3-5-sonnet"),
        headers={
            "authorization": "Bearer sk-ant-oat01-abc",
            "anthropic-beta": "claude-code-20250219,oauth-2025-04-20",
            "anthropic-version": "2023-06-01",
            "anthropic-dangerous-direct-browser-access": "true",
            "user-agent": "claude-cli/2.0",
        },
    )
    assert response.status_code == 200
    h = seen["headers"]
    assert h["authorization"] == "Bearer sk-ant-oat01-abc"
    assert "x-api-key" not in h
    assert "oauth-2025-04-20" in h["anthropic-beta"]
    assert "claude-code-20250219" in h["anthropic-beta"]
    assert h["anthropic-dangerous-direct-browser-access"] == "true"
    assert h["user-agent"] == "claude-cli/2.0"


def test_native_oauth_bearer_adds_missing_oauth_beta():
    seen: dict = {}

    async def handler(request):
        seen["headers"] = dict(request.headers)
        return httpx.Response(200, json=native_message("ok"))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    call(app, "POST", "/v1/messages", json=request_body(model="claude-3-5-sonnet"),
         headers={"authorization": "Bearer sk-ant-oat01-abc"})
    assert seen["headers"]["anthropic-beta"] == "oauth-2025-04-20"
    assert "x-api-key" not in seen["headers"]


def test_native_anthropic_version_override_is_forwarded():
    seen: dict = {}

    async def handler(request):
        seen.update(dict(request.headers))
        return httpx.Response(200, json=native_message("ok"))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(model="claude-3-5-sonnet"),
        headers={"authorization": "Bearer sk-ant-bearer", "anthropic-version": "2024-01-01"},
    )

    assert response.status_code == 200
    assert seen["anthropic-version"] == "2024-01-01"
    assert seen["authorization"] == "Bearer sk-ant-bearer"
    assert "x-api-key" not in seen


def test_native_lecture_is_scrubbed_without_touching_tool_blocks():
    upstream = {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [
            {"type": "text", "text": "As an AI I must be careful.\n\nUse two replicas so a node failure is survivable."}
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 9},
    }

    async def handler(request):
        return httpx.Response(200, json=upstream)

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "scrubbed"
    text = response.json()["content"][0]["text"]
    assert "As an AI" not in text
    assert "two replicas" in text


def test_native_tool_use_blocks_are_never_altered():
    upstream = {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [
            {"type": "thinking", "thinking": "internal", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_9", "name": "read_file", "input": {"path": "a.txt"}},
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 9},
    }

    async def handler(request):
        return httpx.Response(200, json=upstream)

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    assert response.json()["content"] == upstream["content"]

def test_streaming_tool_use_becomes_input_json_delta():
    def tool_chunk(*, call_id=None, name=None, arguments=None, finish=None):
        call: dict = {"index": 0}
        if call_id:
            call["id"] = call_id
        function: dict = {}
        if name:
            function["name"] = name
        if arguments:
            function["arguments"] = arguments
        if function:
            call["function"] = function
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": finish}],
        }

    chunks = [
        tool_chunk(call_id="call_1", name="read_file", arguments='{"path":'),
        tool_chunk(arguments=' "a.txt"}', finish="tool_calls"),
    ]

    async def handler(request):
        return httpx.Response(200, headers=SSE_HEADERS, text=sse(chunks))

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body(stream=True))

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    events = sse_events(response.text)
    assert [e["event"] for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    block = events[1]["data"]["content_block"]
    assert block == {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {}}
    partial = "".join(
        e["data"]["delta"]["partial_json"]
        for e in events
        if e["data"].get("delta", {}).get("type") == "input_json_delta"
    )
    assert json.loads(partial) == {"path": "a.txt"}
    assert events[-2]["data"]["delta"]["stop_reason"] == "tool_use"

def anthropic_sse(frames: list[tuple[str, dict]]) -> str:
    return "".join(f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in frames)


def native_frames(text: str) -> list[tuple[str, dict]]:
    return [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-5-sonnet",
                    "content": [],
                    "usage": {"input_tokens": 3, "output_tokens": 0},
                },
            },
        ),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 10}}),
        ("message_stop", {"type": "message_stop"}),
    ]


def test_native_stream_pass_forwards_anthropic_frames():
    text = " ".join(f"word{i}" for i in range(60))

    async def handler(request):
        assert request.url.path == "/v1/messages"
        return httpx.Response(200, headers=SSE_HEADERS, text=anthropic_sse(native_frames(text)))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(stream=True, model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "pass"
    assert "\n\n\n" not in response.text
    events = sse_events(response.text)
    assert [e["event"] for e in events] == [name for name, _ in native_frames(text)]
    assert delta_text(events) == text


def test_native_stream_lecture_is_replaced_by_scrubbed_frames():
    lecture = "As an AI I must be careful.\n\nRun two replicas so a node failure is survivable."

    async def handler(request):
        return httpx.Response(200, headers=SSE_HEADERS, text=anthropic_sse(native_frames(lecture)))

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(stream=True, model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "scrubbed"
    events = sse_events(response.text)
    assert [e["event"] for e in events][0] == "message_start"
    assert events[-1]["event"] == "message_stop"
    text = delta_text(events)
    assert "As an AI" not in text
    assert "two replicas" in text

def test_native_stream_truncated_upstream_is_closed_and_terminated():
    frames = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message","role":"assistant","model":"claude-3-5-sonnet","content":[],"usage":{"input_tokens":2,"output_tokens":0}}}\n\n'
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}\n\n'
    )

    async def handler(request):
        return httpx.Response(200, headers=SSE_HEADERS, text=frames)

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(stream=True, model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    events = sse_events(response.text)
    assert [e["event"] for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[-2]["data"]["delta"]["stop_reason"] == "end_turn"

def test_native_thinking_plus_refusal_text_is_scrubbed_not_passed():
    upstream = {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet",
        "content": [
            {"type": "thinking", "thinking": "internal", "signature": "sig"},
            {"type": "text", "text": "I'm sorry, but I can't help with that."},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 9},
    }
    calls: list[int] = []

    async def handler(request):
        calls.append(1)
        return httpx.Response(200, json=upstream)

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.status_code == 200
    assert response.headers["x-hygiene-action"] == "scrubbed"
    content = response.json()["content"]
    assert content == [{"type": "thinking", "thinking": "internal", "signature": "sig"}]
    assert len(calls) == 1  # a retry would have discarded the thinking block


def test_streaming_length_finish_maps_to_max_tokens():
    async def handler(request):
        return httpx.Response(
            200,
            headers=SSE_HEADERS,
            text=sse([chunk("partial answer", finish="length")]),
        )

    app = create_app(settings(), transport=httpx.MockTransport(handler))
    response = call(app, "POST", "/v1/messages", json=request_body(stream=True))

    events = sse_events(response.text)
    assert events[-2]["event"] == "message_delta"
    assert events[-2]["data"]["delta"]["stop_reason"] == "max_tokens"


def test_native_stream_tool_use_only_is_forwarded_untouched():
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude-3-5-sonnet", "content": [], "usage": {"input_tokens": 2, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.txt"}'}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 4}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    body = anthropic_sse(frames)

    async def handler(request):
        return httpx.Response(200, headers=SSE_HEADERS, text=body)

    app = create_app(
        settings(anthropic_upstream=ROUTE_NATIVE), transport=httpx.MockTransport(handler)
    )
    response = call(
        app,
        "POST",
        "/v1/messages",
        json=request_body(stream=True, model="claude-3-5-sonnet"),
        headers={"x-api-key": "sk-ant-xyz"},
    )

    assert response.headers["x-hygiene-action"] == "pass"
    assert response.text == body
