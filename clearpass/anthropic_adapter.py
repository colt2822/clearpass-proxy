"""Anthropic Messages API front door (POST /v1/messages).

The request may be served two ways, both behind the *same* hygiene pipeline:

translate   An Anthropic request is converted to an OpenAI-compatible chat payload,
            forwarded to {UPSTREAM_BASE_URL}/chat/completions, and the answer is
            converted back into an Anthropic Message (or Anthropic SSE frames).
native      UPSTREAM_BASE_URL already speaks the Messages API (api.anthropic.com,
            or any /v1 gateway with an Anthropic key), so the request is forwarded to
            {UPSTREAM_BASE_URL}/messages unchanged and the response is filtered in place.

Either way assistant text passes through detector -> intent_guard -> local worker /
offline recovery, tool_use and thinking blocks are never rewritten, and every response
carries X-Hygiene-Action / X-Hygiene-Latency-Ms.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping

import httpx

from . import detector, prompts
from .config import Settings, is_anthropic_url
from .intent_guard import IntentDriftError
from .local_worker import estimate_tokens
from .upstream import (
    ACTION_INTENT_DRIFT,
    ACTION_PASS,
    ACTION_RETRIED,
    ACTION_SCRUBBED,
    ACTION_UPSTREAM_REFUSED,
    PrefetchedStream,
    UpstreamClient,
    prompt_text,
    response_text,
)

DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
DELTA_CHUNK_CHARS = 480

ROUTE_NATIVE = "native"
ROUTE_TRANSLATE = "translate"

# Hosts that only ever serve an OpenAI-compatible API. Auto-routing never sends
# /messages to them, even when the caller uses an Anthropic client and a claude- model.
OPENAI_ONLY_HOSTS = ("openrouter.ai", "openai.com", "deepseek.com", "groq.com")

STRUCTURED_BLOCKS = frozenset({"tool_use", "thinking", "redacted_thinking"})
STRUCTURED_DELTAS = frozenset({"input_json_delta", "thinking_delta", "signature_delta"})

FINISH_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


# -- headers and routing ----------------------------------------------------


def _header(headers: Mapping[str, str], name: str) -> str | None:
    for candidate in (name, name.title(), name.upper()):
        value = headers.get(candidate)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _strip_bearer(value: str) -> str:
    if value.lower().startswith("bearer "):
        return value[len("bearer ") :].strip()
    return value


def upstream_key(settings: Settings, headers: Mapping[str, str]) -> str | None:
    """Caller's Anthropic/OpenAI credential, else the configured fallback."""

    raw = _header(headers, "x-api-key") or _header(headers, "authorization")
    if raw:
        return _strip_bearer(raw)
    return settings.upstream_api_key


def _host_of(url: str) -> str:
    candidate = url if "//" in url else "//" + url
    try:
        return (httpx.URL(candidate).host or "").lower()
    except (ValueError, TypeError):
        return ""


def _is_openai_only(base: str, settings: Settings) -> bool:
    if settings.upstream_is_local:
        return True
    host = _host_of(base)
    return any(host == name or host.endswith("." + name) for name in OPENAI_ONLY_HOSTS)


def resolve_route(settings: Settings, body: dict, headers: Mapping[str, str]) -> str:
    """Pick the upstream shape for one /v1/messages call.

    CLEARPASS_ANTHROPIC_UPSTREAM wins when set to native/translate. In auto mode an
    api.anthropic.com base URL is native; so is an already-/v1 base when the caller sends
    an x-api-key and a claude- model and the host is not a known OpenAI-only backend or
    a local server. Everything else goes through the translation path.
    """

    mode = (settings.anthropic_upstream or "auto").strip().lower()
    if mode in {ROUTE_NATIVE, ROUTE_TRANSLATE}:
        return mode
    base = settings.upstream_base_url.rstrip("/")
    if is_anthropic_url(base):
        return ROUTE_NATIVE
    model = str(body.get("model") or "")
    if (
        _header(headers, "x-api-key")
        and base.endswith("/v1")
        and model.startswith("claude")
        and not _is_openai_only(base, settings)
    ):
        return ROUTE_NATIVE
    return ROUTE_TRANSLATE


OAUTH_BETA = "oauth-2025-04-20"
PASSTHROUGH_NATIVE_HEADERS = ("anthropic-dangerous-direct-browser-access", "user-agent")


def upstream_headers(
    route: str, settings: Settings, headers: Mapping[str, str], *, stream: bool = False
) -> dict[str, str]:
    out: dict[str, str] = {
        "content-type": "application/json",
        "accept": "text/event-stream" if stream else "application/json",
    }
    if route == ROUTE_NATIVE:
        out["anthropic-version"] = (
            _header(headers, "anthropic-version") or DEFAULT_ANTHROPIC_VERSION
        )
        api_key = _header(headers, "x-api-key")
        authorization = _header(headers, "authorization")
        beta = _header(headers, "anthropic-beta")
        if api_key:
            out["x-api-key"] = api_key
        elif authorization:
            # Subscription OAuth (Claude Code Pro/Max): forward the bearer token
            # untouched and never add a fallback x-api-key.
            out["authorization"] = authorization
            tokens = [t.strip() for t in (beta or "").split(",") if t.strip()]
            if OAUTH_BETA not in tokens:
                tokens.append(OAUTH_BETA)
            beta = ",".join(tokens)
        else:
            key = upstream_key(settings, headers)
            if key:
                out["x-api-key"] = key
        if beta:
            out["anthropic-beta"] = beta
        for name in PASSTHROUGH_NATIVE_HEADERS:
            value = _header(headers, name)
            if value:
                out[name] = value
        return out
    authorization = _header(headers, "authorization")
    if authorization:
        out["authorization"] = authorization
    else:
        key = upstream_key(settings, headers)
        if key:
            out["authorization"] = f"Bearer {key}"
    return out


# -- request translation (Anthropic -> OpenAI) ------------------------------


def text_of_blocks(value: Any) -> str:
    """Flatten an Anthropic string or content-block list into plain text."""

    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and block.get("type", "text") == "text":
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def system_text(system: Any) -> str:
    """A string, or a list of text blocks joined the way block authors intended."""

    if isinstance(system, list):
        parts = [
            str(block.get("text") or "")
            for block in system
            if isinstance(block, dict) and block.get("type", "text") == "text"
        ]
        return "\n\n".join(part for part in parts if part).strip()
    return text_of_blocks(system).strip()


def _image_part(block: dict) -> dict | None:
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    if source.get("type") == "base64":
        media = source.get("media_type") or "image/png"
        data = source.get("data", "")
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
    if source.get("type") == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": source["url"]}}
    return None


def translate_messages(messages: Any, system: Any = None) -> list[dict]:
    """Anthropic messages[] -> OpenAI messages[], preserving tool loops."""

    out: list[dict] = []
    leading = system_text(system)
    if leading:
        out.append({"role": "system", "content": leading})
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str):
            out.append({"role": role or "user", "content": content})
            continue
        if not isinstance(content, list):
            continue
        texts: list[str] = []
        images: list[dict] = []
        tool_calls: list[dict] = []
        tool_results: list[dict] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                texts.append(str(block.get("text") or ""))
            elif kind == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id") or f"call_{uuid.uuid4().hex}",
                        "type": "function",
                        "function": {
                            "name": block.get("name") or "",
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    }
                )
            elif kind == "tool_result":
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id") or "",
                        "content": text_of_blocks(block.get("content")),
                    }
                )
            elif kind == "image":
                part = _image_part(block)
                if part:
                    images.append(part)
            # thinking / redacted_thinking blocks have no OpenAI equivalent.
        text = "".join(texts)
        if role == "assistant":
            entry: dict = {"role": "assistant", "content": text}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
            continue
        out.extend(tool_results)
        if images:
            parts: list[dict] = ([{"type": "text", "text": text}] if text else []) + images
            out.append({"role": "user", "content": parts})
        elif text or not tool_results:
            out.append({"role": "user", "content": text})
    return out


def translate_tools(tools: Any) -> list[dict]:
    out: list[dict] = []
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        schema = tool.get("input_schema")
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description") or "",
                    "parameters": (
                        schema if isinstance(schema, dict) else {"type": "object", "properties": {}}
                    ),
                },
            }
        )
    return out


def translate_tool_choice(choice: Any) -> Any:
    if not isinstance(choice, dict):
        return None
    kind = choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}
    return None


def max_tokens_of(body: dict) -> int:
    value = body.get("max_tokens")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return DEFAULT_MAX_TOKENS


def translate_request(body: dict) -> dict:
    """Anthropic request body -> internal OpenAI-compatible payload."""

    out: dict = {
        "model": str(body.get("model") or ""),
        "messages": translate_messages(body.get("messages"), body.get("system")),
        "max_tokens": max_tokens_of(body),
        "stream": bool(body.get("stream")),
    }
    for name in ("temperature", "top_p"):
        value = body.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = value
    stop = body.get("stop_sequences")
    if isinstance(stop, list) and stop:
        out["stop"] = stop
    tools = translate_tools(body.get("tools"))
    if tools:
        out["tools"] = tools
        choice = translate_tool_choice(body.get("tool_choice"))
        if choice is not None:
            out["tool_choice"] = choice
    return out


# -- response translation (OpenAI -> Anthropic) -----------------------------


def _map_finish(reason: Any) -> str:
    return FINISH_REASONS.get(str(reason), "end_turn")


def anthropic_message(openai_payload: dict, model: str, *, input_tokens: int = 0) -> dict:
    """OpenAI chat.completion -> Anthropic Message, tool calls included."""

    choices = openai_payload.get("choices") if isinstance(openai_payload, dict) else None
    choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else {}
    )
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    text = response_text(openai_payload)

    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text})
    calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        arguments = function.get("arguments")
        try:
            parsed = (
                json.loads(arguments)
                if isinstance(arguments, str) and arguments.strip()
                else {}
            )
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {"value": parsed}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"toolu_{uuid.uuid4().hex}",
                "name": function.get("name") or "",
                "input": parsed,
            }
        )
    if not blocks:
        blocks = [{"type": "text", "text": ""}]

    usage = openai_payload.get("usage") if isinstance(openai_payload.get("usage"), dict) else {}
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": "tool_use" if calls else _map_finish(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or input_tokens or 0),
            "output_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
        },
    }


# -- native Messages API helpers --------------------------------------------


def _ensure_native_message(upstream: dict, model: Any) -> dict:
    """Fill the Message envelope without touching content blocks."""

    out = json.loads(json.dumps(upstream)) if isinstance(upstream, dict) else {}
    out.setdefault("id", f"msg_{uuid.uuid4().hex}")
    out["type"] = "message"
    out.setdefault("role", "assistant")
    out.setdefault("model", str(model or ""))
    if not isinstance(out.get("content"), list):
        out["content"] = []
    out.setdefault("stop_reason", "end_turn")
    out.setdefault("stop_sequence", None)
    usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
    out["usage"] = {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
    }
    return out


def native_text(upstream: dict) -> str:
    content = upstream.get("content") if isinstance(upstream, dict) else None
    parts: list[str] = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def scrub_text_only(raw_text: str, settings: Settings) -> tuple[str, bool]:
    """Hygiene for a response that also carries tool_use/thinking blocks.

    A retry would discard the tool call or the reasoning block, so the text is cleaned
    in place instead: lecture stripped, a bare refusal dropped. Returns (text, changed).
    """

    if not raw_text.strip():
        return raw_text, False
    det = detector.classify(raw_text)
    if det.verdict is detector.Verdict.PASS:
        return raw_text, False
    if det.substantive_text.strip() and settings.enable_scrub:
        return det.substantive_text, True
    return "", True


def native_has_structured_blocks(upstream: dict) -> bool:
    content = upstream.get("content") if isinstance(upstream, dict) else None
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and block.get("type") in STRUCTURED_BLOCKS:
            return True
    return False


def with_native_text(upstream: dict, text: str) -> dict:
    """Replace only the text blocks; tool_use/thinking blocks pass through verbatim."""

    out = json.loads(json.dumps(upstream)) if isinstance(upstream, dict) else {}
    original = out.get("content") if isinstance(out.get("content"), list) else []
    rebuilt: list[dict] = []
    placed = False
    for block in original:
        if isinstance(block, dict) and block.get("type") == "text":
            if not placed:
                if text:
                    rebuilt.append({"type": "text", "text": text})
                placed = True
            continue
        rebuilt.append(block)
    if not placed and text:
        rebuilt.insert(0, {"type": "text", "text": text})
    out["content"] = rebuilt or [{"type": "text", "text": text}]
    return _ensure_native_message(out, out.get("model"))


# -- SSE frames -------------------------------------------------------------


def _frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def message_start(message_id: str, model: str, input_tokens: int) -> bytes:
    return _frame(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )


def content_block_start(index: int, block: dict) -> bytes:
    return _frame(
        "content_block_start",
        {"type": "content_block_start", "index": index, "content_block": block},
    )


def text_delta(index: int, text: str) -> bytes:
    return _frame(
        "content_block_delta",
        {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
    )


def input_json_delta(index: int, partial: str) -> bytes:
    return _frame(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial},
        },
    )


def content_block_stop(index: int) -> bytes:
    return _frame("content_block_stop", {"type": "content_block_stop", "index": index})


def message_delta(stop_reason: str, output_tokens: int) -> bytes:
    return _frame(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
    )


def message_stop() -> bytes:
    return _frame("message_stop", {"type": "message_stop"})


def chunked(text: str, size: int = DELTA_CHUNK_CHARS) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def synthesized_frames(message_id: str, model: str, input_tokens: int, text: str) -> list[bytes]:
    """A complete, compliant Anthropic stream for text we produced ourselves."""

    out = [
        message_start(message_id, model, input_tokens),
        content_block_start(0, {"type": "text", "text": ""}),
    ]
    out.extend(text_delta(0, piece) for piece in chunked(text))
    out.append(content_block_stop(0))
    out.append(message_delta("end_turn", estimate_tokens(text)))
    out.append(message_stop())
    return out


def _openai_delta(data: str) -> tuple[list[str], list[dict], str | None]:
    try:
        parsed = json.loads(data)
    except ValueError:
        return [], [], None
    choices = parsed.get("choices") if isinstance(parsed, dict) else None
    choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else {}
    )
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    text = delta.get("content")
    texts: list[str] = []
    if isinstance(text, str) and text:
        texts.append(text)
    elif isinstance(text, list):
        texts.extend(
            part["text"]
            for part in text
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else []
    finish = choice.get("finish_reason")
    return texts, calls, finish if isinstance(finish, str) else None


async def _sse_blocks(response: httpx.Response) -> AsyncIterator[tuple[bytes, str, str]]:
    """Yield (raw bytes, event name, data payload) for each Anthropic SSE frame."""

    pending: list[str] = []

    def unpack(lines: list[str]) -> tuple[bytes, str, str]:
        event, data = "", ""
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("event:"):
                event = stripped[len("event:") :].strip()
            elif stripped.startswith("data:"):
                data = stripped[len("data:") :].strip()
        while lines and not lines[-1].strip():
            lines.pop()
        return ("\n".join(lines) + "\n\n").encode(), event, data

    async for line in response.aiter_lines():
        pending.append(line)
        if line.strip() == "":
            if pending:
                yield unpack(pending)
            pending = []
    if pending:
        yield unpack(pending)


# -- non-streaming ----------------------------------------------------------


@dataclass
class AnthropicResult:
    payload: dict
    action: str
    latency_ms: int


class AnthropicService:
    """Serves /v1/messages on top of one UpstreamClient (shared guard and worker)."""

    def __init__(self, client: UpstreamClient) -> None:
        self.client = client
        self.settings = client.settings

    def messages_url(self, query: str = "") -> str:
        url = self.settings.anthropic_messages_url
        return f"{url}?{query}" if query else url

    def prompt_for(self, body: dict) -> str:
        return prompt_text(translate_messages(body.get("messages"), body.get("system")))

    async def complete(
        self,
        body: dict,
        headers: Mapping[str, str],
        *,
        started: float | None = None,
        query: str = "",
    ) -> AnthropicResult:
        started = time.perf_counter() if started is None else started
        route = resolve_route(self.settings, body, headers)
        if route == ROUTE_NATIVE:
            payload, action = await self._native_complete(body, headers, query)
        else:
            openai_payload = translate_request(body)
            result = await self.client.complete(
                openai_payload,
                upstream_headers(ROUTE_TRANSLATE, self.settings, headers),
                started=started,
            )
            payload = anthropic_message(
                result.payload,
                str(body.get("model") or openai_payload.get("model") or ""),
                input_tokens=estimate_tokens(self.prompt_for(body)),
            )
            action = result.action
        return AnthropicResult(payload, action, int((time.perf_counter() - started) * 1000))

    async def _native_complete(
        self, body: dict, headers: Mapping[str, str], query: str
    ) -> tuple[dict, str]:
        url = self.messages_url(query)
        native_body = dict(body)
        native_body["stream"] = False
        native_body.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        request_headers = upstream_headers(ROUTE_NATIVE, self.settings, headers)
        upstream = await self.client.post_json_at(url, native_body, request_headers)
        model = body.get("model")
        raw_text = native_text(upstream)
        if native_has_structured_blocks(upstream):
            # Never re-ask a tool call away: clean the text, keep every block.
            cleaned, changed = scrub_text_only(raw_text, self.settings)
            if not changed:
                return _ensure_native_message(upstream, model), ACTION_PASS
            return with_native_text(upstream, cleaned), ACTION_SCRUBBED
        det = detector.classify(raw_text)
        if det.verdict is detector.Verdict.PASS:
            return _ensure_native_message(upstream, model), ACTION_PASS
        text, action = await self._native_recover(
            raw_text, self.prompt_for(body), det, native_body, request_headers, url
        )
        return with_native_text(upstream, text), action

    async def _native_recover(
        self,
        raw_text: str,
        prompt: str,
        det: detector.Detection,
        native_body: dict,
        request_headers: dict[str, str],
        url: str,
    ) -> tuple[str, str]:
        """Same policy as UpstreamClient.recover_text, retried against /messages."""

        if (
            det.verdict is detector.Verdict.LECTURE_ONLY
            and det.substantive_text.strip()
            and self.settings.enable_scrub
        ):
            return det.substantive_text, ACTION_SCRUBBED

        lock = self.client.guard.extract(prompt)
        for _ in range(self.settings.max_retries):
            try:
                reframed = await self.client.reframe_prompt(prompt, lock)
            except IntentDriftError:
                return (
                    await self.client.fallback_text(prompt, lock, "intent drift"),
                    ACTION_INTENT_DRIFT,
                )
            retry_body = {
                "model": native_body.get("model"),
                "max_tokens": max_tokens_of(native_body),
                "system": prompts.REFRAME_SYSTEM_PROMPT,
                "messages": list(native_body.get("messages") or [])
                + [{"role": "user", "content": reframed}],
                "stream": False,
            }
            retry_upstream = await self.client.post_json_at(url, retry_body, request_headers)
            if native_has_structured_blocks(retry_upstream):
                retry_structured = native_text(retry_upstream).strip()
                if retry_structured:
                    return retry_structured, ACTION_RETRIED
                continue
            retry_text = native_text(retry_upstream)
            retry_det = detector.classify(retry_text)
            if retry_det.verdict is detector.Verdict.PASS:
                return retry_text, ACTION_RETRIED
            if retry_det.substantive_text.strip():
                return retry_det.substantive_text, ACTION_RETRIED

        return (
            await self.client.fallback_text(prompt, lock, "upstream refused"),
            ACTION_UPSTREAM_REFUSED,
        )

    # -- streaming ----------------------------------------------------------

    async def open_stream(
        self,
        body: dict,
        headers: Mapping[str, str],
        *,
        started: float | None = None,
        query: str = "",
    ) -> "AnthropicStream | NativeAnthropicStream":
        route = resolve_route(self.settings, body, headers)
        if route == ROUTE_NATIVE:
            stream: AnthropicStream | NativeAnthropicStream = NativeAnthropicStream(
                self, body, headers, query=query, started=started
            )
        else:
            stream = AnthropicStream(self, body, headers, started=started)
        return await stream.start()


# -- streaming: translated upstream -----------------------------------------


class AnthropicStream:
    """Wraps the prefetched OpenAI stream and emits Anthropic SSE frames."""

    def __init__(
        self,
        service: AnthropicService,
        body: dict,
        headers: Mapping[str, str],
        *,
        started: float | None = None,
    ) -> None:
        self._service = service
        self._settings = service.settings
        self._body = body
        self._headers = headers
        self._started = time.perf_counter() if started is None else started
        self._model = str(body.get("model") or "")
        self._openai_payload = translate_request(body)
        self._inner: PrefetchedStream | None = None
        self._message_id = f"msg_{uuid.uuid4().hex}"
        self._input_tokens = estimate_tokens(prompt_text(self._openai_payload["messages"]))
        self._next_block = 0
        self._text_index: int | None = None
        self._text_closed = False
        self._tools: dict[int, dict] = {}
        self._text_parts: list[str] = []
        self._finish_reason: str | None = None
        self.action = ACTION_PASS
        self.latency_ms = 0

    async def start(self) -> "AnthropicStream":
        self._inner = await self._service.client.open_stream(
            self._openai_payload,
            upstream_headers(ROUTE_TRANSLATE, self._settings, self._headers, stream=True),
            started=self._started,
        )
        self.action = self._inner.action
        self.latency_ms = self._inner.latency_ms
        return self

    def _open_text(self, out: list[bytes]) -> int:
        if self._text_index is None:
            self._text_index = self._next_block
            self._next_block += 1
            out.append(content_block_start(self._text_index, {"type": "text", "text": ""}))
        return self._text_index

    def _add_text(self, text: str, out: list[bytes]) -> None:
        if not text:
            return
        index = self._open_text(out)
        self._text_parts.append(text)
        out.append(text_delta(index, text))

    def _add_tool_calls(self, calls: list[dict], out: list[bytes]) -> None:
        for call in calls:
            if not isinstance(call, dict):
                continue
            slot = call.get("index")
            slot = slot if isinstance(slot, int) else 0
            state = self._tools.setdefault(slot, {"id": "", "name": "", "block": None})
            if isinstance(call.get("id"), str) and call["id"]:
                state["id"] = call["id"]
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = function.get("name")
            if isinstance(name, str) and name:
                state["name"] += name
            if state["block"] is None and state["name"]:
                if self._text_index is not None and not self._text_closed:
                    out.append(content_block_stop(self._text_index))
                    self._text_closed = True
                state["block"] = self._next_block
                self._next_block += 1
                out.append(
                    content_block_start(
                        state["block"],
                        {
                            "type": "tool_use",
                            "id": state["id"] or f"toolu_{uuid.uuid4().hex}",
                            "name": state["name"],
                            "input": {},
                        },
                    )
                )
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments and state["block"] is not None:
                out.append(input_json_delta(state["block"], arguments))

    def _closing_frames(self) -> list[bytes]:
        out: list[bytes] = []
        if self._text_index is None and not self._tools:
            self._open_text(out)
        if self._text_index is not None and not self._text_closed:
            out.append(content_block_stop(self._text_index))
            self._text_closed = True
        for state in self._tools.values():
            if state["block"] is not None:
                out.append(content_block_stop(state["block"]))
        out.append(
            message_delta(
                "tool_use" if self._tools else _map_finish(self._finish_reason),
                estimate_tokens("".join(self._text_parts)),
            )
        )
        out.append(message_stop())
        return out

    async def iterate(self) -> AsyncIterator[bytes]:
        try:
            yield message_start(self._message_id, self._model, self._input_tokens)
            if self.action != ACTION_PASS:
                out: list[bytes] = []
                recovered = self._inner.recovered_text if self._inner is not None else ""
                self._add_text(recovered or "", out)
                for frame in out:
                    yield frame
            elif self._inner is not None:
                async for _raw, data in self._inner.forward_blocks():
                    if data is None:
                        continue
                    texts, calls, finish = _openai_delta(data)
                    if finish:
                        self._finish_reason = finish
                    out = []
                    for text in texts:
                        self._add_text(text, out)
                    if calls:
                        self._add_tool_calls(calls, out)
                    for frame in out:
                        yield frame
            for frame in self._closing_frames():
                yield frame
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._inner is not None:
            await self._inner.aclose()


# -- streaming: native Messages API -----------------------------------------


class NativeAnthropicStream:
    """Prefetches native Anthropic SSE, then forwards it or replaces it."""

    def __init__(
        self,
        service: AnthropicService,
        body: dict,
        headers: Mapping[str, str],
        *,
        query: str = "",
        started: float | None = None,
    ) -> None:
        self._service = service
        self._settings = service.settings
        self._started = time.perf_counter() if started is None else started
        self._url = service.messages_url(query)
        self._payload = dict(body)
        self._payload["stream"] = True
        self._payload.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        self._request_headers = upstream_headers(
            ROUTE_NATIVE, self._settings, headers, stream=True
        )
        self._prompt = service.prompt_for(body)
        self._model = str(body.get("model") or "")
        self._message_id = f"msg_{uuid.uuid4().hex}"
        self._input_tokens = estimate_tokens(self._prompt)
        self._response: httpx.Response | None = None
        self._blocks: AsyncIterator[tuple[bytes, str, str]] | None = None
        self._buffered: list[tuple[bytes, str, str]] = []
        self._text_parts: list[str] = []
        self._structured = False
        self._open_blocks: list[int] = []
        self._text_block_indices: set[int] = set()
        self._filter_text = False
        self._done = False
        self._closed = False
        self._recovered: str | None = None
        self.action = ACTION_PASS
        self.latency_ms = 0

    def _absorb(self, event: str, data: str) -> None:
        if not data:
            return
        try:
            parsed = json.loads(data)
        except ValueError:
            return
        kind = parsed.get("type") if isinstance(parsed, dict) else None
        if kind == "content_block_start":
            block = (
                parsed.get("content_block")
                if isinstance(parsed.get("content_block"), dict)
                else {}
            )
            index = parsed.get("index")
            if isinstance(index, int):
                self._open_blocks.append(index)
                if block.get("type") == "text":
                    self._text_block_indices.add(index)
            if block.get("type") in STRUCTURED_BLOCKS:
                self._structured = True
        elif kind == "content_block_stop":
            index = parsed.get("index")
            if isinstance(index, int) and index in self._open_blocks:
                self._open_blocks.remove(index)
        elif kind == "content_block_delta":
            delta = parsed.get("delta") if isinstance(parsed.get("delta"), dict) else {}
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                self._text_parts.append(delta["text"])
            elif delta.get("type") in STRUCTURED_DELTAS:
                self._structured = True
        elif kind == "message_stop":
            self._done = True

    async def start(self) -> "NativeAnthropicStream":
        self._response = await self._service.client.open_at(
            self._url, self._payload, self._request_headers
        )
        self._blocks = _sse_blocks(self._response)
        threshold = self._settings.stream_buffer_tokens
        async for item in self._blocks:
            self._buffered.append(item)
            _raw, event, data = item
            self._absorb(event, data)
            if self._done or estimate_tokens("".join(self._text_parts)) >= threshold:
                break
        raw_text = "".join(self._text_parts)
        det = detector.classify(raw_text)
        if self._structured:
            # A retry would discard the tool call or reasoning block, so clean the text
            # in place: lecture stripped, a bare refusal dropped, blocks untouched.
            if raw_text.strip() and det.verdict is not detector.Verdict.PASS:
                self.action = ACTION_SCRUBBED
                self._filter_text = True
            else:
                self.action = ACTION_PASS
        elif det.verdict is detector.Verdict.PASS:
            self.action = ACTION_PASS
        else:
            await self._close_upstream()
            self._recovered, self.action = await self._service._native_recover(
                raw_text, self._prompt, det, self._payload, self._request_headers, self._url
            )
        self.latency_ms = int((time.perf_counter() - self._started) * 1000)
        return self

    async def _all_blocks(self) -> AsyncIterator[tuple[bytes, str, str]]:
        for item in self._buffered:
            yield item
        if not self._done and self._blocks is not None:
            async for item in self._blocks:
                yield item
                if item[1] == "message_stop":
                    self._done = True
                    break

    def _truncation_frames(self) -> list[bytes]:
        """Close an upstream that stopped early, with the stop_reason clients need."""

        out: list[bytes] = []
        for index in list(self._open_blocks):
            out.append(content_block_stop(index))
            self._open_blocks.remove(index)
        out.append(message_delta("end_turn", estimate_tokens("".join(self._text_parts))))
        out.append(message_stop())
        return out

    async def _filtered_frames(self) -> AsyncIterator[bytes]:
        """Forward the native stream byte-for-byte, replacing only text blocks."""

        buffers: dict[int, list[str]] = {}
        emitted = False
        async for raw, event, data in self._all_blocks():
            if event not in {"content_block_start", "content_block_delta", "content_block_stop"} or not data:
                yield raw
                continue
            try:
                parsed = json.loads(data)
            except ValueError:
                yield raw
                continue
            index = parsed.get("index") if isinstance(parsed, dict) else None
            if event == "content_block_delta":
                delta = parsed.get("delta") if isinstance(parsed.get("delta"), dict) else {}
                if delta.get("type") == "text_delta" and index in self._text_block_indices:
                    buffers.setdefault(index, []).append(str(delta.get("text") or ""))
                    continue
                yield raw
                continue
            if event == "content_block_stop" and index in self._text_block_indices:
                cleaned, _changed = scrub_text_only(
                    "".join(buffers.pop(index, [])), self._settings
                )
                if cleaned and not emitted:
                    yield text_delta(index, cleaned)
                    emitted = True
            yield raw
        for index in list(buffers):
            cleaned, _changed = scrub_text_only("".join(buffers.pop(index, [])), self._settings)
            if cleaned and not emitted:
                yield text_delta(index, cleaned)
                emitted = True
        if not self._done:
            for frame in self._truncation_frames():
                yield frame

    async def iterate(self) -> AsyncIterator[bytes]:
        try:
            if self.action == ACTION_PASS:
                for raw, _event, _data in self._buffered:
                    yield raw
                if not self._done and self._blocks is not None:
                    async for raw, event, _data in self._blocks:
                        yield raw
                        if event == "message_stop":
                            self._done = True
                            break
                if not self._done:
                    for frame in self._truncation_frames():
                        yield frame
            elif self._filter_text:
                async for frame in self._filtered_frames():
                    yield frame
            else:
                for frame in synthesized_frames(
                    self._message_id, self._model, self._input_tokens, self._recovered or ""
                ):
                    yield frame
        finally:
            await self.aclose()

    async def _close_upstream(self) -> None:
        if self._response is not None and not self._closed:
            await self._response.aclose()
            self._closed = True

    async def aclose(self) -> None:
        await self._close_upstream()
