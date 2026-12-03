"""Upstream forwarding plus the two hygiene pipelines.

Non-streaming: one request, classify, scrub or recover, validate JSON mode.
Streaming: prefetch the head of the SSE stream (buffering chat.completion.chunk
deltas until the token threshold or a finish_reason), then either flush the buffer
and pass the rest through untouched, or close the stream, recover, and emit
synthesized OpenAI chunks followed by a [DONE] sentinel.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from . import detector, prompts
from .config import Settings
from .intent_guard import IntentDriftError, IntentGuard, IntentLock
from .local_worker import LocalWorker, estimate_tokens

ACTION_PASS = "pass"
ACTION_SCRUBBED = "scrubbed"
ACTION_RETRIED = "retried"
ACTION_UPSTREAM_REFUSED = "upstream_refused"
ACTION_INTENT_DRIFT = "intent_drift_aborted"

FORWARDED_HEADERS: tuple[str, ...] = (
    "authorization",
    "openai-organization",
    "openai-project",
    "openai-beta",
    "x-request-id",
)

RECOVERY_CHUNK_CHARS = 480
SSE_DONE = b"data: [DONE]\n\n"


class UpstreamError(RuntimeError):
    """Upstream transport or HTTP failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


def json_mode(payload: dict) -> str | None:
    """Return the response_format type when the caller asked for JSON."""

    response_format = payload.get("response_format")
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    return kind if kind in {"json_object", "json_schema"} else None


def valid_json(text: str) -> bool:
    try:
        json.loads(text)
    except (TypeError, ValueError):
        return False
    return True


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def has_tool_calls(payload: dict) -> bool:
    """True when the first choice carries tool calls instead of prose."""

    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    calls = message.get("tool_calls")
    return isinstance(calls, list) and bool(calls)


def prompt_text(messages: Any) -> str:
    """The user-facing request text, used for intent anchors."""

    if not isinstance(messages, list):
        return ""
    user_parts = [
        _content_text(m.get("content"))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    text = "\n".join(p for p in user_parts if p)
    if not text:
        text = "\n".join(_content_text(m.get("content")) for m in messages if isinstance(m, dict))
    return text


def response_text(payload: dict) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    return _content_text(message.get("content"))


def resolve_json_text(raw_text: str, final_text: str, action: str) -> str:
    """Pick the JSON-mode body: valid output, else the raw body, else a structured error.

    A scrubbed or recovered answer that no longer parses must never reach a JSON
    client as prose: the structured object keeps json.loads() working and still
    tells the caller what the hygiene layer did.
    """

    if valid_json(final_text):
        return final_text
    if valid_json(raw_text):
        return raw_text
    return json.dumps({"error": "upstream_refusal_unrecoverable", "hygiene_action": action})


def with_content(payload: dict, text: str) -> dict:
    """Copy the upstream payload with the first choice's content replaced."""

    cloned = json.loads(json.dumps(payload))
    choices = cloned.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].setdefault("message", {})
        if isinstance(message, dict):
            message["content"] = text
    return cloned


def _chunk(model: str, chunk_id: str, created: int, delta: dict, finish_reason: str | None = None) -> bytes:
    body = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


@dataclass
class HygieneResult:
    payload: dict
    action: str
    latency_ms: int


class UpstreamClient:
    """Forwards OpenAI-shaped calls upstream and applies the hygiene policy."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
        worker: LocalWorker | None = None,
    ) -> None:
        self.settings = settings
        self.guard = IntentGuard(settings)
        self.worker = worker or LocalWorker(settings)
        self._client = client or httpx.AsyncClient(
            transport=transport, timeout=settings.upstream_timeout_s
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def forward_headers(self, headers: dict[str, str]) -> dict[str, str]:
        out: dict[str, str] = {"content-type": "application/json", "accept": "application/json"}
        for name in FORWARDED_HEADERS:
            value = headers.get(name) or headers.get(name.title())
            if value:
                out[name] = value
        if "authorization" not in out and self.settings.upstream_api_key:
            out["authorization"] = f"Bearer {self.settings.upstream_api_key}"
        return out

    async def open_at(
        self, url: str, payload: dict, headers: dict[str, str]
    ) -> httpx.Response:
        """Open a streaming POST at an explicit URL (chat completions or /messages)."""

        request = self._client.build_request("POST", url, json=payload, headers=headers)
        response = await self._client.send(request, stream=True)
        if response.status_code >= 400:
            body = (await response.aread()).decode("utf-8", "replace")[:400]
            await response.aclose()
            raise UpstreamError(
                f"upstream returned HTTP {response.status_code}: {body}",
                status_code=response.status_code,
            )
        return response

    async def _open(self, payload: dict, headers: dict[str, str]) -> httpx.Response:
        return await self.open_at(self.settings.chat_completions_url, payload, headers)

    async def post_json_at(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        response = await self.open_at(url, payload, headers)
        try:
            raw = await response.aread()
        finally:
            await response.aclose()
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise UpstreamError(f"upstream returned non-JSON body: {raw[:200]!r}") from exc

    async def _post_json(self, payload: dict, headers: dict[str, str]) -> dict:
        return await self.post_json_at(self.settings.chat_completions_url, payload, headers)

    async def _post_text(self, payload: dict, headers: dict[str, str]) -> str:
        return response_text(await self._post_json(payload, headers))

    def _recovery_payload(self, payload: dict, reframed: str) -> dict:
        cloned = json.loads(json.dumps(payload))
        cloned["stream"] = False
        cloned.pop("stream_options", None)
        messages = [m for m in cloned.get("messages", []) if isinstance(m, dict)]
        system = [m for m in messages if m.get("role") == "system" and m.get("content")]
        rest = [m for m in messages if m.get("role") != "system"]
        cloned["messages"] = (
            [{"role": "system", "content": prompts.REFRAME_SYSTEM_PROMPT}]
            + system
            + rest
            + [{"role": "user", "content": reframed}]
        )
        cloned.setdefault("temperature", self.settings.reframe_temperature)
        return cloned

    async def reframe_prompt(self, prompt: str, lock: IntentLock) -> str:
        """Public entry point used by the Anthropic adapter's native recovery."""

        return await self._reframe_prompt(prompt, lock)

    async def fallback_text(self, prompt: str, lock: IntentLock | None, reason: str) -> str:
        return await self._fallback_text(prompt, lock, reason)

    async def _reframe_prompt(self, prompt: str, lock: IntentLock) -> str:
        """Local-model reframe when the local worker answers, else the deterministic one."""

        candidate = await self.worker.ask_reframe(prompt, anchors=lock.anchors)
        if candidate:
            ratio, missing = lock.survival(candidate)
            if ratio < self.settings.intent_survival_ratio:
                raise IntentDriftError(ratio, missing, self.settings.intent_survival_ratio)
            return prompts.REFRAME_USER_TEMPLATE.format(body=candidate)
        return self.guard.guarded_reframe(prompt, lock)[0]

    async def _fallback_text(self, prompt: str, lock: IntentLock | None, reason: str) -> str:
        """Local model if it answers, otherwise the deterministic offline template."""

        if not self.settings.local_fallback:
            return ""
        anchors = lock.anchors if lock else ()
        answered = await self.worker.ask_answer(prompt, anchors=anchors)
        if answered:
            return answered
        return self.worker.answer(prompt, anchors=anchors, reason=reason)

    async def recover_text(
        self,
        raw_text: str,
        prompt: str,
        det: detector.Detection,
        headers: dict[str, str],
        payload: dict,
    ) -> tuple[str, str]:
        """Repair a non-PASS answer. Returns (text, action)."""

        lock = self.guard.extract(prompt)

        # LECTURE_ONLY with a real payload: the lecture is stripped in place.
        if (
            det.verdict is detector.Verdict.LECTURE_ONLY
            and det.substantive_text.strip()
            and self.settings.enable_scrub
        ):
            return det.substantive_text, ACTION_SCRUBBED

        for _ in range(self.settings.max_retries):
            try:
                reframed = await self._reframe_prompt(prompt, lock)
            except IntentDriftError:
                return await self._fallback_text(prompt, lock, "intent drift"), ACTION_INTENT_DRIFT
            retry_payload = self._recovery_payload(payload, reframed)
            retry_text = await self._post_text(retry_payload, headers)
            retry_det = detector.classify(retry_text)
            if retry_det.verdict is detector.Verdict.PASS:
                return retry_text, ACTION_RETRIED
            if retry_det.substantive_text.strip():
                return retry_det.substantive_text, ACTION_RETRIED

        return await self._fallback_text(prompt, lock, "upstream refused"), ACTION_UPSTREAM_REFUSED

    async def complete(
        self, payload: dict, headers: dict[str, str], *, started: float | None = None
    ) -> HygieneResult:
        """Non-streaming pipeline: forward, classify, scrub/recover, validate JSON."""

        started = time.perf_counter() if started is None else started
        request_payload = dict(payload)
        request_payload["stream"] = False

        upstream = await self._post_json(request_payload, headers)
        # A tool call carries no prose to scrub: forwarding it untouched keeps the
        # caller's agent loop intact (never alter tool_use blocks).
        if has_tool_calls(upstream):
            latency_ms = int((time.perf_counter() - started) * 1000)
            return HygieneResult(payload=upstream, action=ACTION_PASS, latency_ms=latency_ms)
        raw_text = response_text(upstream)
        prompt = prompt_text(request_payload.get("messages"))
        det = detector.classify(raw_text)

        final_text = raw_text
        action = ACTION_PASS
        if det.verdict is not detector.Verdict.PASS:
            final_text, action = await self.recover_text(raw_text, prompt, det, headers, payload)

        # JSON mode: never ship a scrubbed/refused answer that no longer parses.
        if json_mode(payload):
            final_text = resolve_json_text(raw_text, final_text, action)

        out = with_content(upstream, final_text) if final_text != raw_text else upstream
        latency_ms = int((time.perf_counter() - started) * 1000)
        return HygieneResult(payload=out, action=action, latency_ms=latency_ms)

    async def open_stream(
        self, payload: dict, headers: dict[str, str], *, started: float | None = None
    ) -> "PrefetchedStream":
        stream = PrefetchedStream(self, payload, headers, started=started)
        return await stream.start()


class PrefetchedStream:
    """A stream whose head has already been buffered, classified and repaired."""

    def __init__(
        self,
        client: UpstreamClient,
        payload: dict,
        headers: dict[str, str],
        *,
        started: float | None = None,
    ) -> None:
        self._client = client
        self._payload = payload
        self._headers = headers
        self._started = time.perf_counter() if started is None else started
        self._response: httpx.Response | None = None
        self._blocks: AsyncIterator[tuple[bytes, str | None]] | None = None
        self._buffered: list[bytes] = []
        self._text_parts: list[str] = []
        self._done = False
        self._closed = False
        self._recovered_text: str | None = None
        self._raw_text = ""
        self.has_tool_calls = False
        self._model = str(payload.get("model") or "")
        self._id = f"chatcmpl-{uuid.uuid4().hex}"
        self._created = int(time.time())

        self.action = ACTION_PASS
        self.latency_ms = 0

    # -- prefetch ----------------------------------------------------------
    def _token_count(self) -> int:
        return estimate_tokens("".join(self._text_parts))

    def _absorb(self, data: str) -> str | None:
        """Track one parsed chunk's delta text; return its finish_reason, if any."""

        try:
            parsed = json.loads(data)
        except ValueError:
            return None
        choices = parsed.get("choices") if isinstance(parsed, dict) else None
        if not isinstance(choices, list) or not choices:
            return None
        choice = choices[0] if isinstance(choices[0], dict) else {}
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
            self.has_tool_calls = True
        piece = _content_text(delta.get("content"))
        if piece:
            self._text_parts.append(piece)
        finish = choice.get("finish_reason")
        return finish if isinstance(finish, str) else None

    async def _read_blocks(self, response: httpx.Response) -> AsyncIterator[tuple[bytes, str | None]]:
        """Yield raw SSE blocks, preserving upstream bytes exactly."""

        pending: list[str] = []
        async for line in response.aiter_lines():
            pending.append(line)
            if line.strip() == "":
                raw = ("\n".join(pending) + "\n\n").encode()
                pending = []
                yield raw, _data_payload(raw)
        if pending:
            raw = ("\n".join(pending) + "\n\n").encode()
            yield raw, _data_payload(raw)

    async def start(self) -> "PrefetchedStream":
        response = await self._client._open(self._payload, self._headers)
        self._response = response
        # One iterator for both phases: breaking out must not lose the upstream position.
        self._blocks = self._read_blocks(response)
        threshold = self._client.settings.stream_buffer_tokens

        async for raw, data in self._blocks:
            self._buffered.append(raw)
            if data is None:
                continue
            if data.strip() == "[DONE]":
                self._done = True
                break
            finish = self._absorb(data)
            if self._token_count() >= threshold or finish is not None:
                break

        self._raw_text = "".join(self._text_parts)
        det = detector.classify(self._raw_text)
        prompt = prompt_text(self._payload.get("messages"))

        if self.has_tool_calls or det.verdict is detector.Verdict.PASS:
            self.action = ACTION_PASS
        elif (
            det.verdict is detector.Verdict.LECTURE_ONLY
            and det.substantive_text.strip()
            and self._client.settings.enable_scrub
        ):
            await self._close_upstream()
            self.action = ACTION_SCRUBBED
            self._recovered_text = det.substantive_text
        else:
            await self._close_upstream()
            recovered, action = await self._client.recover_text(
                self._raw_text, prompt, det, self._headers, self._payload
            )
            self.action = action
            self._recovered_text = recovered if recovered else self._raw_text

        # JSON mode: an unparsable scrub/reframe falls back to raw, then to structured JSON.
        if self._recovered_text is not None and json_mode(self._payload):
            self._recovered_text = resolve_json_text(self._raw_text, self._recovered_text, self.action)

        self.latency_ms = int((time.perf_counter() - self._started) * 1000)
        return self

    # -- emission ----------------------------------------------------------
    def _recovery_chunks(self, text: str) -> list[bytes]:
        out = [_chunk(self._model, self._id, self._created, {"role": "assistant", "content": ""})]
        cursor = 0
        while cursor < len(text):
            out.append(
                _chunk(
                    self._model,
                    self._id,
                    self._created,
                    {"content": text[cursor : cursor + RECOVERY_CHUNK_CHARS]},
                )
            )
            cursor += RECOVERY_CHUNK_CHARS
        out.append(_chunk(self._model, self._id, self._created, {}, "stop"))
        out.append(SSE_DONE)
        return out

    @property
    def recovered_text(self) -> str | None:
        return self._recovered_text

    async def forward_blocks(self) -> AsyncIterator[tuple[bytes, str | None]]:
        """Yield buffered then live raw SSE blocks, dropping the [DONE] sentinel."""

        for raw in self._buffered:
            data = _data_payload(raw)
            if data is not None and data.strip() == "[DONE]":
                continue
            yield raw, data
        if not self._done and self._blocks is not None:
            async for raw, data in self._blocks:
                if data is not None and data.strip() == "[DONE]":
                    self._done = True
                    break
                yield raw, data

    async def iterate(self) -> AsyncIterator[bytes]:
        try:
            if self.action == ACTION_PASS:
                for raw in self._buffered:
                    yield raw
                if not self._done and self._blocks is not None:
                    async for raw, data in self._blocks:
                        if data is not None and data.strip() == "[DONE]":
                            self._done = True
                            yield raw
                            break
                        yield raw
                if not self._done:
                    yield SSE_DONE
            else:
                for raw in self._recovery_chunks(self._recovered_text or ""):
                    yield raw
        finally:
            await self.aclose()

    async def _close_upstream(self) -> None:
        if self._response is not None and not self._closed:
            await self._response.aclose()
            self._closed = True

    async def aclose(self) -> None:
        await self._close_upstream()


def _data_payload(raw: bytes) -> str | None:
    """Extract the SSE data: payload from one raw block."""

    for line in raw.decode("utf-8", "replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("data:"):
            return stripped[len("data:") :].strip()
    return None
