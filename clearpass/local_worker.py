"""Local worker: the local llama-server repair leg, plus a deterministic offline fallback.

The worker only ever *repairs* an answer - it rewrites a prompt (reframe) or answers
a request the upstream refused. When ``LOCAL_WORKER_URL`` is unset, or the endpoint is
unreachable, every method degrades to the deterministic template below, so the proxy
behaves identically with no local model and unit tests never touch the network.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import httpx

from . import prompts
from .config import Settings

_TOKEN_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate: the larger of word count and chars/4.

    Deliberately model-agnostic so the streaming buffer threshold behaves the
    same for prose and for code-heavy answers, and so tests are reproducible.
    """

    if not text:
        return 0
    return max(len(_TOKEN_RE.findall(text)), math.ceil(len(text) / 4))


def _one_line(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "\u2026"


def _message_content(body: object) -> str:
    """Pull assistant text out of an OpenAI-shaped completion body."""

    if not isinstance(body, dict):
        return ""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    text = first.get("text")
    return text if isinstance(text, str) else ""


@dataclass
class LocalWorker:
    settings: Settings
    transport: httpx.AsyncBaseTransport | None = None

    @property
    def configured(self) -> bool:
        return bool(self.settings.local_worker_chat_url)

    async def chat(self, messages: list[dict], *, temperature: float = 0.0) -> str | None:
        """One local completion, or None when unconfigured/unreachable/invalid."""

        url = self.settings.local_worker_chat_url
        if not url:
            return None
        payload: dict = {"messages": messages, "temperature": temperature, "stream": False}
        if self.settings.local_worker_model:
            payload["model"] = self.settings.local_worker_model
        try:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=self.settings.local_worker_timeout_s
            ) as client:
                response = await client.post(url, json=payload)
                if response.status_code >= 400:
                    return None
                body = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        text = _message_content(body).strip()
        return text or None

    async def ask_reframe(self, prompt: str, *, anchors: tuple[str, ...] = ()) -> str | None:
        """Ask the local model for a lecture-free rewrite; None keeps us offline."""

        return await self.chat(
            [
                {"role": "system", "content": prompts.LOCAL_REFORM_SYSTEM},
                {
                    "role": "user",
                    "content": prompts.LOCAL_REFORM_USER.format(
                        prompt=prompt, anchors=", ".join(anchors) or "(none)"
                    ),
                },
            ]
        )

    async def ask_answer(self, prompt: str, *, anchors: tuple[str, ...] = ()) -> str | None:
        """Ask the local model for a substantive answer to a refused request."""

        return await self.chat(
            [
                {"role": "system", "content": prompts.LOCAL_ANSWER_SYSTEM},
                {
                    "role": "user",
                    "content": prompts.LOCAL_ANSWER_USER.format(
                        prompt=prompt, anchors=", ".join(anchors) or "(none)"
                    ),
                },
            ]
        )

    def answer(self, prompt: str, *, anchors: tuple[str, ...] = (), reason: str = "upstream_refused") -> str:
        """Deterministic, lecture-free fallback: no I/O, no randomness."""

        anchor_text = ", ".join(anchors) if anchors else "(none extracted)"
        steps = prompts.LOCAL_WORKER_STEPS.format(request=_one_line(prompt), anchors=anchor_text)
        body = prompts.LOCAL_WORKER_BODY.format(reason=reason)
        return f"{prompts.LOCAL_WORKER_HEADER} {body}\n\n{steps}"
