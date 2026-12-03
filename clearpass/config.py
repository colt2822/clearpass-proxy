"""Runtime configuration, loaded once from the environment."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import Mapping
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# First non-empty value wins. UPSTREAM_API_KEY is the explicit override, the
# provider-specific names let an existing shell/.env drive the proxy unchanged.
API_KEY_ENV_VARS: tuple[str, ...] = (
    "UPSTREAM_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
)

# Upstreams that run on this box (llama-server, a CLI bridge, vLLM, ...) do not
# need a real credential: an empty or dummy key is fine there.
LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_TRAILING_SLASHES = re.compile(r"/+$")
_DUPLICATE_VERSION = re.compile(r"(/v\d+)\1(?=/|$)")

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_str(name: str, default: str | None) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw or None


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name, None)
    return default if raw is None else float(raw)


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name, None)
    return default if raw is None else int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name, None)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def is_anthropic_url(url: str | None) -> bool:
    """True when *url* points at the Anthropic Messages API host itself."""

    if not url:
        return False
    candidate = url.strip()
    if "//" not in candidate:
        candidate = "//" + candidate
    try:
        host = urlsplit(candidate).hostname
    except ValueError:
        return False
    return bool(host) and host.lower().endswith("anthropic.com")


def is_local_url(url: str | None) -> bool:
    """True when *url* points at this machine (127.0.0.1 / ::1 / localhost)."""

    if not url:
        return False
    candidate = url.strip()
    if not candidate:
        return False
    if "//" not in candidate:
        candidate = "//" + candidate
    try:
        host = urlsplit(candidate).hostname
    except ValueError:
        return False
    if not host:
        return False
    lowered = host.lower()
    return lowered in LOCAL_HOSTS or lowered.startswith("127.")


def normalize_base_url(url: str | None) -> str:
    """Strip whitespace/trailing slashes and collapse duplicated /v1 segments.

    ``http://127.0.0.1:8089/v1/`` and ``http://127.0.0.1:8089/v1/v1`` both
    become ``http://127.0.0.1:8089/v1`` so ``chat_completions_url`` never emits
    ``/v1/v1/chat/completions``.
    """

    value = (url or "").strip()
    if not value:
        return ""
    value = _TRAILING_SLASHES.sub("", value)
    while True:
        collapsed = _DUPLICATE_VERSION.sub(r"\1", value)
        if collapsed == value:
            break
        value = collapsed
    return _TRAILING_SLASHES.sub("", value)


def resolve_api_key(env: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    """Return (key, env-var-name) using the generic provider order."""

    source = os.environ if env is None else env
    for name in API_KEY_ENV_VARS:
        value = (source.get(name) or "").strip()
        if value:
            return value, name
    return None, ""


class Settings(BaseModel):
    """Everything the proxy needs; every field is overridable by env var."""

    # Primary (cloud or local) API; overridable with UPSTREAM_BASE_URL.
    upstream_base_url: str = DEFAULT_BASE_URL
    upstream_api_key: str | None = None
    # Which env var supplied the key ("UPSTREAM_API_KEY", "OPENAI_API_KEY", ...).
    upstream_api_key_source: str | None = None
    upstream_timeout_s: float = Field(default=180.0, gt=0)

    # Local llama-server used only for scrub/reframe/answer repair. Unset or
    # unreachable means "stay deterministic": no local calls are made at all.
    local_worker_url: str | None = "http://127.0.0.1:11434/v1"
    local_worker_model: str | None = None
    local_worker_timeout_s: float = Field(default=20.0, gt=0)

    # Streaming prefetch window.
    stream_buffer_tokens: int = Field(default=50, ge=1)

    # Intent lock: minimum share of anchors that must survive the reframe.
    intent_survival_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    max_retries: int = Field(default=1, ge=0, le=1)

    # Recovery knobs.
    enable_scrub: bool = True
    local_fallback: bool = True
    reframe_temperature: float = 0.2

    # /v1/messages upstream mode: "auto" (detect), "native" (Anthropic
    # Messages API) or "translate" (an OpenAI-compatible upstream).
    anthropic_upstream: str = "auto"

    host: str = "127.0.0.1"
    port: int = 8088
    log_level: str = "info"

    @field_validator("upstream_base_url")
    @classmethod
    def _normalise_base_url(cls, value: str) -> str:
        return normalize_base_url(value) or DEFAULT_BASE_URL

    @field_validator("anthropic_upstream")
    @classmethod
    def _normalise_anthropic_upstream(cls, value: str) -> str:
        lowered = (value or "auto").strip().lower()
        if lowered not in {"auto", "native", "translate"}:
            raise ValueError(f"anthropic_upstream must be auto, native or translate, got {value!r}")
        return lowered

    @field_validator("local_worker_url")
    @classmethod
    def _normalise_local_worker_url(cls, value: str | None) -> str | None:
        return normalize_base_url(value) or None

    @model_validator(mode="after")
    def _check_upstream_key(self) -> "Settings":
        if self.upstream_api_key:
            return self
        if self.upstream_is_local:
            logger.info(
                "UPSTREAM_BASE_URL=%s is local; no upstream API key required",
                self.upstream_base_url,
            )
            return self
        logger.warning(
            "No upstream API key found for %s. Set one of %s (an empty/dummy key "
            "is only accepted for 127.0.0.1/localhost upstreams).",
            self.upstream_base_url,
            ", ".join(API_KEY_ENV_VARS),
        )
        return self

    @property
    def upstream_is_local(self) -> bool:
        return is_local_url(self.upstream_base_url)

    @classmethod
    def from_env(cls) -> "Settings":
        api_key, key_source = resolve_api_key()
        return cls(
            upstream_base_url=_env_str("UPSTREAM_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL,
            upstream_api_key=api_key,
            upstream_api_key_source=key_source or None,
            upstream_timeout_s=_env_float("UPSTREAM_TIMEOUT_S", 180.0),
            # An empty LOCAL_WORKER_URL disables the local worker entirely.
            local_worker_url=_env_str("LOCAL_WORKER_URL", cls.model_fields["local_worker_url"].default),
            local_worker_model=_env_str("LOCAL_WORKER_MODEL", None),
            local_worker_timeout_s=_env_float("LOCAL_WORKER_TIMEOUT_S", 20.0),
            stream_buffer_tokens=_env_int("STREAM_BUFFER_TOKENS", 50),
            intent_survival_ratio=_env_float("INTENT_SURVIVAL_RATIO", 0.80),
            max_retries=_env_int("MAX_RETRIES", 1),
            enable_scrub=_env_bool("CLEARPASS_ENABLE_SCRUB", True),
            local_fallback=_env_bool("CLEARPASS_LOCAL_FALLBACK", True),
            reframe_temperature=_env_float("CLEARPASS_REFRAME_TEMPERATURE", 0.2),
            anthropic_upstream=_env_str("CLEARPASS_ANTHROPIC_UPSTREAM", "auto") or "auto",
            host=_env_str("CLEARPASS_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("CLEARPASS_PORT", 8088),
            log_level=_env_str("CLEARPASS_LOG_LEVEL", "info") or "info",
        )

    @property
    def chat_completions_url(self) -> str:
        return self.upstream_base_url.rstrip("/") + "/chat/completions"

    @property
    def anthropic_messages_url(self) -> str:
        return self.upstream_base_url.rstrip("/") + "/messages"

    @property
    def local_worker_chat_url(self) -> str | None:
        if not self.local_worker_url:
            return None
        return self.local_worker_url.rstrip("/") + "/chat/completions"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
