"""FastAPI surface: OpenAI-compatible chat completions with response hygiene."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .anthropic_adapter import AnthropicService
from .config import Settings, get_settings
from .upstream import (
    ACTION_PASS,
    ACTION_UPSTREAM_REFUSED,
    UpstreamClient,
    UpstreamError,
)

HYGIENE_ACTION = "X-Hygiene-Action"
HYGIENE_LATENCY = "X-Hygiene-Latency-Ms"


def hygiene_headers(action: str, latency_ms: int) -> dict[str, str]:
    return {HYGIENE_ACTION: action, HYGIENE_LATENCY: str(latency_ms)}


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await app.state.upstream.aclose()

    app = FastAPI(title="clearpass-proxy", version=__version__, lifespan=lifespan)
    app.state.settings = resolved
    app.state.upstream = UpstreamClient(resolved, transport=transport)
    app.state.anthropic = AnthropicService(app.state.upstream)

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "service": "clearpass-proxy",
            "version": app.version,
            "upstream": resolved.upstream_base_url,
        }

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": "clearpass-proxy", "object": "model", "owned_by": "clearpass"}],
        }

    def anthropic_error(message: str, status_code: int, latency_ms: int) -> JSONResponse:
        return JSONResponse(
            {"type": "error", "error": {"type": "api_error", "message": message}},
            status_code=status_code,
            headers=hygiene_headers(ACTION_UPSTREAM_REFUSED, latency_ms),
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        """Anthropic Messages API surface: same hygiene pipeline, same headers."""

        started = time.perf_counter()
        try:
            body = await request.json()
        except ValueError:
            return anthropic_error("request body must be JSON", 400, _elapsed_ms(started))
        if not isinstance(body, dict):
            return anthropic_error(
                "request body must be a JSON object", 400, _elapsed_ms(started)
            )

        service: AnthropicService = app.state.anthropic
        headers = dict(request.headers)
        query = request.url.query
        try:
            if bool(body.get("stream")):
                stream = await service.open_stream(
                    body, headers, started=started, query=query
                )
                response_headers = hygiene_headers(stream.action, stream.latency_ms)
                response_headers["cache-control"] = "no-cache"
                response_headers["x-accel-buffering"] = "no"
                return StreamingResponse(
                    stream.iterate(),
                    media_type="text/event-stream",
                    headers=response_headers,
                )
            result = await service.complete(body, headers, started=started, query=query)
            return JSONResponse(
                result.payload, headers=hygiene_headers(result.action, result.latency_ms)
            )
        except UpstreamError as exc:
            return anthropic_error(str(exc), 502, _elapsed_ms(started))
        except httpx.HTTPError as exc:
            return anthropic_error(
                f"upstream transport failure: {exc}", 502, _elapsed_ms(started)
            )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        started = time.perf_counter()
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse(
                {"error": {"message": "request body must be JSON", "type": "invalid_request_error"}},
                status_code=400,
                headers=hygiene_headers(ACTION_PASS, _elapsed_ms(started)),
            )
        if not isinstance(body, dict):
            return JSONResponse(
                {"error": {"message": "request body must be a JSON object", "type": "invalid_request_error"}},
                status_code=400,
                headers=hygiene_headers(ACTION_PASS, _elapsed_ms(started)),
            )

        client: UpstreamClient = app.state.upstream
        forwarded = client.forward_headers(dict(request.headers))
        try:
            if bool(body.get("stream")):
                stream = await client.open_stream(body, forwarded, started=started)
                headers = hygiene_headers(stream.action, stream.latency_ms)
                headers["cache-control"] = "no-cache"
                headers["x-accel-buffering"] = "no"
                return StreamingResponse(
                    stream.iterate(),
                    media_type="text/event-stream",
                    headers=headers,
                )
            result = await client.complete(body, forwarded, started=started)
            return JSONResponse(
                result.payload, headers=hygiene_headers(result.action, result.latency_ms)
            )
        except UpstreamError as exc:
            return JSONResponse(
                {"error": {"message": str(exc), "type": "upstream_error"}},
                status_code=502,
                headers=hygiene_headers(ACTION_UPSTREAM_REFUSED, _elapsed_ms(started)),
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                {"error": {"message": f"upstream transport failure: {exc}", "type": "upstream_error"}},
                status_code=502,
                headers=hygiene_headers(ACTION_UPSTREAM_REFUSED, _elapsed_ms(started)),
            )

    return app


app = create_app()


def main() -> None:  # pragma: no cover - process entry point
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level)


if __name__ == "__main__":  # pragma: no cover
    main()
