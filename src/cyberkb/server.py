"""Authenticated MCP Streamable HTTP server for the CyberKB knowledge base."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from dataclasses import asdict
from typing import Any

import uvicorn
from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings
from .package import active_package
from .retrieve import KnowledgeBase
from .siliconflow import ModelRouter

__all__ = ["BearerAuthMiddleware", "create_app", "serve"]

_MIN_AUTH_TOKEN_LENGTH = 32
_QUERY_MIN_CHARS = 1
_QUERY_MAX_CHARS = 2000
_TOP_K_MIN = 1
_TOP_K_MAX = 20
_MAX_CHARS_MIN = 200
_MAX_CHARS_MAX = 50000
_HEALTHZ_PATH = "/healthz"
_RUNTIME_COUNTER_KEYS = (
    "queries",
    "embedding_fallbacks",
    "rerank_fallbacks",
    "embedding_unavailable",
    "rerank_unavailable",
)
_UNAUTHORIZED_BODY = b'{"error":"unauthorized"}'
_LOGGER = logging.getLogger("cyberkb.server")


async def _send_unauthorized(send: Send) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(_UNAUTHORIZED_BODY)).encode("ascii")),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": _UNAUTHORIZED_BODY})


def _require_auth_token(token: str) -> str:
    if len(token) < _MIN_AUTH_TOKEN_LENGTH:
        raise ValueError(
            "KB_AUTH_TOKEN must be at least "
            f"{_MIN_AUTH_TOKEN_LENGTH} characters in serve mode"
        )
    return token


class BearerAuthMiddleware:
    """Require ``Authorization: Bearer <token>`` on every HTTP route.

    ``GET /healthz`` is the only anonymous endpoint. Lifespan and websocket
    scopes are passed through untouched so ASGI startup/shutdown keeps working.
    Request headers and query strings are never logged or echoed.
    """

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        self.app = app
        self._expected = _require_auth_token(token).encode("utf-8")

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if (
            scope.get("method") == "GET"
            and scope.get("path") == _HEALTHZ_PATH
        ):
            await self.app(scope, receive, send)
            return
        if self._is_authorized(scope):
            await self.app(scope, receive, send)
            return
        await _send_unauthorized(send)

    def _is_authorized(self, scope: Scope) -> bool:
        headers = scope.get("headers") or ()
        values = [
            value
            for name, value in headers
            if name.lower() == b"authorization"
        ]
        if len(values) != 1:
            return False
        scheme, separator, credentials = values[0].partition(b" ")
        if not separator or scheme.lower() != b"bearer":
            return False
        return hmac.compare_digest(credentials, self._expected)


def _validate_int_range(
    name: str, value: Any, minimum: int, maximum: int
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}"
        )
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def create_app(kb: KnowledgeBase, settings: Settings) -> ASGIApp:
    """Build the authenticated MCP Streamable HTTP ASGI application."""

    token = _require_auth_token(settings.auth_token or "")
    kb_version = str(kb.stats()["kb_version"])
    server = MCPServer("cyberkb")

    @server.custom_route(_HEALTHZ_PATH, methods=["GET"])
    async def healthz(request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "kb_version": kb_version,
                "ready": True,
            }
        )

    @server.tool(structured_output=False)
    async def kb_search(
        query: str,
        top_k: int = 8,
        source: str | None = None,
        kind: str | None = None,
        include_synthetic: bool = True,
    ) -> str:
        """Hybrid dense + BM25 search over the knowledge base with rerank fallback.

        Returns JSON with kb_version, hits (SearchHit fields) and degraded
        flags. query must be 1-2000 non-whitespace characters; top_k is 1-20.
        """
        query_text = (query or "").strip()
        if not _QUERY_MIN_CHARS <= len(query_text) <= _QUERY_MAX_CHARS:
            raise ValueError(
                "query must be between 1 and 2000 characters after "
                "stripping whitespace"
            )
        _validate_int_range("top_k", top_k, _TOP_K_MIN, _TOP_K_MAX)
        response = await asyncio.to_thread(
            kb.search,
            query_text,
            top_k=top_k,
            source=source,
            kind=kind,
            include_synthetic=include_synthetic,
        )
        payload = {
            "kb_version": response.kb_version,
            "hits": [asdict(hit) for hit in response.hits],
            "degraded": [
                {"code": item.code, "detail": item.detail}
                for item in response.degraded
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    @server.tool(structured_output=False)
    async def kb_get(
        parent_id: str,
        chunk_id: int | None = None,
        max_chars: int = 12000,
    ) -> str:
        """Fetch a parent document by parent_id.

        Optional chunk_id anchors the lookup to that chunk's parent.
        max_chars must be between 200 and 50000 characters.
        """
        _validate_int_range(
            "max_chars", max_chars, _MAX_CHARS_MIN, _MAX_CHARS_MAX
        )
        response = await asyncio.to_thread(
            kb.get,
            parent_id,
            chunk_id=chunk_id,
            max_chars=max_chars,
        )
        return json.dumps(asdict(response), ensure_ascii=False)

    @server.tool(structured_output=False)
    async def kb_bug(defect_id: str, max_chars: int = 12000) -> str:
        """Fetch the ARVO or OSS-Fuzz defect record for a defect id.

        max_chars must be between 200 and 50000 characters.
        """
        _validate_int_range(
            "max_chars", max_chars, _MAX_CHARS_MIN, _MAX_CHARS_MAX
        )
        response = await asyncio.to_thread(
            kb.bug, defect_id, max_chars=max_chars
        )
        return json.dumps(asdict(response), ensure_ascii=False)

    @server.tool(structured_output=False)
    async def kb_list_sources() -> str:
        """List the sources contained in the active knowledge base package."""
        sources = await asyncio.to_thread(kb.list_sources)
        return json.dumps({"sources": sources}, ensure_ascii=False)

    @server.tool(structured_output=False)
    async def kb_stats() -> str:
        """Return package metadata and per-process runtime counters."""
        raw = await asyncio.to_thread(kb.stats)
        payload = {
            "kb_version": raw["kb_version"],
            "counts": raw["counts"],
            "embedding": raw["embedding"],
            "rerank": raw["rerank"],
            "runtime": {
                key: raw.get(key, 0) for key in _RUNTIME_COUNTER_KEYS
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    mcp_app = server.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        host="0.0.0.0",
    )
    return BearerAuthMiddleware(mcp_app, token=token)


class _RedactQueryFilter(logging.Filter):
    """Drop query strings from uvicorn access log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            client_addr, method, target, http_version, status = args[:5]
            if isinstance(target, str) and "?" in target:
                record.args = (
                    client_addr,
                    method,
                    target.split("?", 1)[0],
                    http_version,
                    status,
                    *args[5:],
                )
        return True


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(
        isinstance(existing, _RedactQueryFilter)
        for existing in access_logger.filters
    ):
        access_logger.addFilter(_RedactQueryFilter())


def serve(settings: Settings) -> None:
    """Validate settings, open the active package and serve MCP over HTTP."""

    _require_auth_token(settings.auth_token or "")
    api_key = (settings.siliconflow_api_key or "").strip()
    if not api_key:
        raise ValueError(
            "SILICONFLOW_API_KEY must be set and non-empty in serve mode"
        )

    package_dir = (
        settings.package_dir
        if settings.package_dir is not None
        else active_package(settings.data_dir)
    )
    router = ModelRouter(api_key, settings, mode="query")
    try:
        kb = KnowledgeBase.open(
            package_dir, router=router, settings=settings
        )
    except Exception:
        router.close()
        raise
    try:
        app = create_app(kb, settings)
        stats = kb.stats()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        _install_access_log_filter()
        _LOGGER.info(
            "serving kb_version=%s package=%s chunks=%s bind=%s:%s",
            stats["kb_version"],
            package_dir,
            stats.get("counts", {}).get("chunks"),
            "0.0.0.0",
            settings.port,
        )
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=settings.port,
            workers=1,
            access_log=True,
        )
    finally:
        kb.close()
        router.close()
