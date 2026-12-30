"""Tests for the authenticated MCP Streamable HTTP server and serve flow."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator

import httpx2
import numpy as np
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from starlette.testclient import TestClient

from cyberkb import cli
from cyberkb.config import Settings
from cyberkb.manifest import (
    BucketInfo,
    ChunkingInfo,
    EmbeddingInfo,
    Manifest,
    ManifestCounts,
    ManifestIncompatible,
    write_manifest,
)
from cyberkb.models import Degradation, SearchHit
from cyberkb.package import atomic_write_json
from cyberkb.retrieve import (
    BugResponse,
    GetResponse,
    KnowledgeBase,
    SearchResponse,
)
from cyberkb.server import (
    BearerAuthMiddleware,
    _install_access_log_filter,
    create_app,
    serve,
)

KB_VERSION = "kb-2026-12-25-test"
FAKE_API_KEY = "sk-fake-test-key-not-a-real-secret-0001"
FAKE_TOKEN = "fake-test-auth-token-0123456789abcdef"
WRONG_TOKEN = "fake-test-wrong-token-0123456789abcdef"
SHORT_TOKEN = "short-token"
DIM = 1024

_SQLITE_SCHEMA = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY,
    path TEXT,
    route TEXT,
    authority REAL,
    synthetic INTEGER,
    kind TEXT,
    xet_hash TEXT,
    file_sha256 TEXT,
    records INTEGER,
    chunks INTEGER,
    tokens INTEGER
);
CREATE TABLE parents (
    parent_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    kind TEXT,
    title TEXT,
    metadata TEXT NOT NULL,
    content TEXT NOT NULL,
    n_chunks INTEGER NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    parent_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    authority REAL NOT NULL,
    synthetic INTEGER NOT NULL
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    title,
    content,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""


def make_settings(**overrides: Any) -> Settings:
    base = Settings(
        mode="serve",
        siliconflow_api_key=FAKE_API_KEY,
        auth_token=FAKE_TOKEN,
    )
    return replace(base, **overrides) if overrides else base


class FakeKnowledgeBase:
    """Offline KnowledgeBase double returning realistic Task 8 dataclasses."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.thread_ids: list[int] = []
        self.closed = False
        self.search_response = SearchResponse(
            kb_version=KB_VERSION,
            hits=[
                SearchHit(
                    chunk_id=7,
                    parent_id="alpha:p1",
                    title="Alpha Heading",
                    source_id="alpha",
                    kind="qa",
                    content="alpha needleone body",
                    score=0.75,
                    rerank_score=None,
                    authority=0.85,
                    synthetic=False,
                )
            ],
            degraded=[Degradation("rerank_unavailable", "TimeoutError")],
            candidates=1,
        )
        self.get_response = GetResponse(
            found=True,
            parent_id="alpha:p1",
            source_id="alpha",
            title="Alpha Heading",
            kind="qa",
            text="Parent one full text",
            truncated=False,
            metadata={"origin": "alpha:p1"},
        )
        self.bug_response = BugResponse(
            found=True,
            parent_id="arvo:1234",
            source_id="alpha",
            title="ARVO 1234",
            text="bug details",
            truncated=False,
        )
        self.sources = [
            {
                "source_id": "alpha",
                "path": "alpha/data.jsonl",
                "route": "curated",
                "authority": 0.85,
                "synthetic": False,
                "kind": "qa",
                "xet_hash": "x" * 64,
                "file_sha256": "a" * 64,
                "records": 2,
                "chunks": 2,
                "tokens": 12,
            }
        ]
        self.stats_data: dict[str, Any] = {
            "kb_version": KB_VERSION,
            "schema_version": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "counts": {
                "files": 1,
                "sources": 1,
                "records": 2,
                "parents": 1,
                "chunks": 2,
                "tokens": 12,
                "quarantine": 0,
            },
            "embedding": {
                "provider": "siliconflow",
                "dimensions": 1024,
                "normalization": "l2",
                "free_model": "BAAI/bge-m3",
                "pro_model": "Pro/BAAI/bge-m3",
            },
            "rerank": {
                "provider": "siliconflow",
                "free_model": "BAAI/bge-reranker-v2-m3",
                "pro_model": "Pro/BAAI/bge-reranker-v2-m3",
            },
            "chunking": {
                "tokenizer": "BAAI/bge-m3",
                "target_tokens": 400,
                "min_tokens": 300,
                "max_tokens": 450,
                "overlap_ratio": 0.12,
            },
            "package_bytes": 4096,
            "queries": 3,
            "embedding_fallbacks": 1,
            "rerank_fallbacks": 2,
            "embedding_unavailable": 0,
            "rerank_unavailable": 4,
        }

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))
        self.thread_ids.append(threading.get_ident())

    def search(
        self,
        query: str,
        top_k: int = 8,
        source: str | None = None,
        kind: str | None = None,
        include_synthetic: bool = True,
    ) -> SearchResponse:
        self._record(
            "search",
            query,
            top_k=top_k,
            source=source,
            kind=kind,
            include_synthetic=include_synthetic,
        )
        return self.search_response

    def get(
        self,
        parent_id: str,
        chunk_id: int | None = None,
        max_chars: int = 12000,
    ) -> GetResponse:
        self._record(
            "get", parent_id, chunk_id=chunk_id, max_chars=max_chars
        )
        if parent_id != self.get_response.parent_id:
            return GetResponse(
                found=False,
                parent_id=parent_id,
                source_id=None,
                title=None,
                kind=None,
                text="",
                truncated=False,
                metadata=None,
            )
        return self.get_response

    def bug(self, defect_id: str, max_chars: int = 12000) -> BugResponse:
        self._record("bug", defect_id, max_chars=max_chars)
        return self.bug_response

    def list_sources(self) -> list[dict]:
        self._record("list_sources")
        return self.sources

    def stats(self) -> dict:
        return dict(self.stats_data)

    def close(self) -> None:
        self.closed = True


@asynccontextmanager
async def _running_app(app: Any) -> AsyncIterator[None]:
    """Drive ASGI lifespan through the full middleware stack."""

    loop = asyncio.get_running_loop()
    startup: asyncio.Future[None] = loop.create_future()
    shutdown: asyncio.Future[None] = loop.create_future()
    incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        return await incoming.get()

    async def send(message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "lifespan.startup.complete":
            if not startup.done():
                startup.set_result(None)
        elif kind == "lifespan.startup.failed":
            if not startup.done():
                startup.set_exception(
                    RuntimeError(message.get("message", "startup failed"))
                )
        elif kind == "lifespan.shutdown.complete":
            if not shutdown.done():
                shutdown.set_result(None)
        elif kind == "lifespan.shutdown.failed":
            if not shutdown.done():
                shutdown.set_exception(
                    RuntimeError(message.get("message", "shutdown failed"))
                )

    scope = {
        "type": "lifespan",
        "asgi": {"version": "3.0", "spec_version": "2.0"},
        "state": {},
    }
    task = asyncio.create_task(app(scope, receive, send))
    await incoming.put({"type": "lifespan.startup"})
    await asyncio.wait_for(startup, timeout=10)
    try:
        yield
    finally:
        await incoming.put({"type": "lifespan.shutdown"})
        try:
            await asyncio.wait_for(shutdown, timeout=10)
        finally:
            await asyncio.wait_for(task, timeout=10)


@asynccontextmanager
async def _mcp_session(
    app: Any, *, token: str = FAKE_TOKEN
) -> AsyncIterator[ClientSession]:
    transport = httpx2.ASGITransport(app=app)
    async with _running_app(app):
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {token}"},
        ) as http_client:
            async with streamable_http_client(
                "http://testserver/mcp", http_client=http_client
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    yield session


def _parse_tool_result(result: Any) -> Any:
    assert result.is_error is False
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    return json.loads(result.content[0].text)


def _write_package(
    data_dir: Path,
    *,
    version: str = "v1",
    embedding_free_model: str = "BAAI/bge-m3",
) -> Path:
    """Write a small valid Task 7-shaped package plus current.json pointer."""

    pkg = data_dir / "packages" / f"kb-{version}"
    pkg.mkdir(parents=True, exist_ok=True)
    embedding = EmbeddingInfo(free_model=embedding_free_model)
    chunking = ChunkingInfo()
    connection = sqlite3.connect(str(pkg / "chunks.sqlite"))
    try:
        connection.executescript(_SQLITE_SCHEMA)
        connection.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            [
                ("schema_version", "1"),
                ("kb_version", version),
                (
                    "embedding_json",
                    json.dumps(embedding.model_dump(mode="json")),
                ),
                (
                    "chunking_json",
                    json.dumps(chunking.model_dump(mode="json")),
                ),
            ],
        )
        connection.execute(
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "alpha",
                "alpha/data.jsonl",
                "curated",
                0.85,
                0,
                "qa",
                "x" * 64,
                "a" * 64,
                1,
                1,
                3,
            ),
        )
        connection.execute(
            "INSERT INTO parents VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "alpha:p1",
                "alpha",
                "qa",
                "Alpha Heading",
                json.dumps({"origin": "alpha:p1"}),
                "Parent one full text",
                1,
            ),
        )
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                0,
                "alpha:p1",
                "alpha",
                "qa",
                "Alpha Heading",
                "alpha needleone body",
                3,
                0,
                0.85,
                0,
            ),
        )
        connection.execute(
            "INSERT INTO chunks_fts(rowid, title, content) "
            "SELECT id, title, content FROM chunks"
        )
        connection.commit()
    finally:
        connection.close()
    vector = np.zeros(DIM, dtype="<f4")
    vector[0] = 1.0
    (pkg / "vectors.f32").write_bytes(vector.tobytes())
    manifest = Manifest(
        kb_version=version,
        created_at="2026-01-01T00:00:00Z",
        bucket=BucketInfo(
            repo_id="test/cyber-kb",
            listed_at="2026-01-01T00:00:00Z",
        ),
        embedding=embedding,
        chunking=chunking,
        files=[],
        counts=ManifestCounts(
            files=0,
            sources=1,
            records=1,
            parents=1,
            chunks=1,
            tokens=3,
            quarantine=0,
        ),
    )
    write_manifest(manifest, pkg / "manifest.json")
    atomic_write_json(
        data_dir / "current.json",
        {
            "package": f"packages/kb-{version}",
            "installed_at": "2026-01-01T00:00:00Z",
        },
    )
    return pkg


def test_healthz_no_auth_returns_kb_version_without_secrets() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())
    with TestClient(app) as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        payload = response.json()
        assert payload == {
            "status": "ok",
            "kb_version": KB_VERSION,
            "ready": True,
        }
        assert set(payload) == {"status", "kb_version", "ready"}
        raw = response.text
        assert FAKE_API_KEY not in raw
        assert FAKE_TOKEN not in raw
        assert "package" not in raw.lower()
        assert "key" not in raw.lower()
        with_token = client.get(f"/healthz?token={FAKE_TOKEN}")
        assert with_token.status_code == 200
        assert with_token.json() == payload
        assert FAKE_TOKEN not in with_token.text


def test_mcp_requires_bearer_and_rejects_wrong_token() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    with TestClient(app) as client:
        for path in ("/mcp", f"/mcp?token={FAKE_TOKEN}", "/anything-else"):
            response = client.post(path, json=init_body, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"error": "unauthorized"}
            assert response.headers.get("www-authenticate") == "Bearer"
            assert FAKE_TOKEN not in response.text
            assert "Bearer" not in response.text
        for auth in (
            f"Bearer {WRONG_TOKEN}",
            f"Basic {FAKE_TOKEN}",
            "Bearer ",
            "Bearer",
            "bearer",
        ):
            response = client.post(
                "/mcp",
                json=init_body,
                headers={**headers, "Authorization": auth},
            )
            assert response.status_code == 401
            assert response.json() == {"error": "unauthorized"}
        response = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {FAKE_TOKEN}"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["jsonrpc"] == "2.0"
        assert payload["result"]["protocolVersion"]

    # The stateless session manager lifespan runs once per app instance, so
    # build a fresh app for the MCP client initialize check.
    app2 = create_app(FakeKnowledgeBase(), make_settings())

    async def _initialize() -> str:
        async with _mcp_session(app2) as session:
            result = await session.initialize()
            return result.protocol_version

    assert asyncio.run(_initialize())


def test_tools_list_exposes_exactly_kb_tools() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())

    async def _run() -> Any:
        async with _mcp_session(app) as session:
            await session.initialize()
            return await session.list_tools()

    result = asyncio.run(_run())
    tools = {tool.name: tool for tool in result.tools}
    assert len(result.tools) == 5
    assert set(tools) == {
        "kb_search",
        "kb_get",
        "kb_bug",
        "kb_list_sources",
        "kb_stats",
    }
    search_schema = tools["kb_search"].input_schema
    assert set(search_schema["properties"]) == {
        "query",
        "top_k",
        "source",
        "kind",
        "include_synthetic",
    }
    assert search_schema["required"] == ["query"]
    get_schema = tools["kb_get"].input_schema
    assert set(get_schema["properties"]) == {
        "parent_id",
        "chunk_id",
        "max_chars",
    }
    assert get_schema["required"] == ["parent_id"]
    bug_schema = tools["kb_bug"].input_schema
    assert set(bug_schema["properties"]) == {"defect_id", "max_chars"}
    assert bug_schema["required"] == ["defect_id"]
    assert tools["kb_list_sources"].input_schema.get("properties", {}) == {}
    assert tools["kb_stats"].input_schema.get("properties", {}) == {}


def test_kb_search_tool_returns_json_schema() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())
    loop_thread: list[int] = []

    async def _run() -> tuple[Any, ...]:
        loop_thread.append(threading.get_ident())
        async with _mcp_session(app) as session:
            await session.initialize()
            ok = await session.call_tool(
                "kb_search",
                {
                    "query": "  alpha needle  ",
                    "top_k": 3,
                    "source": "alpha",
                    "kind": "qa",
                    "include_synthetic": False,
                },
            )
            bad_zero = await session.call_tool(
                "kb_search", {"query": "alpha", "top_k": 0}
            )
            bad_big = await session.call_tool(
                "kb_search", {"query": "alpha", "top_k": 21}
            )
            bad_blank = await session.call_tool(
                "kb_search", {"query": "   "}
            )
            bad_long = await session.call_tool(
                "kb_search", {"query": "x" * 2001}
            )
            max_query = await session.call_tool(
                "kb_search", {"query": "x" * 2000, "top_k": 20}
            )
            after = await session.call_tool("kb_search", {"query": "alpha"})
            return ok, bad_zero, bad_big, bad_blank, bad_long, max_query, after

    ok, bad_zero, bad_big, bad_blank, bad_long, max_query, after = (
        asyncio.run(_run())
    )
    payload = _parse_tool_result(ok)
    assert set(payload) == {"kb_version", "hits", "degraded"}
    assert payload["kb_version"] == KB_VERSION
    assert payload["degraded"] == [
        {"code": "rerank_unavailable", "detail": "TimeoutError"}
    ]
    assert len(payload["hits"]) == 1
    assert set(payload["hits"][0]) == {
        "chunk_id",
        "parent_id",
        "title",
        "source_id",
        "kind",
        "content",
        "score",
        "rerank_score",
        "authority",
        "synthetic",
    }
    assert payload["hits"][0]["chunk_id"] == 7
    assert payload["hits"][0]["parent_id"] == "alpha:p1"
    assert payload["hits"][0]["rerank_score"] is None
    assert payload["hits"][0]["synthetic"] is False
    first_call = kb.calls[0]
    assert first_call[0] == "search"
    assert first_call[1][0] == "alpha needle"
    assert first_call[2] == {
        "top_k": 3,
        "source": "alpha",
        "kind": "qa",
        "include_synthetic": False,
    }
    assert kb.thread_ids and kb.thread_ids[0] != loop_thread[0]
    for bad in (bad_zero, bad_big, bad_blank, bad_long):
        assert bad.is_error is True
    _parse_tool_result(max_query)
    _parse_tool_result(after)


def test_kb_get_kb_bug_and_stats_tools() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())

    async def _run() -> dict[str, Any]:
        async with _mcp_session(app) as session:
            await session.initialize()
            return {
                "get_ok": await session.call_tool(
                    "kb_get",
                    {
                        "parent_id": "alpha:p1",
                        "chunk_id": 7,
                        "max_chars": 500,
                    },
                ),
                "get_min": await session.call_tool(
                    "kb_get",
                    {"parent_id": "alpha:p1", "max_chars": 200},
                ),
                "get_max": await session.call_tool(
                    "kb_get",
                    {"parent_id": "alpha:p1", "max_chars": 50000},
                ),
                "get_low": await session.call_tool(
                    "kb_get",
                    {"parent_id": "alpha:p1", "max_chars": 199},
                ),
                "get_high": await session.call_tool(
                    "kb_get",
                    {"parent_id": "alpha:p1", "max_chars": 50001},
                ),
                "bug_ok": await session.call_tool(
                    "kb_bug",
                    {"defect_id": "arvo:1234", "max_chars": 1000},
                ),
                "bug_low": await session.call_tool(
                    "kb_bug",
                    {"defect_id": "1234", "max_chars": 199},
                ),
                "bug_high": await session.call_tool(
                    "kb_bug",
                    {"defect_id": "1234", "max_chars": 50001},
                ),
                "sources": await session.call_tool("kb_list_sources", {}),
                "stats": await session.call_tool("kb_stats", {}),
            }

    results = asyncio.run(_run())
    get_payload = _parse_tool_result(results["get_ok"])
    assert set(get_payload) == {
        "found",
        "parent_id",
        "source_id",
        "title",
        "kind",
        "text",
        "truncated",
        "metadata",
    }
    assert get_payload["found"] is True
    assert get_payload["parent_id"] == "alpha:p1"
    assert get_payload["text"] == "Parent one full text"
    assert get_payload["metadata"] == {"origin": "alpha:p1"}
    _parse_tool_result(results["get_min"])
    _parse_tool_result(results["get_max"])
    assert results["get_low"].is_error is True
    assert results["get_high"].is_error is True
    get_call = next(call for call in kb.calls if call[0] == "get")
    assert get_call[1] == ("alpha:p1",)
    assert get_call[2] == {"chunk_id": 7, "max_chars": 500}

    bug_payload = _parse_tool_result(results["bug_ok"])
    assert set(bug_payload) == {
        "found",
        "parent_id",
        "source_id",
        "title",
        "text",
        "truncated",
    }
    assert bug_payload["found"] is True
    assert bug_payload["parent_id"] == "arvo:1234"
    assert bug_payload["text"] == "bug details"
    assert results["bug_low"].is_error is True
    assert results["bug_high"].is_error is True

    sources_payload = _parse_tool_result(results["sources"])
    assert sources_payload == {"sources": kb.sources}

    stats_payload = _parse_tool_result(results["stats"])
    assert set(stats_payload) == {
        "kb_version",
        "counts",
        "embedding",
        "rerank",
        "runtime",
    }
    assert stats_payload["kb_version"] == KB_VERSION
    assert stats_payload["counts"] == kb.stats_data["counts"]
    assert stats_payload["embedding"] == kb.stats_data["embedding"]
    assert stats_payload["rerank"] == kb.stats_data["rerank"]
    assert stats_payload["runtime"] == {
        "queries": 3,
        "embedding_fallbacks": 1,
        "rerank_fallbacks": 2,
        "embedding_unavailable": 0,
        "rerank_unavailable": 4,
    }
    raw_stats = results["stats"].content[0].text
    assert "package_bytes" not in raw_stats
    assert "chunking" not in raw_stats
    assert FAKE_API_KEY not in raw_stats
    assert FAKE_TOKEN not in raw_stats


def test_token_never_in_logs_or_response(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())
    responses: list[Any] = []
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            responses.append(client.get("/healthz"))
            responses.append(
                client.get(f"/healthz?token={FAKE_TOKEN}")
            )
            responses.append(client.post("/mcp", json=init_body, headers=headers))
            responses.append(
                client.post(
                    "/mcp",
                    json=init_body,
                    headers={
                        **headers,
                        "Authorization": f"Bearer {WRONG_TOKEN}",
                    },
                )
            )
            responses.append(
                client.post(
                    f"/mcp?access_token={FAKE_TOKEN}",
                    json=init_body,
                    headers={
                        **headers,
                        "Authorization": f"Bearer {FAKE_TOKEN}",
                    },
                )
            )

        app2 = create_app(FakeKnowledgeBase(), make_settings())

        async def _call() -> Any:
            async with _mcp_session(app2) as session:
                await session.initialize()
                return await session.call_tool("kb_stats", {})

        tool_result = asyncio.run(_call())
        responses.append(tool_result.content[0].text)

        access_logger = logging.getLogger("uvicorn.access")
        monkeypatch.setattr(access_logger, "propagate", True)
        monkeypatch.setattr(access_logger, "level", logging.INFO)
        _install_access_log_filter()
        access_logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:12345",
            "POST",
            f"/mcp?token={FAKE_TOKEN}",
            "1.1",
            200,
        )

    for response in responses:
        if isinstance(response, str):
            assert FAKE_TOKEN not in response
            assert FAKE_API_KEY not in response
            continue
        assert FAKE_TOKEN not in response.text
        assert FAKE_API_KEY not in response.text
        header_values = "\n".join(
            f"{key}: {value}" for key, value in response.headers.items()
        )
        assert FAKE_TOKEN not in header_values
        assert "authorization" not in {
            key.lower() for key in response.headers
        }
        if response.status_code == 401:
            assert response.json() == {"error": "unauthorized"}

    server_logs = "\n".join(
        record.getMessage()
        for record in caplog.records
        if not record.name.startswith(("httpx", "httpcore"))
    )
    assert FAKE_TOKEN not in server_logs
    assert FAKE_API_KEY not in server_logs
    assert WRONG_TOKEN not in server_logs
    assert "/mcp" in server_logs
    assert "POST" in server_logs


def test_startup_rejects_short_auth_token_and_incompatible_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    _write_package(data_dir)
    calls: list[dict[str, Any]] = []

    def fake_run(app: Any, **kwargs: Any) -> None:
        calls.append({"app": app, **kwargs})
        with TestClient(app) as client:
            health = client.get("/healthz")
            assert health.status_code == 200
            assert health.json() == {
                "status": "ok",
                "kb_version": "v1",
                "ready": True,
            }
            assert client.post("/mcp", json={}).status_code == 401

    monkeypatch.setattr("uvicorn.run", fake_run)
    monkeypatch.delenv("KB_PACKAGE_DIR", raising=False)

    with pytest.raises(ValueError):
        serve(make_settings(data_dir=data_dir, auth_token=SHORT_TOKEN))
    with pytest.raises(ValueError):
        serve(make_settings(data_dir=data_dir, siliconflow_api_key=""))
    assert calls == []

    monkeypatch.setenv("KB_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SILICONFLOW_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("KB_AUTH_TOKEN", SHORT_TOKEN)
    monkeypatch.setenv("KB_PORT", "9123")
    assert cli.main(["serve"]) != 0
    assert calls == []

    bad_data = tmp_path / "bad-data"
    _write_package(
        bad_data, version="v2", embedding_free_model="Other/embed-model"
    )
    with pytest.raises(ManifestIncompatible):
        serve(make_settings(data_dir=bad_data))
    monkeypatch.setenv("KB_DATA_DIR", str(bad_data))
    monkeypatch.setenv("KB_AUTH_TOKEN", FAKE_TOKEN)
    assert cli.main(["serve"]) != 0
    assert calls == []

    # direct serve uses settings.port, not a literal 8080
    serve(make_settings(data_dir=data_dir, port=8456))
    assert len(calls) == 1
    assert calls[0]["host"] == "0.0.0.0"
    assert calls[0]["port"] == 8456
    assert calls[0]["workers"] == 1
    assert calls[0]["access_log"] is True
    calls.clear()

    monkeypatch.setenv("KB_DATA_DIR", str(data_dir))
    monkeypatch.setenv("KB_AUTH_TOKEN", FAKE_TOKEN)
    monkeypatch.setenv("SILICONFLOW_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("KB_PORT", "9123")
    assert cli.main(["serve"]) == 0
    assert len(calls) == 1
    assert calls[0]["host"] == "0.0.0.0"
    assert calls[0]["port"] == 9123
    assert calls[0]["workers"] == 1
    assert calls[0]["access_log"] is True


def test_asgi_lifespan_not_broken_by_auth_middleware() -> None:
    kb = FakeKnowledgeBase()
    app = create_app(kb, make_settings())
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/mcp").status_code == 401

    async def _run() -> None:
        async def inner(scope: Any, receive: Any, send: Any) -> None:
            assert scope["type"] == "lifespan"
            message = await receive()
            assert message["type"] == "lifespan.startup"
            await send({"type": "lifespan.startup.complete"})
            message = await receive()
            assert message["type"] == "lifespan.shutdown"
            await send({"type": "lifespan.shutdown.complete"})

        wrapped = BearerAuthMiddleware(inner, token=FAKE_TOKEN)
        sent: list[dict[str, Any]] = []
        incoming = iter(
            [
                {"type": "lifespan.startup"},
                {"type": "lifespan.shutdown"},
            ]
        )

        async def receive() -> dict[str, Any]:
            return next(incoming)

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await wrapped({"type": "lifespan"}, receive, send)
        assert [message["type"] for message in sent] == [
            "lifespan.startup.complete",
            "lifespan.shutdown.complete",
        ]

        websocket_scopes: list[Any] = []

        async def ws_inner(scope: Any, receive: Any, send: Any) -> None:
            websocket_scopes.append(scope)

        wrapped_ws = BearerAuthMiddleware(ws_inner, token=FAKE_TOKEN)
        await wrapped_ws(
            {"type": "websocket", "path": "/mcp", "headers": []},
            receive,
            send,
        )
        assert len(websocket_scopes) == 1
        assert websocket_scopes[0]["path"] == "/mcp"

    asyncio.run(_run())


def test_tools_work_with_real_package_offline(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    pkg = _write_package(data_dir)
    kb = KnowledgeBase.open(pkg, router=None, settings=make_settings())
    try:
        app = create_app(kb, make_settings())

        async def _run() -> dict[str, Any]:
            async with _mcp_session(app) as session:
                await session.initialize()
                return {
                    "search": await session.call_tool(
                        "kb_search", {"query": "alpha needleone"}
                    ),
                    "get": await session.call_tool(
                        "kb_get", {"parent_id": "alpha:p1"}
                    ),
                    "bug": await session.call_tool(
                        "kb_bug", {"defect_id": "9999"}
                    ),
                    "sources": await session.call_tool(
                        "kb_list_sources", {}
                    ),
                    "stats": await session.call_tool("kb_stats", {}),
                }

        results = asyncio.run(_run())
    finally:
        kb.close()

    search_payload = _parse_tool_result(results["search"])
    assert search_payload["kb_version"] == "v1"
    assert len(search_payload["hits"]) == 1
    assert search_payload["hits"][0]["parent_id"] == "alpha:p1"
    assert search_payload["hits"][0]["chunk_id"] == 0
    degraded_codes = {
        item["code"] for item in search_payload["degraded"]
    }
    assert "embedding_unavailable" in degraded_codes
    assert "rerank_unavailable" in degraded_codes

    get_payload = _parse_tool_result(results["get"])
    assert get_payload["found"] is True
    assert get_payload["text"] == "Parent one full text"

    bug_payload = _parse_tool_result(results["bug"])
    assert bug_payload["found"] is False

    sources_payload = _parse_tool_result(results["sources"])
    assert [item["source_id"] for item in sources_payload["sources"]] == [
        "alpha"
    ]

    stats_payload = _parse_tool_result(results["stats"])
    assert stats_payload["kb_version"] == "v1"
    assert stats_payload["runtime"]["queries"] == 1


def _cli_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1] / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
    return env


def test_python_m_cyberkb_invokes_cli(tmp_path: Path) -> None:
    env = _cli_subprocess_env()
    help_result = subprocess.run(
        [sys.executable, "-m", "cyberkb", "--help"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert help_result.returncode == 0
    assert "usage: cyberkb" in help_result.stdout
    for command in ("snapshot", "ingest", "pack", "validate", "serve"):
        assert command in help_result.stdout
    bad_result = subprocess.run(
        [sys.executable, "-m", "cyberkb", "does-not-exist"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad_result.returncode == 2
    assert "invalid choice" in bad_result.stderr


def test_serve_error_redacts_auth_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(settings: Settings) -> None:
        raise RuntimeError(
            f"failed token={settings.auth_token} "
            f"key={settings.siliconflow_api_key}"
        )

    monkeypatch.setattr(cli, "serve", boom)
    monkeypatch.setenv("KB_DATA_DIR", "/tmp/kb-data")
    monkeypatch.setenv("SILICONFLOW_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("KB_AUTH_TOKEN", FAKE_TOKEN)
    monkeypatch.delenv("KB_PACKAGE_DIR", raising=False)
    rc = cli.main(["serve"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "serve failed: RuntimeError:" in captured.err
    assert FAKE_TOKEN not in captured.err
    assert FAKE_API_KEY not in captured.err
    assert "[REDACTED]" in captured.err


def test_create_app_and_middleware_reject_short_token() -> None:
    kb = FakeKnowledgeBase()
    with pytest.raises(ValueError):
        create_app(kb, make_settings(auth_token=SHORT_TOKEN))

    async def _noop(scope: Any, receive: Any, send: Any) -> None:
        return None

    with pytest.raises(ValueError):
        BearerAuthMiddleware(_noop, token=SHORT_TOKEN)
