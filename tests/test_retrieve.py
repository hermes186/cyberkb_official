"""Tests for read-only hybrid retrieval, rerank fallback and degradation."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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
from cyberkb.models import AUTHORITY_WEIGHTS, Degradation, SearchHit
from cyberkb.retrieve import (
    BugResponse,
    GetResponse,
    KnowledgeBase,
    SearchResponse,
    fts_query,
)
from cyberkb.siliconflow import (
    EmbedResult,
    RerankItem,
    RerankResult,
    RerankUnavailable,
    Usage,
)

DIM = 1024
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
SECRET_KEY = "sk-test-secret-key-0123456789"
SECRET_AUTH = "auth-test-secret-token-0123456789"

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
CREATE INDEX idx_chunks_parent ON chunks(parent_id, chunk_index);
CREATE INDEX idx_chunks_source_kind ON chunks(source_id, kind);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    title,
    content,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""

DEFAULT_SOURCES: dict[str, dict[str, Any]] = {
    "src_auth": {
        "path": "auth.jsonl",
        "route": "authoritative",
        "kind": "advisory",
    },
    "src_cur": {"path": "cur.jsonl", "route": "curated", "kind": "qa"},
    "src_syn": {"path": "syn.jsonl", "route": "synthetic", "kind": "qa"},
}

QUERY_VECTOR = np.zeros(DIM, dtype=np.float32)
QUERY_VECTOR[0] = 1.0


def sim_vector(sim: float, axis: int = 1) -> np.ndarray:
    """Return a unit vector whose dot product with QUERY_VECTOR is sim."""

    vector = np.zeros(DIM, dtype=np.float32)
    vector[0] = sim
    vector[axis] = math.sqrt(max(0.0, 1.0 - sim * sim))
    return vector


def query_settings(**overrides: Any) -> Settings:
    base = Settings(
        mode="serve",
        siliconflow_api_key=SECRET_KEY,
        auth_token=SECRET_AUTH,
    )
    return replace(base, **overrides) if overrides else base


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_fixture(
    tmp_path: Path,
    *,
    chunks: list[dict[str, Any]],
    vectors: list[np.ndarray] | np.ndarray,
    parents: list[dict[str, Any]] | None = None,
    sources: dict[str, dict[str, Any]] | None = None,
    kb_version: str = "v-test",
    name: str = "pkg",
) -> Path:
    """Build a read-only index package directory matching Task 7's schema."""

    pkg = tmp_path / name
    pkg.mkdir(parents=True, exist_ok=True)
    source_specs: dict[str, dict[str, Any]] = {
        key: dict(value) for key, value in DEFAULT_SOURCES.items()
    }
    if sources:
        source_specs.update(sources)

    if parents is None:
        first_chunk: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            first_chunk.setdefault(chunk["parent_id"], chunk)
        parents = [
            {
                "parent_id": parent_id,
                "source_id": chunk["source_id"],
                "kind": chunk.get("kind")
                or source_specs[chunk["source_id"]]["kind"],
                "title": f"Parent {parent_id}",
                "metadata": {"origin": parent_id},
                "content": f"Parent full content for {parent_id}",
            }
            for parent_id, chunk in first_chunk.items()
        ]

    chunk_rows: list[tuple[Any, ...]] = []
    tokens_by_source: dict[str, list[int]] = {key: [] for key in source_specs}
    chunks_by_source: dict[str, int] = {key: 0 for key in source_specs}
    for cid, chunk in enumerate(chunks):
        source_id = chunk["source_id"]
        spec = source_specs[source_id]
        route = spec["route"]
        content = chunk["content"]
        tokens = chunk.get("token_count", len(content.split()))
        chunk_rows.append(
            (
                cid,
                chunk["parent_id"],
                source_id,
                chunk.get("kind") or spec["kind"],
                chunk.get("title", "Doc"),
                content,
                int(tokens),
                chunk.get("chunk_index", 0),
                float(AUTHORITY_WEIGHTS[route]),
                1 if route == "synthetic" else 0,
            )
        )
        tokens_by_source[source_id].append(int(tokens))
        chunks_by_source[source_id] += 1

    parent_rows: list[tuple[Any, ...]] = []
    n_chunks_by_parent: dict[str, int] = {}
    for chunk in chunks:
        n_chunks_by_parent[chunk["parent_id"]] = (
            n_chunks_by_parent.get(chunk["parent_id"], 0) + 1
        )
    for parent in parents:
        parent_rows.append(
            (
                parent["parent_id"],
                parent["source_id"],
                parent.get("kind") or source_specs[parent["source_id"]]["kind"],
                parent.get("title", "Parent"),
                json.dumps(parent.get("metadata", {}), sort_keys=True),
                parent["content"],
                n_chunks_by_parent.get(parent["parent_id"], 0),
            )
        )

    source_rows: list[tuple[Any, ...]] = []
    for source_id in sorted(source_specs):
        spec = source_specs[source_id]
        route = spec["route"]
        source_rows.append(
            (
                source_id,
                spec["path"],
                route,
                float(AUTHORITY_WEIGHTS[route]),
                1 if route == "synthetic" else 0,
                spec["kind"],
                "x" * 64,
                "a" * 64,
                1,
                chunks_by_source[source_id],
                sum(tokens_by_source[source_id]),
            )
        )

    matrix = np.asarray(vectors, dtype=np.float32)
    assert matrix.shape == (len(chunks), DIM)

    sqlite_path = pkg / "chunks.sqlite"
    connection = sqlite3.connect(str(sqlite_path))
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.executescript(_SQLITE_SCHEMA)
        embedding_json = json.dumps(EmbeddingInfo().model_dump(mode="json"))
        chunking_json = json.dumps(ChunkingInfo().model_dump(mode="json"))
        connection.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            [
                ("schema_version", "1"),
                ("kb_version", kb_version),
                ("embedding_json", embedding_json),
                ("chunking_json", chunking_json),
            ],
        )
        connection.executemany(
            "INSERT INTO sources(source_id, path, route, authority, synthetic, "
            "kind, xet_hash, file_sha256, records, chunks, tokens) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            source_rows,
        )
        connection.executemany(
            "INSERT INTO parents(parent_id, source_id, kind, title, metadata, "
            "content, n_chunks) VALUES (?, ?, ?, ?, ?, ?, ?)",
            parent_rows,
        )
        connection.executemany(
            "INSERT INTO chunks(id, parent_id, source_id, kind, title, content, "
            "token_count, chunk_index, authority, synthetic) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            chunk_rows,
        )
        connection.execute(
            "INSERT INTO chunks_fts(rowid, title, content) "
            "SELECT id, title, content FROM chunks"
        )
        connection.commit()
    finally:
        connection.close()

    vectors_path = pkg / "vectors.f32"
    vectors_path.write_bytes(matrix.astype("<f4").tobytes())

    manifest = Manifest(
        kb_version=kb_version,
        created_at="2026-01-01T00:00:00Z",
        bucket=BucketInfo(
            repo_id="test/cyber-kb",
            listed_at="2026-01-01T00:00:00Z",
        ),
        files=[],
        counts=ManifestCounts(
            files=0,
            sources=len(source_rows),
            records=len(source_rows),
            parents=len(parent_rows),
            chunks=len(chunk_rows),
            tokens=sum(int(row[6]) for row in chunk_rows),
            quarantine=0,
        ),
        checksums={
            "chunks.sqlite": sha256_file(sqlite_path),
            "vectors.f32": sha256_file(vectors_path),
        },
    )
    write_manifest(manifest, pkg / "manifest.json")
    return pkg


def _usage(model: str) -> Usage:
    return Usage(model=model, input_tokens=10, requests=1, cost_cny=0.0)


class FakeRouter:
    """In-memory router double recording calls and raising injectable errors."""

    def __init__(
        self,
        *,
        query_vector: np.ndarray | None = None,
        embed_error: Exception | None = None,
        rerank_error: Exception | None = None,
        embed_fallback: bool = False,
        rerank_fallback: bool = False,
        rerank_scores: dict[str, float] | None = None,
        default_rerank_score: float = 1.0,
    ) -> None:
        self._query_vector = (
            QUERY_VECTOR if query_vector is None else query_vector
        )
        self.embed_error = embed_error
        self.rerank_error = rerank_error
        self.embed_fallback = embed_fallback
        self.rerank_fallback = rerank_fallback
        self.rerank_scores = rerank_scores or {}
        self.default_rerank_score = default_rerank_score
        self._lock = threading.Lock()
        self.embed_calls: list[list[str]] = []
        self.rerank_calls: list[tuple[str, list[str], int]] = []

    def embed(self, texts: list[str]) -> EmbedResult:
        with self._lock:
            self.embed_calls.append(list(texts))
        if self.embed_error is not None:
            raise self.embed_error
        vector = np.asarray(self._query_vector, dtype=np.float32)
        vector = vector / np.linalg.norm(vector)
        matrix = np.stack([vector for _ in texts]).astype(np.float32)
        return EmbedResult(
            vectors=matrix,
            usage=_usage(EMBED_MODEL),
            model=EMBED_MODEL,
            fallback_used=self.embed_fallback,
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> RerankResult:
        docs = list(documents)
        with self._lock:
            self.rerank_calls.append((query, docs, top_n))
        if self.rerank_error is not None:
            raise self.rerank_error
        items = [
            RerankItem(
                index=index,
                score=float(
                    self.rerank_scores.get(doc, self.default_rerank_score)
                ),
            )
            for index, doc in enumerate(docs)
        ]
        items.sort(key=lambda item: item.score, reverse=True)
        return RerankResult(
            items=items[:top_n],
            usage=_usage(RERANK_MODEL),
            model=RERANK_MODEL,
            fallback_used=self.rerank_fallback,
        )


def open_kb(
    pkg: Path,
    router: FakeRouter | None = None,
    settings: Settings | None = None,
) -> KnowledgeBase:
    return KnowledgeBase.open(
        pkg,
        router=router,
        settings=settings or query_settings(),
    )


# ---------------------------------------------------------------------------
# Hybrid retrieval, RRF, parent collapse
# ---------------------------------------------------------------------------


def test_hybrid_rrf_and_parent_collapse(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p_auth",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "alpha",
        },
        {
            "parent_id": "p_auth",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "beta",
        },
        {
            "parent_id": "p_cur",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "gamma",
        },
        {
            "parent_id": "p_other",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "filler",
        },
    ]
    vectors = [
        sim_vector(0.95, axis=1),  # id 0: dense rank 1
        sim_vector(0.75, axis=2),  # id 1: dense rank 3
        sim_vector(0.85, axis=3),  # id 2: dense rank 2
        sim_vector(0.65, axis=4),  # id 3: dense rank 4
    ]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(rerank_error=RerankUnavailable("provider down"))

    with open_kb(pkg, router) as kb:
        response = kb.search("alpha beta gamma", top_k=2)

    assert isinstance(response, SearchResponse)
    assert response.kb_version == "v-test"
    assert response.candidates == 4
    # Both dense and BM25 contribute with authority weights and k=60:
    # id0 dense rank 1 + BM25 rank 1 (authority 1.0)
    # id1 dense rank 3 + BM25 rank 2 (authority 1.0) -> same parent as id0
    # id2 dense rank 2 + BM25 rank 3 (authority 0.85)
    expected_id0 = 1.0 / 61 + 1.0 / 61
    expected_id2 = 0.85 / 62 + 0.85 / 63
    assert [hit.chunk_id for hit in response.hits] == [0, 2]
    assert response.hits[0].parent_id == "p_auth"
    assert response.hits[1].parent_id == "p_cur"
    assert response.hits[0].score == pytest.approx(expected_id0, abs=1e-12)
    assert response.hits[1].score == pytest.approx(expected_id2, abs=1e-12)
    assert response.hits[0].rerank_score is None
    assert response.hits[1].rerank_score is None
    assert response.hits[0].authority == pytest.approx(1.0)
    assert response.hits[1].authority == pytest.approx(0.85)
    # Parent collapse skips the second chunk of p_auth and fills top_k=2.
    assert len(response.hits) == 2
    assert len({hit.parent_id for hit in response.hits}) == 2
    assert response.degraded == [
        Degradation(code="rerank_unavailable", detail="RerankUnavailable")
    ]
    # Embed and rerank were each invoked once for the trimmed fused set.
    assert router.embed_calls == [["alpha beta gamma"]]
    assert len(router.rerank_calls) == 1
    rerank_query, rerank_docs, rerank_top_n = router.rerank_calls[0]
    assert rerank_query == "alpha beta gamma"
    assert rerank_docs == ["alpha", "beta", "gamma", "filler"]
    assert rerank_top_n == 4


def test_filters_applied_before_topk_and_parent_collapse_fills_k(
    tmp_path: Path,
) -> None:
    chunks: list[dict[str, Any]] = []
    # 55 excluded noise chunks outrank every allowed chunk; a post-top-50
    # filter would drop them only after dense took its top candidates.
    for i in range(55):
        chunks.append(
            {
                "parent_id": f"p_noise_{i}",
                "source_id": "src_cur",
                "kind": "noise",
                "title": f"Noise {i}",
                "content": f"noise body {i}",
            }
        )
    # Synthetic chunk with high similarity must be excluded by default setting.
    chunks.append(
        {
            "parent_id": "p_syn",
            "source_id": "src_syn",
            "kind": "qa",
            "title": "Syn",
            "content": "synthetic answer",
        }
    )
    # Allowed curated qa chunks (ids 56..60).
    chunks.extend(
        [
            {
                "parent_id": "p_dup",
                "source_id": "src_cur",
                "kind": "qa",
                "title": "Dup A",
                "content": "dup first",
            },
            {
                "parent_id": "p_dup",
                "source_id": "src_cur",
                "kind": "qa",
                "title": "Dup B",
                "content": "dup second",
            },
            {
                "parent_id": "p_a",
                "source_id": "src_cur",
                "kind": "qa",
                "title": "A",
                "content": "a answer",
            },
            {
                "parent_id": "p_b",
                "source_id": "src_cur",
                "kind": "qa",
                "title": "B",
                "content": "b answer",
            },
            {
                "parent_id": "p_c",
                "source_id": "src_cur",
                "kind": "qa",
                "title": "C",
                "content": "c answer",
            },
        ]
    )
    vectors = [sim_vector(0.99, axis=(i % 1000) + 1) for i in range(55)]
    vectors.append(sim_vector(0.97, axis=100))  # id 55 synthetic
    vectors.extend(
        [
            sim_vector(0.90, axis=101),  # id 56 p_dup
            sim_vector(0.88, axis=102),  # id 57 p_dup
            sim_vector(0.80, axis=103),  # id 58 p_a
            sim_vector(0.70, axis=104),  # id 59 p_b
            sim_vector(0.60, axis=105),  # id 60 p_c
        ]
    )
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter()

    with open_kb(pkg, router) as kb:
        response = kb.search(
            "zzz",
            top_k=3,
            kind="qa",
            include_synthetic=False,
        )
        source_filtered = kb.search(
            "zzz", top_k=1, source="src_syn", kind="qa"
        )
        missing_filter = kb.search("zzz", top_k=3, source="no-such-source")

    assert response.candidates == 5
    assert [hit.chunk_id for hit in response.hits] == [56, 58, 59]
    assert [hit.parent_id for hit in response.hits] == [
        "p_dup",
        "p_a",
        "p_b",
    ]
    assert all(hit.synthetic is False for hit in response.hits)
    assert all(hit.kind == "qa" for hit in response.hits)
    assert all(hit.source_id == "src_cur" for hit in response.hits)
    # Constant rerank score leaves final = relevance_score * authority.
    assert all(
        hit.score == pytest.approx(0.85) for hit in response.hits
    )
    # Synthetic hits still surface when not excluded.
    assert [hit.chunk_id for hit in source_filtered.hits] == [55]
    assert source_filtered.hits[0].synthetic is True
    assert source_filtered.hits[0].source_id == "src_syn"
    assert missing_filter.hits == []
    assert missing_filter.candidates == 0


def test_synthetic_hit_downranked_for_equal_relevance(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p_auth",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Auth Doc",
            "content": "authoritative body text",
        },
        {
            "parent_id": "p_syn",
            "source_id": "src_syn",
            "kind": "qa",
            "title": "Syn Doc",
            "content": "synthetic body text",
        },
    ]
    vectors = [sim_vector(0.90, axis=1), sim_vector(0.95, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(default_rerank_score=0.8)

    with open_kb(pkg, router) as kb:
        response = kb.search("anything", top_k=5)

    assert len(response.hits) == 2
    first, second = response.hits
    assert isinstance(first, SearchHit)
    assert first.chunk_id == 0
    assert first.synthetic is False
    assert first.authority == pytest.approx(1.0)
    assert first.rerank_score == pytest.approx(0.8)
    assert first.score == pytest.approx(0.8 * 1.0)
    assert second.chunk_id == 1
    assert second.synthetic is True
    assert second.authority == pytest.approx(0.5)
    assert second.rerank_score == pytest.approx(0.8)
    assert second.score == pytest.approx(0.8 * 0.5)
    assert response.degraded == []
    assert response.candidates == 2


# ---------------------------------------------------------------------------
# Degradation paths
# ---------------------------------------------------------------------------


def test_embedding_unavailable_degrades_to_bm25_then_rerank(
    tmp_path: Path,
) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle one",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle two",
        },
    ]
    vectors = [sim_vector(0.9, axis=1), sim_vector(0.8, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(
        embed_error=RuntimeError("provider body sk-leaky-secret"),
        rerank_scores={"needle one": 0.1, "needle two": 0.9},
    )

    with open_kb(pkg, router) as kb:
        response = kb.search("needle", top_k=5)
        counters = kb.stats()

    assert [hit.chunk_id for hit in response.hits] == [1, 0]
    assert response.hits[0].rerank_score == pytest.approx(0.9)
    assert response.hits[0].score == pytest.approx(0.9 * 0.85)
    assert response.hits[1].rerank_score == pytest.approx(0.1)
    assert response.hits[1].score == pytest.approx(0.1 * 0.85)
    assert response.candidates == 2
    assert response.degraded == [
        Degradation(code="embedding_unavailable", detail="RuntimeError")
    ]
    assert "sk-leaky-secret" not in response.degraded[0].detail
    assert router.embed_calls == [["needle"]]
    assert len(router.rerank_calls) == 1
    assert router.rerank_calls[0][0] == "needle"
    assert router.rerank_calls[0][1] == ["needle one", "needle two"]
    assert counters["queries"] == 1
    assert counters["embedding_unavailable"] == 1
    assert counters["embedding_fallbacks"] == 0
    assert counters["rerank_unavailable"] == 0


def test_rerank_unavailable_degrades_to_rrf(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "one body",
        },
        {
            "parent_id": "p1",
            "source_id": "src_syn",
            "kind": "qa",
            "title": "Doc",
            "content": "two body",
        },
        {
            "parent_id": "p2",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "three body",
        },
    ]
    vectors = [
        sim_vector(0.90, axis=1),  # dense rank 2, authority 1.0
        sim_vector(0.95, axis=2),  # dense rank 1, authority 0.5
        sim_vector(0.80, axis=3),  # dense rank 3, authority 0.85
    ]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(
        rerank_error=RerankUnavailable("provider body sk-leaky-secret")
    )

    with open_kb(pkg, router) as kb:
        response = kb.search("nomatchtoken", top_k=5)
        counters = kb.stats()

    # Dense ranks: id1->1, id0->2, id2->3; authority-weighted RRF reorders.
    assert [hit.chunk_id for hit in response.hits] == [0, 2, 1]
    assert response.hits[0].score == pytest.approx(1.0 / 62)
    assert response.hits[1].score == pytest.approx(0.85 / 63)
    assert response.hits[2].score == pytest.approx(0.5 / 61)
    assert all(hit.rerank_score is None for hit in response.hits)
    assert response.candidates == 3
    assert response.degraded == [
        Degradation(code="rerank_unavailable", detail="RerankUnavailable")
    ]
    assert router.rerank_calls == [
        ("nomatchtoken", ["one body", "three body", "two body"], 3)
    ]
    assert counters["queries"] == 1
    assert counters["rerank_unavailable"] == 1
    assert counters["rerank_fallbacks"] == 0
    assert counters["embedding_unavailable"] == 0


def test_both_unavailable_returns_rrf_order_with_flags(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "needle alpha",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle beta",
        },
        {
            "parent_id": "p2",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle gamma",
        },
    ]
    vectors = [
        sim_vector(0.90, axis=1),
        sim_vector(0.85, axis=2),
        sim_vector(0.80, axis=3),
    ]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(
        embed_error=RuntimeError("embed failed: sk-body"),
        rerank_error=ValueError("rerank failed: sk-body"),
    )

    with open_kb(pkg, router) as kb:
        response = kb.search("needle", top_k=5)
        counters = kb.stats()

    assert [hit.chunk_id for hit in response.hits] == [0, 1, 2]
    assert response.hits[0].score == pytest.approx(1.0 / 61)
    assert response.hits[1].score == pytest.approx(0.85 / 62)
    assert response.hits[2].score == pytest.approx(0.85 / 63)
    assert all(hit.rerank_score is None for hit in response.hits)
    assert response.degraded == [
        Degradation(code="embedding_unavailable", detail="RuntimeError"),
        Degradation(code="rerank_unavailable", detail="ValueError"),
    ]
    assert counters["queries"] == 1
    assert counters["embedding_unavailable"] == 1
    assert counters["rerank_unavailable"] == 1
    assert len(router.rerank_calls) == 1

    # Without a router, both stages are skipped and flagged as degraded.
    with open_kb(pkg, None) as kb:
        no_router = kb.search("needle", top_k=5)
        no_router_counters = kb.stats()

    assert [hit.chunk_id for hit in no_router.hits] == [0, 1, 2]
    assert no_router.degraded == [
        Degradation(
            code="embedding_unavailable", detail="router_not_configured"
        ),
        Degradation(
            code="rerank_unavailable", detail="router_not_configured"
        ),
    ]
    assert no_router_counters["embedding_unavailable"] == 1
    assert no_router_counters["rerank_unavailable"] == 1


def test_pro_fallback_uses_free_and_sets_fallback_flag(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "needle one",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle two",
        },
    ]
    vectors = [sim_vector(0.9, axis=1), sim_vector(0.8, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter(
        embed_fallback=True,
        rerank_fallback=True,
        rerank_scores={"needle one": 0.4, "needle two": 0.6},
    )

    with open_kb(pkg, router) as kb:
        response = kb.search("needle", top_k=5)
        counters = kb.stats()

    assert [hit.chunk_id for hit in response.hits] == [1, 0]
    assert response.hits[0].score == pytest.approx(0.6 * 0.85)
    assert response.hits[1].score == pytest.approx(0.4 * 1.0)
    assert response.hits[0].rerank_score == pytest.approx(0.6)
    assert response.hits[1].rerank_score == pytest.approx(0.4)
    assert [item.code for item in response.degraded] == [
        "embedding_fallback_free",
        "rerank_fallback_free",
    ]
    assert all(item.detail for item in response.degraded)
    assert counters["queries"] == 1
    assert counters["embedding_fallbacks"] == 1
    assert counters["rerank_fallbacks"] == 1
    assert counters["embedding_unavailable"] == 0
    assert counters["rerank_unavailable"] == 0


def test_rerank_malformed_item_degrades_to_rrf(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "other body",
        },
    ]
    vectors = [sim_vector(0.9, axis=1), sim_vector(0.7, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)

    class MalformedRerankRouter(FakeRouter):
        def rerank(
            self,
            query: str,
            documents: list[str],
            top_n: int,
        ) -> RerankResult:
            self.rerank_calls.append((query, list(documents), top_n))
            return RerankResult(
                items=[
                    RerankItem(index=0, score="not-a-number"),  # type: ignore[arg-type]
                ],
                usage=_usage(RERANK_MODEL),
                model=RERANK_MODEL,
                fallback_used=False,
            )

    router = MalformedRerankRouter()
    with open_kb(pkg, router) as kb:
        response = kb.search("needle", top_k=5)
        counters = kb.stats()

    assert [hit.chunk_id for hit in response.hits] == [0, 1]
    assert all(hit.rerank_score is None for hit in response.hits)
    assert response.degraded == [
        Degradation(code="rerank_unavailable", detail="ValueError")
    ]
    assert counters["rerank_unavailable"] == 1
    assert counters["queries"] == 1


def test_bm25_database_error_degrades(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        },
    ]
    vectors = [sim_vector(0.9, axis=1)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)

    with open_kb(pkg, FakeRouter()) as kb:
        def boom(*args: Any, **kwargs: Any) -> list[int]:
            raise sqlite3.DatabaseError("database disk image is malformed")

        kb._bm25_search_locked = boom  # type: ignore[method-assign]
        response = kb.search("needle", top_k=5)

    assert [hit.chunk_id for hit in response.hits] == [0]
    assert response.degraded == [
        Degradation(code="bm25_unavailable", detail="DatabaseError")
    ]


def test_bm25_operational_error_degrades(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "other body",
        },
    ]
    vectors = [sim_vector(0.9, axis=1), sim_vector(0.7, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter()

    with open_kb(pkg, router) as kb:
        def boom(*args: Any, **kwargs: Any) -> list[int]:
            raise sqlite3.OperationalError("fts index corrupted")

        kb._bm25_search_locked = boom  # type: ignore[method-assign]
        response = kb.search("needle", top_k=5)

    # Dense still succeeds and rerank still runs.
    assert [hit.chunk_id for hit in response.hits] == [0, 1]
    assert response.degraded == [
        Degradation(code="bm25_unavailable", detail="OperationalError")
    ]
    assert response.candidates == 2

    with open_kb(pkg, None) as kb:
        def boom2(*args: Any, **kwargs: Any) -> list[int]:
            raise sqlite3.OperationalError("fts index corrupted")

        kb._bm25_search_locked = boom2  # type: ignore[method-assign]
        empty = kb.search("needle", top_k=5)

    assert empty.hits == []
    # No fused candidates: rerank is never attempted and stays unflagged.
    assert [item.code for item in empty.degraded] == [
        "embedding_unavailable",
        "bm25_unavailable",
    ]
    assert empty.candidates == 0


# ---------------------------------------------------------------------------
# Query normalization and FTS safety
# ---------------------------------------------------------------------------


def test_empty_whitespace_and_fts_operator_query_safe(
    tmp_path: Path,
) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "alpha beta gamma",
        },
    ]
    vectors = [sim_vector(0.9, axis=1), sim_vector(0.8, axis=2)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter()

    # fts_query: lowercase extraction, length filter, stopwords, dedupe, quoting.
    assert (
        fts_query("The AND the SQL injection's OR NEAR * \"")
        == '"sql" OR "injection" OR "near"'
    )
    assert (
        fts_query("alpha alpha ALPHA_beta quick")
        == '"alpha" OR "alpha_beta" OR "quick"'
    )
    assert fts_query("quick_brown") == '"quick_brown"'
    assert fts_query("SQL injection \"NEAR") == (
        '"sql" OR "injection" OR "near"'
    )
    assert (
        fts_query(
            "of to in for with on by is are was were be been this that "
            "from as at an it the and or not"
        )
        is None
    )
    assert fts_query("a 1 * \" '") is None
    assert fts_query("") is None
    assert fts_query("   \t\n") is None
    assert fts_query('"""" OR OR **') is None

    with open_kb(pkg, router) as kb:
        for query in ("", "   ", "\t\n", "  \r\n  "):
            response = kb.search(query)
            assert isinstance(response, SearchResponse)
            assert response.kb_version == "v-test"
            assert response.hits == []
            assert response.degraded == []
            assert response.candidates == 0
        # Empty queries never call the embedding provider.
        assert router.embed_calls == []

        operator_queries = (
            '"',
            "*",
            "OR",
            "NEAR",
            "AND NOT OR",
            'NEAR(beta) AND "alpha"',
            "alpha* OR beta",
            "))(( OR \"\" **",
            "needle",
        )
        for query in operator_queries:
            response = kb.search(query)
            assert isinstance(response, SearchResponse)
            assert isinstance(response.hits, list)
        counters = kb.stats()
        # Empty/whitespace queries return early and never count as queries.
        assert counters["queries"] == len(operator_queries)
        # Operators stay literal while ordinary tokens match.
        targeted = kb.search("needle")
        assert targeted.hits
        assert targeted.hits[0].chunk_id == 0


# ---------------------------------------------------------------------------
# get / bug / list_sources / stats / open / concurrency
# ---------------------------------------------------------------------------


def test_get_truncation_and_unknown_parent(tmp_path: Path) -> None:
    long_content = "abcdefghij" + "x" * 90
    chunks = [
        {
            "parent_id": "p_long",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Child",
            "content": "child",
        },
        {
            "parent_id": "p_other",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Child",
            "content": "other child",
        },
    ]
    parents = [
        {
            "parent_id": "p_long",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Long Parent",
            "metadata": {"cve": "CVE-2026-0001", "tags": ["a", "b"]},
            "content": long_content,
        },
        {
            "parent_id": "p_other",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Other Parent",
            "metadata": {},
            "content": "other text",
        },
    ]
    vectors = [sim_vector(0.5, axis=1), sim_vector(0.5, axis=2)]
    pkg = build_fixture(
        tmp_path, chunks=chunks, vectors=vectors, parents=parents
    )

    with open_kb(pkg, None) as kb:
        truncated = kb.get("p_long", max_chars=10)
        assert isinstance(truncated, GetResponse)
        assert truncated.found is True
        assert truncated.parent_id == "p_long"
        assert truncated.source_id == "src_auth"
        assert truncated.title == "Long Parent"
        assert truncated.kind == "advisory"
        assert truncated.text == long_content[:10]
        assert truncated.truncated is True
        assert truncated.metadata == {"cve": "CVE-2026-0001", "tags": ["a", "b"]}

        full = kb.get("p_long")
        assert full.text == long_content
        assert full.truncated is False

        exact = kb.get("p_long", max_chars=len(long_content))
        assert exact.truncated is False
        assert exact.text == long_content
        one_short = kb.get("p_long", max_chars=len(long_content) - 1)
        assert one_short.truncated is True

        # chunk_id only validates ownership; it never changes the response.
        owned = kb.get("p_long", chunk_id=0)
        assert owned.found is True
        assert owned.text == long_content
        foreign_chunk = kb.get("p_long", chunk_id=1)
        assert foreign_chunk.found is False
        assert foreign_chunk.parent_id == "p_long"
        assert foreign_chunk.source_id is None
        assert foreign_chunk.title is None
        assert foreign_chunk.kind is None
        assert foreign_chunk.text == ""
        assert foreign_chunk.truncated is False
        assert foreign_chunk.metadata is None
        missing_chunk = kb.get("p_long", chunk_id=999)
        assert missing_chunk.found is False

        unknown = kb.get("does-not-exist")
        assert unknown.found is False
        assert unknown.parent_id == "does-not-exist"
        assert unknown.source_id is None
        assert unknown.title is None
        assert unknown.kind is None
        assert unknown.text == ""
        assert unknown.truncated is False
        assert unknown.metadata is None


def test_bug_arvo_and_oss_fuzz_lookup_and_missing(tmp_path: Path) -> None:
    arvo_text = "ARVO " + "A" * 60
    oss_text = "OSS-FUZZ " + "B" * 70
    chunks = [
        {
            "parent_id": "arvo:10013",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "ARVO advisory",
            "content": "arvo child",
        },
        {
            "parent_id": "oss-fuzz:368076871",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "OSS-Fuzz report",
            "content": "oss child",
        },
    ]
    parents = [
        {
            "parent_id": "arvo:10013",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "ARVO advisory",
            "metadata": {},
            "content": arvo_text,
        },
        {
            "parent_id": "oss-fuzz:368076871",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "OSS-Fuzz report",
            "metadata": {},
            "content": oss_text,
        },
    ]
    vectors = [sim_vector(0.5, axis=1), sim_vector(0.5, axis=2)]
    pkg = build_fixture(
        tmp_path, chunks=chunks, vectors=vectors, parents=parents
    )

    with open_kb(pkg, None) as kb:
        arvo = kb.bug("arvo:10013")
        assert isinstance(arvo, BugResponse)
        assert arvo.found is True
        assert arvo.parent_id == "arvo:10013"
        assert arvo.source_id == "src_auth"
        assert arvo.title == "ARVO advisory"
        assert arvo.text == arvo_text
        assert arvo.truncated is False

        assert kb.bug("ARVO:10013").parent_id == "arvo:10013"
        assert kb.bug("10013").parent_id == "arvo:10013"
        assert kb.bug("  10013  ").parent_id == "arvo:10013"
        assert kb.bug("368076871").parent_id == "oss-fuzz:368076871"
        assert (
            kb.bug("oss-fuzz:368076871").parent_id
            == "oss-fuzz:368076871"
        )
        assert (
            kb.bug("  OSS_FUZZ:368076871 ").parent_id
            == "oss-fuzz:368076871"
        )

        # A prefixed input only tries that prefix.
        assert kb.bug("arvo:368076871").found is False
        assert kb.bug("oss-fuzz:10013").found is False
        # arvo is tried first for bare ids and wins when present under both.
        assert kb.bug("10013").parent_id == "arvo:10013"

        trunc = kb.bug("arvo:10013", max_chars=10)
        assert trunc.found is True
        assert trunc.text == arvo_text[:10]
        assert trunc.truncated is True

        for missing in ("missing:1", "999999", "", "   ", "arvo:", "oss-fuzz:"):
            result = kb.bug(missing)
            assert isinstance(result, BugResponse)
            assert result.found is False
            assert result.parent_id is None
            assert result.source_id is None
            assert result.title is None
            assert result.text == ""
            assert result.truncated is False


def test_open_rejects_incompatible_manifest(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "some body",
        }
    ]
    vectors = [sim_vector(0.5, axis=1)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    base = query_settings()

    with open_kb(pkg, None, base) as kb:
        assert isinstance(kb.stats(), dict)

    incompatible_settings = (
        replace(base, free_embed_model="other/embedding-model"),
        replace(base, pro_embed_model="Pro/other/embedding-model"),
        replace(base, free_rerank_model="other/reranker"),
        replace(base, pro_rerank_model="Pro/other/reranker"),
        replace(base, embed_dim=512),
    )
    for settings in incompatible_settings:
        with pytest.raises(ManifestIncompatible):
            KnowledgeBase.open(pkg, router=None, settings=settings)

    # Free/Pro tier selection is not required: same families in any tier open.
    swapped = replace(
        base,
        free_embed_model=base.pro_embed_model,
        pro_embed_model=base.free_embed_model,
        free_rerank_model=base.pro_rerank_model,
        pro_rerank_model=base.free_rerank_model,
    )
    with KnowledgeBase.open(pkg, router=None, settings=swapped) as kb:
        assert kb.stats()["kb_version"] == "v-test"

    # A malformed/incompatible manifest.json is also rejected.
    bad_pkg = tmp_path / "bad-pkg"
    shutil.copytree(pkg, bad_pkg)
    manifest_path = bad_pkg / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["embedding"]["provider"] = "other-provider"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ManifestIncompatible):
        KnowledgeBase.open(bad_pkg, router=None, settings=base)


def test_open_is_read_only(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        }
    ]
    vectors = [sim_vector(0.9, axis=1)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    before = {
        path.name: sha256_file(path)
        for path in sorted(pkg.iterdir())
        if path.is_file()
    }
    router = FakeRouter()

    with open_kb(pkg, router) as kb:
        response = kb.search("needle")
        assert len(response.hits) == 1
        assert kb.get("p0").found is True
        with pytest.raises(sqlite3.OperationalError):
            kb._connection.execute(
                "INSERT INTO meta(key, value) VALUES ('x', 'y')"
            )
        kb.stats()
        kb.list_sources()

    after = {
        path.name: sha256_file(path)
        for path in sorted(pkg.iterdir())
        if path.is_file()
    }
    assert after == before
    assert [path.name for path in sorted(pkg.iterdir())] == sorted(before)


def test_list_sources_and_stats_no_secrets(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_auth",
            "kind": "advisory",
            "title": "Doc",
            "content": "alpha body",
        },
        {
            "parent_id": "p1",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "beta body",
        },
        {
            "parent_id": "p2",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "gamma body",
        },
    ]
    vectors = [
        sim_vector(0.9, axis=1),
        sim_vector(0.8, axis=2),
        sim_vector(0.7, axis=3),
    ]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    settings = query_settings(
        siliconflow_api_key="sk-super-secret-value",
        auth_token="auth-super-secret-value",
    )
    router = FakeRouter()

    with open_kb(pkg, router, settings) as kb:
        kb.search("nomatch")
        kb.search("   ")
        sources = kb.list_sources()
        stats = kb.stats()

    assert [row["source_id"] for row in sources] == [
        "src_auth",
        "src_cur",
        "src_syn",
    ]
    by_id = {row["source_id"]: row for row in sources}
    assert by_id["src_auth"]["route"] == "authoritative"
    assert by_id["src_auth"]["authority"] == pytest.approx(1.0)
    assert by_id["src_auth"]["synthetic"] is False
    assert by_id["src_auth"]["kind"] == "advisory"
    assert by_id["src_auth"]["chunks"] == 1
    assert by_id["src_cur"]["chunks"] == 2
    assert by_id["src_syn"]["route"] == "synthetic"
    assert by_id["src_syn"]["synthetic"] is True
    assert by_id["src_syn"]["chunks"] == 0
    for row in sources:
        assert "content" not in row
        assert "metadata" not in row

    assert stats["kb_version"] == "v-test"
    assert stats["schema_version"] == 1
    assert stats["counts"]["chunks"] == 3
    assert stats["counts"]["parents"] == 3
    assert stats["counts"]["sources"] == 3
    assert stats["embedding"]["provider"] == "siliconflow"
    assert stats["embedding"]["dimensions"] == 1024
    assert stats["embedding"]["normalization"] == "l2"
    assert stats["rerank"]["provider"] == "siliconflow"
    assert stats["chunking"]["tokenizer"] == "BAAI/bge-m3"
    assert stats["package_bytes"] > 0
    # "nomatch" counts; the whitespace-only search returns early and does not.
    assert stats["queries"] == 1
    assert stats["embedding_fallbacks"] == 0
    assert stats["rerank_fallbacks"] == 0
    assert stats["embedding_unavailable"] == 0
    assert stats["rerank_unavailable"] == 0

    serialized = json.dumps(
        {"sources": sources, "stats": stats}, ensure_ascii=False
    )
    assert "sk-super-secret-value" not in serialized
    assert "auth-super-secret-value" not in serialized
    assert "api_key" not in serialized
    assert "auth_token" not in serialized


def test_concurrent_search_no_sqlite_error(tmp_path: Path) -> None:
    chunks = [
        {
            "parent_id": f"p{i}",
            "source_id": "src_auth" if i == 0 else "src_cur",
            "kind": "advisory" if i == 0 else "qa",
            "title": "Doc",
            "content": f"needle body {i}",
        }
        for i in range(6)
    ]
    vectors = [
        sim_vector(0.9 - 0.05 * i, axis=i + 1) for i in range(6)
    ]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    router = FakeRouter()

    with open_kb(pkg, router) as kb:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda _: kb.search("needle", top_k=3),
                    range(32),
                )
            )
        counters = kb.stats()

    assert len(results) == 32
    first_ids = [hit.chunk_id for hit in results[0].hits]
    assert len(first_ids) == 3
    for response in results:
        assert isinstance(response, SearchResponse)
        assert [hit.chunk_id for hit in response.hits] == first_ids
        assert response.degraded == []
    assert counters["queries"] == 32
    assert counters["embedding_unavailable"] == 0
    assert counters["rerank_unavailable"] == 0


def test_close_waits_for_in_flight_search_and_rejects_new_calls(
    tmp_path: Path,
) -> None:
    chunks = [
        {
            "parent_id": "p0",
            "source_id": "src_cur",
            "kind": "qa",
            "title": "Doc",
            "content": "needle body",
        }
    ]
    vectors = [sim_vector(0.9, axis=1)]
    pkg = build_fixture(tmp_path, chunks=chunks, vectors=vectors)
    started = threading.Event()
    release = threading.Event()

    class BlockingRouter(FakeRouter):
        def embed(self, texts: list[str]) -> EmbedResult:
            started.set()
            assert release.wait(timeout=5.0)
            return super().embed(texts)

    kb = open_kb(pkg, BlockingRouter())
    with ThreadPoolExecutor(max_workers=2) as pool:
        search_future = pool.submit(kb.search, "needle")
        assert started.wait(timeout=5.0)
        close_future = pool.submit(kb.close)
        # close() must wait for the in-flight search before releasing
        # resources instead of closing the connection under it.
        with pytest.raises(TimeoutError):
            close_future.result(timeout=0.2)
        release.set()
        response = search_future.result(timeout=5.0)
        close_future.result(timeout=5.0)

    assert [hit.chunk_id for hit in response.hits] == [0]
    assert response.degraded == []
    with pytest.raises(RuntimeError):
        kb.search("needle")
    with pytest.raises(RuntimeError):
        kb.get("p0")
    with pytest.raises(RuntimeError):
        kb.list_sources()
    with pytest.raises(RuntimeError):
        kb.stats()
