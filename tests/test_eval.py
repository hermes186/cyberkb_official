"""Tests for the CyberKB evaluation CLI and report schema."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest

from cyberkb import cli as cli_module
from cyberkb.config import Settings
from cyberkb.eval import (
    EVAL_TOP_K,
    REQUIRE_HEALTHY_MIN_HIT_AT_8,
    EvalInputError,
    _percentile_nearest_rank,
    _titles_match,
    normalize_title,
    run_eval,
)
from cyberkb.models import Degradation, SearchHit
from cyberkb.manifest import BucketInfo, Manifest, ManifestCounts, write_manifest
from cyberkb.retrieve import (
    GetResponse,
    KnowledgeBase,
    SearchResponse,
)
from cyberkb.siliconflow import (
    EmbedResult,
    RerankItem,
    RerankResult,
    Usage,
)

DIM = 1024
SECRET_KEY = "sk-test-secret-key-should-never-leak-0001"
SECRET_TOKEN = "test-auth-token-should-never-leak-0002"
TEST_SETTINGS = Settings(
    mode="serve",
    siliconflow_api_key=SECRET_KEY,
    auth_token=SECRET_TOKEN,
)

SESSION_SQLITE_SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_package(
    tmp_path: Path,
    *,
    chunks: list[dict[str, Any]],
    vectors: list[np.ndarray],
    parents: dict[str, dict[str, Any]],
    kb_version: str = "v-eval",
) -> Path:
    """Build a minimal read-only package directory understood by KnowledgeBase."""

    pkg = tmp_path / f"kb-{kb_version}"
    pkg.mkdir(parents=True, exist_ok=True)
    sqlite_path = pkg / "chunks.sqlite"
    connection = sqlite3.connect(str(sqlite_path))
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.executescript(SESSION_SQLITE_SCHEMA)
        connection.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            [
                ("schema_version", "1"),
                ("kb_version", kb_version),
                ("embedding_json", "{}"),
                ("chunking_json", "{}"),
            ],
        )
        connection.execute(
            "INSERT INTO sources(source_id, path, route, authority, synthetic, "
            "kind, xet_hash, file_sha256, records, chunks, tokens) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "src_eval",
                "eval.jsonl",
                "community",
                0.65,
                0,
                "qa",
                "x" * 64,
                "a" * 64,
                len(parents),
                len(chunks),
                sum(max(1, len(c["content"].split())) for c in chunks),
            ),
        )
        n_chunks_by_parent: dict[str, int] = {}
        for chunk in chunks:
            n_chunks_by_parent[chunk["parent_id"]] = (
                n_chunks_by_parent.get(chunk["parent_id"], 0) + 1
            )
        for parent_id, parent in parents.items():
            connection.execute(
                "INSERT INTO parents(parent_id, source_id, kind, title, "
                "metadata, content, n_chunks) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    parent_id,
                    "src_eval",
                    parent.get("kind", "qa"),
                    parent.get("title", parent_id),
                    "{}",
                    parent.get("content", f"parent body {parent_id}"),
                    n_chunks_by_parent.get(parent_id, 0),
                ),
            )
        for cid, chunk in enumerate(chunks):
            connection.execute(
                "INSERT INTO chunks(id, parent_id, source_id, kind, title, "
                "content, token_count, chunk_index, authority, synthetic) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    chunk["parent_id"],
                    "src_eval",
                    "qa",
                    chunk.get("title", chunk["parent_id"]),
                    chunk["content"],
                    max(1, len(chunk["content"].split())),
                    chunk.get("chunk_index", 0),
                    0.65,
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

    matrix = np.asarray(vectors, dtype="<f4")
    assert matrix.shape == (len(chunks), DIM)
    vectors_path = pkg / "vectors.f32"
    vectors_path.write_bytes(matrix.tobytes())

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
            sources=1,
            records=len(parents),
            parents=len(parents),
            chunks=len(chunks),
            tokens=sum(
                max(1, len(c["content"].split())) for c in chunks
            ),
            quarantine=0,
        ),
        checksums={
            "chunks.sqlite": _sha256_file(sqlite_path),
            "vectors.f32": _sha256_file(vectors_path),
        },
    )
    write_manifest(manifest, pkg / "manifest.json")
    return pkg


def _hit(
    chunk_id: int,
    parent_id: str,
    title: str,
    *,
    content: str = "SECRET-CHUNK-CONTENT-BODY",
    score: float = 1.0,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        parent_id=parent_id,
        title=title,
        source_id="src_eval",
        kind="qa",
        content=content,
        score=score,
        rerank_score=score,
        authority=0.65,
        synthetic=False,
    )


class ScriptedKB:
    """Fake KnowledgeBase returning preset responses and parent titles."""

    def __init__(
        self,
        *,
        responses: dict[str, SearchResponse],
        parent_titles: dict[str, str],
        kb_version: str = "v-eval",
    ) -> None:
        self._responses = responses
        self._parent_titles = parent_titles
        self._kb_version = kb_version
        self.search_calls: list[tuple[str, int]] = []
        self.get_calls: list[str] = []
        self.closed = False

    def search(
        self,
        query: str,
        top_k: int = 8,
        source: str | None = None,
        kind: str | None = None,
        include_synthetic: bool = True,
    ) -> SearchResponse:
        self.search_calls.append((query, top_k))
        response = self._responses[query]
        return SearchResponse(
            kb_version=self._kb_version,
            hits=response.hits[:top_k],
            degraded=response.degraded,
            candidates=response.candidates,
        )

    def get(
        self,
        parent_id: str,
        chunk_id: int | None = None,
        max_chars: int = 12000,
    ) -> GetResponse:
        self.get_calls.append(parent_id)
        if parent_id not in self._parent_titles:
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
        return GetResponse(
            found=True,
            parent_id=parent_id,
            source_id="src_eval",
            title=self._parent_titles[parent_id],
            kind="qa",
            text="",
            truncated=True,
            metadata=None,
        )

    def close(self) -> None:
        self.closed = True


def _write_queries(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _degraded(code: str) -> list[Degradation]:
    return [Degradation(code=code, detail="Unavailable")]


def _full_eval_scenario(tmp_path: Path) -> tuple[ScriptedKB, Path]:
    parent_titles = {
        "p1": "Some Target Title Long Enough",
        "p2": "Deep_Learning_Basics_Guide",
        "p3": "ShortTitle",
        "p4": "A_Very_Long_Target_Title_For_Substring",
        "p5": "Unique_Title_Five",
        "p6": "Something Else Entirely",
        "p9": "Deep_Learning_Basics_Guide",
    }
    responses = {
        "alpha query": SearchResponse(
            kb_version="v-eval",
            hits=[
                _hit(11, "p2", "Alpha_Title_With_A_Long_Name"),
                _hit(12, "p1", "Other"),
            ],
            degraded=[],
            candidates=2,
        ),
        "beta query": SearchResponse(
            kb_version="v-eval",
            hits=[
                _hit(21, "p9", "Deep_Learning_Basics_Guide"),
                _hit(22, "p8", "Completely Different Heading"),
            ],
            degraded=_degraded("rerank_fallback_free"),
            candidates=2,
        ),
        "gamma query": SearchResponse(
            kb_version="v-eval",
            hits=[
                _hit(31, "p4", "ShortTitle Extended Version"),
                _hit(32, "p5", "Another Title"),
                _hit(33, "p3", "Whatever"),
            ],
            degraded=_degraded("rerank_unavailable"),
            candidates=3,
        ),
        "delta query": SearchResponse(
            kb_version="v-eval",
            hits=[
                _hit(
                    41,
                    "p6",
                    "A Very Long Target Title For Substring - Part 2",
                ),
                _hit(42, "p4", "Unrelated Heading Text"),
            ],
            degraded=[],
            candidates=2,
        ),
        "epsilon query": SearchResponse(
            kb_version="v-eval",
            hits=[_hit(51, "p5", "Unique_Title_Five")],
            degraded=[],
            candidates=1,
        ),
        "zeta query": SearchResponse(
            kb_version="v-eval",
            hits=[_hit(61, "p1", "Some Target Title Long Enough")],
            degraded=[],
            candidates=1,
        ),
    }
    kb = ScriptedKB(responses=responses, parent_titles=parent_titles)
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {"qid": 1, "query": "alpha query", "targets": ["p1", "missing-x"], "qtype": "qa"},
            {"qid": "q2", "query": "beta query", "targets": ["p2"], "qtype": "qa"},
            {"qid": 3, "query": "gamma query", "targets": ["p3"], "qtype": "structured"},
            {"qid": 4, "query": "delta query", "targets": ["p4"], "qtype": "qa"},
            {"qid": 5, "query": "epsilon query", "targets": ["p5"], "qtype": "structured"},
            {"qid": 6, "query": "zeta query", "targets": [], "qtype": "qa"},
        ],
    )
    return kb, queries


def test_run_eval_strict_and_title_metrics_and_degraded_rate(
    tmp_path: Path,
) -> None:
    kb, queries_path = _full_eval_scenario(tmp_path)
    report_path = tmp_path / "reports" / "eval.json"

    report = run_eval(kb, queries_path, report_path)

    assert report_path.is_file()
    assert report["kb_version"] == "v-eval"
    for query, top_k in kb.search_calls:
        assert top_k == EVAL_TOP_K == 8
    assert len(kb.search_calls) == 6

    overall = report["overall"]
    assert overall["n"] == 6
    assert overall["hit@1"] == pytest.approx(1 / 6)
    assert overall["hit@8"] == pytest.approx(4 / 6)
    assert overall["title_hit@1"] == pytest.approx(3 / 6)
    assert overall["title_hit@8"] == pytest.approx(3 / 6)
    assert overall["degraded_rate"] == pytest.approx(2 / 6)
    assert overall["unknown_targets"] == 1

    qa = report["by_qtype"]["qa"]
    assert qa["n"] == 4
    assert qa["hit@1"] == pytest.approx(0.0)
    assert qa["hit@8"] == pytest.approx(2 / 4)
    assert qa["title_hit@1"] == pytest.approx(2 / 4)
    assert qa["title_hit@8"] == pytest.approx(2 / 4)
    assert qa["degraded_rate"] == pytest.approx(1 / 4)
    assert qa["unknown_targets"] == 1

    structured = report["by_qtype"]["structured"]
    assert structured["n"] == 2
    assert structured["hit@1"] == pytest.approx(1 / 2)
    assert structured["hit@8"] == pytest.approx(2 / 2)
    assert structured["title_hit@1"] == pytest.approx(1 / 2)
    assert structured["title_hit@8"] == pytest.approx(1 / 2)
    assert structured["degraded_rate"] == pytest.approx(1 / 2)
    assert structured["unknown_targets"] == 0

    records = {record["qid"]: record for record in report["queries"]}
    assert set(records) == {1, "q2", 3, 4, 5, 6}

    alpha = records[1]
    assert alpha["qtype"] == "qa"
    assert alpha["strict_rank"] == 2
    assert alpha["title_rank"] is None
    assert alpha["hit@1"] is False
    assert alpha["hit@8"] is True
    assert alpha["title_hit@1"] is False
    assert alpha["title_hit@8"] is False
    assert alpha["degraded"] == []
    assert alpha["degraded_flag"] is False
    assert alpha["unknown_targets"] == 1
    assert alpha["n_targets"] == 2
    assert alpha["latency_ms"] >= 0.0
    assert [hit["rank"] for hit in alpha["hits"]] == [1, 2]
    assert [hit["parent_id"] for hit in alpha["hits"]] == ["p2", "p1"]

    beta = records["q2"]
    assert beta["strict_rank"] is None
    assert beta["title_rank"] == 1
    assert beta["hit@1"] is False
    assert beta["hit@8"] is False
    assert beta["title_hit@1"] is True
    assert beta["title_hit@8"] is True
    assert beta["degraded"] == ["rerank_fallback_free"]
    assert beta["degraded_flag"] is True

    gamma = records[3]
    assert gamma["strict_rank"] == 3
    assert gamma["title_rank"] is None
    assert gamma["hit@8"] is True
    assert gamma["title_hit@8"] is False
    assert gamma["degraded"] == ["rerank_unavailable"]
    assert gamma["degraded_flag"] is True

    delta = records[4]
    assert delta["strict_rank"] == 2
    assert delta["title_rank"] == 1
    assert delta["title_hit@1"] is True
    assert delta["degraded"] == []

    epsilon = records[5]
    assert epsilon["strict_rank"] == 1
    assert epsilon["title_rank"] == 1
    assert epsilon["hit@1"] is True
    assert epsilon["title_hit@8"] is True

    zeta = records[6]
    assert zeta["strict_rank"] is None
    assert zeta["title_rank"] is None
    assert zeta["hit@8"] is False
    assert zeta["title_hit@8"] is False
    assert zeta["unknown_targets"] == 0

    assert overall["p50_ms"] >= 0.0
    assert overall["p95_ms"] >= overall["p50_ms"]
    assert report["gate"]["min_hit_at_8"] == REQUIRE_HEALTHY_MIN_HIT_AT_8 == 0.70
    assert report["gate"]["degraded_queries"] == 2
    assert report["gate"]["healthy"] is False


def test_run_eval_report_has_no_content_or_secrets(tmp_path: Path) -> None:
    secret_title = "SENSITIVE-TITLE-DO-NOT-LEAK-4242"
    secret_content = "TOPSECRET-CONTENT-BODY-987654321"
    secret_parent_title = "SECRET-PARENT-TITLE-DO-NOT-LEAK-1111"
    secret_query = "UNIQUE-RAW-QUERY-TEXT-DO-NOT-LEAK-7777"
    kb = ScriptedKB(
        responses={
            secret_query: SearchResponse(
                kb_version="v-eval",
                hits=[
                    _hit(
                        1,
                        "p-leak",
                        secret_title,
                        content=secret_content,
                    )
                ],
                degraded=_degraded("embedding_unavailable"),
                candidates=1,
            )
        },
        parent_titles={"p-leak": secret_parent_title},
    )
    queries_path = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {
                "qid": "leak-check",
                "query": secret_query,
                "targets": ["p-leak"],
                "qtype": "qa",
            }
        ],
    )
    report_path = tmp_path / "eval.json"

    report = run_eval(kb, queries_path, report_path)
    raw = report_path.read_text(encoding="utf-8")
    dumped = json.dumps(report, ensure_ascii=False)

    for forbidden in (
        secret_title,
        secret_content,
        secret_parent_title,
        secret_query,
        SECRET_KEY,
        SECRET_TOKEN,
    ):
        assert forbidden not in raw
        assert forbidden not in dumped
    record = report["queries"][0]
    assert record["degraded"] == ["embedding_unavailable"]
    assert "content" not in record
    assert "title" not in record
    assert "query" not in record
    for hit in record["hits"]:
        assert set(hit) >= {"rank", "chunk_id", "parent_id", "source_id", "kind"}
        assert "content" not in hit
        assert "title" not in hit

    parsed = json.loads(raw)
    assert parsed["queries"][0]["qid"] == "leak-check"


class _DummyRouter:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _install_fake_kb(
    monkeypatch: pytest.MonkeyPatch,
    kb: ScriptedKB,
) -> list[_DummyRouter]:
    routers: list[_DummyRouter] = []

    def _factory(package_dir: Path, settings: Settings):
        router = _DummyRouter()
        routers.append(router)
        return kb, router

    monkeypatch.setattr(cli_module, "_open_eval_kb", _factory)
    return routers


def test_eval_cli_default_and_require_healthy_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {"qid": 1, "query": "q1", "targets": ["p1"], "qtype": "qa"},
            {"qid": 2, "query": "q2", "targets": ["p2"], "qtype": "qa"},
        ],
    )

    def _degraded_miss_kb() -> ScriptedKB:
        return ScriptedKB(
            responses={
                "q1": SearchResponse(
                    kb_version="v-eval",
                    hits=[_hit(1, "wrong", "Wrong Title")],
                    degraded=_degraded("rerank_unavailable"),
                    candidates=1,
                ),
                "q2": SearchResponse(
                    kb_version="v-eval",
                    hits=[_hit(2, "wrong2", "Wrong Title 2")],
                    degraded=[],
                    candidates=1,
                ),
            },
            parent_titles={"p1": "Expected Title One", "p2": "Expected Title Two"},
        )

    package = tmp_path / "kb-v-eval"
    package.mkdir()

    # Default mode: report is written, exit code is 0 even when unhealthy.
    kb_default = _degraded_miss_kb()
    routers = _install_fake_kb(monkeypatch, kb_default)
    default_report = tmp_path / "out" / "default.json"
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(default_report),
        ]
    )
    assert rc == 0
    assert default_report.is_file()
    data = json.loads(default_report.read_text(encoding="utf-8"))
    assert data["overall"]["hit@8"] == 0.0
    assert data["overall"]["degraded_rate"] == pytest.approx(0.5)
    assert data["gate"]["healthy"] is False
    assert kb_default.closed is True
    assert routers and routers[0].closed is True

    # --require-healthy: report is still written first, then exit code is 1.
    kb_strict = _degraded_miss_kb()
    _install_fake_kb(monkeypatch, kb_strict)
    strict_report = tmp_path / "out" / "strict.json"
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(strict_report),
            "--require-healthy",
        ]
    )
    assert rc == 1
    assert strict_report.is_file()
    assert json.loads(strict_report.read_text(encoding="utf-8"))["gate"][
        "healthy"
    ] is False
    assert kb_strict.closed is True


def test_eval_cli_require_healthy_accepts_clean_exact_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    rows: list[dict[str, Any]] = []
    responses: dict[str, SearchResponse] = {}
    parent_titles: dict[str, str] = {}
    for index in range(10):
        query = f"boundary query {index}"
        rows.append(
            {"qid": index, "query": query, "targets": ["p-hit"], "qtype": "qa"}
        )
        if index < 7:
            hits = [_hit(index, "p-hit", "Boundary Target Title Enough Long")]
        else:
            hits = [_hit(index, "p-miss", "Unrelated Result Title")]
        responses[query] = SearchResponse(
            kb_version="v-eval",
            hits=hits,
            degraded=[],
            candidates=len(hits),
        )
    parent_titles["p-hit"] = "Boundary_Target_Title_Enough_Long"
    parent_titles["p-miss"] = "Unrelated Result Title"
    queries = _write_queries(tmp_path / "queries.jsonl", rows)
    package = tmp_path / "kb-v-eval"
    package.mkdir()

    kb = ScriptedKB(responses=responses, parent_titles=parent_titles)
    _install_fake_kb(monkeypatch, kb)
    report_path = tmp_path / "boundary.json"
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
            "--require-healthy",
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall"]["hit@8"] == pytest.approx(0.70)
    assert report["gate"]["healthy"] is True

    # 6/10 strict hits must fail the gate.
    responses["boundary query 6"] = SearchResponse(
        kb_version="v-eval",
        hits=[_hit(6, "p-miss", "Unrelated Result Title")],
        degraded=[],
        candidates=1,
    )
    kb_low = ScriptedKB(responses=responses, parent_titles=parent_titles)
    _install_fake_kb(monkeypatch, kb_low)
    low_report = tmp_path / "below.json"
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(low_report),
            "--require-healthy",
        ]
    )
    assert rc == 1
    assert json.loads(low_report.read_text(encoding="utf-8"))["gate"][
        "healthy"
    ] is False


def test_eval_cli_require_healthy_rejects_degraded_with_perfect_hit_at_8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {"qid": 1, "query": "degraded hit", "targets": ["p1"], "qtype": "qa"},
            {"qid": 2, "query": "clean hit", "targets": ["p2"], "qtype": "qa"},
        ],
    )
    kb = ScriptedKB(
        responses={
            "degraded hit": SearchResponse(
                kb_version="v-eval",
                hits=[_hit(1, "p1", "Target Title One Long Enough")],
                degraded=_degraded("rerank_unavailable"),
                candidates=1,
            ),
            "clean hit": SearchResponse(
                kb_version="v-eval",
                hits=[_hit(2, "p2", "Target Title Two Long Enough")],
                degraded=[],
                candidates=1,
            ),
        },
        parent_titles={
            "p1": "Target Title One Long Enough",
            "p2": "Target Title Two Long Enough",
        },
    )
    package = tmp_path / "kb-v-eval"
    package.mkdir()
    _install_fake_kb(monkeypatch, kb)
    report_path = tmp_path / "degraded-perfect.json"

    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
            "--require-healthy",
        ]
    )

    assert rc == 1
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall"]["hit@8"] == 1.0
    assert report["overall"]["degraded_rate"] == pytest.approx(0.5)
    assert report["gate"]["hit_at_8_pass"] is True
    assert report["gate"]["degraded_pass"] is False
    assert report["gate"]["degraded_queries"] == 1
    assert report["gate"]["healthy"] is False
    err = capsys.readouterr().err
    assert "degraded_queries=1" in err
    assert SECRET_KEY not in err


def test_run_eval_unknown_targets_and_empty_targets_are_miss(
    tmp_path: Path,
) -> None:
    kb = ScriptedKB(
        responses={
            "known query": SearchResponse(
                kb_version="v-eval",
                hits=[_hit(1, "p1", "Known Parent Title Here")],
                degraded=[],
                candidates=1,
            ),
            "unknown query": SearchResponse(
                kb_version="v-eval",
                hits=[_hit(2, "p1", "Known Parent Title Here")],
                degraded=[],
                candidates=1,
            ),
            "empty query": SearchResponse(
                kb_version="v-eval",
                hits=[_hit(3, "p1", "Known Parent Title Here")],
                degraded=[],
                candidates=1,
            ),
        },
        parent_titles={"p1": "Known Parent Title Here"},
    )
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {"qid": "k", "query": "known query", "targets": ["p1"]},
            {"qid": "u", "query": "unknown query", "targets": ["nope"]},
            {"qid": "e", "query": "empty query", "targets": []},
        ],
    )
    report = run_eval(kb, queries, tmp_path / "report.json")
    records = {r["qid"]: r for r in report["queries"]}
    assert records["k"]["qtype"] == "unspecified"
    assert records["k"]["strict_rank"] == 1
    assert records["k"]["title_rank"] == 1
    assert records["u"]["strict_rank"] is None
    assert records["u"]["title_rank"] is None
    assert records["u"]["unknown_targets"] == 1
    assert records["u"]["hit@8"] is False
    assert records["e"]["strict_rank"] is None
    assert records["e"]["title_rank"] is None
    assert records["e"]["hit@8"] is False
    assert records["e"]["unknown_targets"] == 0
    assert report["overall"]["unknown_targets"] == 1
    assert report["overall"]["hit@8"] == pytest.approx(1 / 3)


def test_title_match_normalization_rules() -> None:
    assert normalize_title("  Foo__Bar\tBaz  ") == "foo bar baz"
    assert normalize_title("Deep_Learning_Basics_Guide") == (
        "deep learning basics guide"
    )

    # Exact equality after normalization.
    assert (
        _titles_match(
            normalize_title("Foo_Bar_Baz"), normalize_title("foo bar baz")
        )
        is True
    )
    # Substring rule requires both normalized lengths >= 12.
    assert _titles_match(
        "a very long target title for substring",
        "a very long target title for substring - part 2",
    ) is True
    assert _titles_match(
        "a very long target title for substring - part 2",
        "a very long target title for substring",
    ) is True
    short = "short title"
    assert len(short) < 12
    assert _titles_match(short, short + " extended version") is False
    assert _titles_match(
        "abcd efgh ijk", "abcd efgh ijk lmn"
    ) is True
    assert _titles_match("", "") is False
    assert _titles_match("", "a very long target title") is False


def test_percentile_nearest_rank() -> None:
    values = [100.0, 400.0, 200.0, 300.0]
    assert _percentile_nearest_rank(values, 50) == 200.0
    assert _percentile_nearest_rank(values, 95) == 400.0
    assert _percentile_nearest_rank(values, 100) == 400.0
    assert _percentile_nearest_rank([42.0], 50) == 42.0
    assert _percentile_nearest_rank([42.0], 95) == 42.0
    with pytest.raises(ValueError):
        _percentile_nearest_rank([], 50)


def test_run_eval_signature_uses_knowledgebase_annotation() -> None:
    hints = get_type_hints(run_eval)
    assert hints["kb"] is KnowledgeBase
    assert hints["queries_path"] is Path
    assert hints["report_path"] is Path


@pytest.mark.parametrize(
    "bad_rows,needle",
    [
        (["not json"], "line 1"),
        (["[]"], "line 1"),
        ([json.dumps({"query": "q", "targets": []})], "qid"),
        (
            [json.dumps({"qid": True, "query": "q", "targets": []})],
            "qid",
        ),
        (
            [json.dumps({"qid": "", "query": "q", "targets": []})],
            "qid",
        ),
        ([json.dumps({"qid": 1, "targets": []})], "query"),
        ([json.dumps({"qid": 1, "query": "   ", "targets": []})], "query"),
        ([json.dumps({"qid": 1, "query": 123, "targets": []})], "query"),
        ([json.dumps({"qid": 1, "query": "q"})], "targets"),
        (
            [json.dumps({"qid": 1, "query": "q", "targets": "p1"})],
            "targets",
        ),
        (
            [json.dumps({"qid": 1, "query": "q", "targets": [123]})],
            "targets",
        ),
        (
            [json.dumps({"qid": 1, "query": "q", "targets": [""]})],
            "targets",
        ),
        (
            [json.dumps({"qid": 1, "query": "q", "targets": [], "qtype": 5})],
            "qtype",
        ),
        (
            [json.dumps({"qid": 1, "query": "q", "targets": [], "qtype": ""})],
            "qtype",
        ),
        (
            [
                json.dumps({"qid": 1, "query": "q1", "targets": []}),
                json.dumps({"qid": 1, "query": "q2", "targets": []}),
            ],
            "duplicate",
        ),
    ],
)
def test_eval_input_validation_rejects_malformed_lines(
    tmp_path: Path, bad_rows: list[str], needle: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
    kb = ScriptedKB(responses={}, parent_titles={})
    with pytest.raises(EvalInputError) as excinfo:
        run_eval(kb, path, tmp_path / "report.json")
    assert isinstance(excinfo.value, ValueError)
    assert needle in str(excinfo.value)


def test_eval_input_validation_skips_blank_lines_and_rejects_empty(
    tmp_path: Path,
) -> None:
    kb = ScriptedKB(
        responses={
            "ok query": SearchResponse(
                kb_version="v-eval",
                hits=[],
                degraded=[],
                candidates=0,
            )
        },
        parent_titles={},
    )
    path = tmp_path / "queries.jsonl"
    path.write_text(
        "\n"
        + json.dumps({"qid": "a", "query": "ok query", "targets": ["p1"]})
        + "\n   \n\n",
        encoding="utf-8",
    )
    report = run_eval(kb, path, tmp_path / "report.json")
    assert report["overall"]["n"] == 1
    assert report["queries"][0]["qtype"] == "unspecified"

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(EvalInputError) as excinfo:
        run_eval(kb, empty, tmp_path / "empty-report.json")
    assert "no queries" in str(excinfo.value)

    missing = tmp_path / "does-not-exist.jsonl"
    with pytest.raises(EvalInputError):
        run_eval(kb, missing, tmp_path / "missing-report.json")


def test_eval_cli_config_input_and_package_errors_are_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [{"qid": 1, "query": "q1", "targets": ["p1"]}],
    )
    report_path = tmp_path / "report.json"
    package = tmp_path / "pkg"
    package.mkdir()

    # Missing SILICONFLOW_API_KEY must fail before opening the package.
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
        ]
    )
    assert rc == 2
    assert not report_path.exists()
    assert "SILICONFLOW_API_KEY" in capsys.readouterr().err

    # Invalid KB_PORT is a config error and must exit with the documented code 2.
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    monkeypatch.setenv("KB_PORT", "not-a-port")
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
        ]
    )
    assert rc == 2
    assert not report_path.exists()
    err = capsys.readouterr().err
    assert "KB_PORT" in err
    assert SECRET_KEY not in err
    monkeypatch.delenv("KB_PORT", raising=False)

    # Malformed queries file: input error exits 1 and no report is written.
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    bad_queries = tmp_path / "bad.jsonl"
    bad_queries.write_text("not json\n", encoding="utf-8")
    kb = ScriptedKB(responses={}, parent_titles={})
    _install_fake_kb(monkeypatch, kb)
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(bad_queries),
            "--report",
            str(report_path),
        ]
    )
    assert rc == 1
    assert not report_path.exists()
    err = capsys.readouterr().err
    assert "eval failed" in err
    assert SECRET_KEY not in err
    assert kb.closed is True

    # Real (missing) package directory fails in KnowledgeBase.open (exit 1).
    monkeypatch.undo()
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(tmp_path / "no-such-package"),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "eval failed" in err
    assert SECRET_KEY not in err


class _FakeQueryRouter:
    """Fake ModelRouter double used to exercise real KnowledgeBase wiring."""

    instances: list["_FakeQueryRouter"] = []

    def __init__(self, api_key: str, settings: Settings, *, mode: str) -> None:
        self.api_key = api_key
        self.settings = settings
        self.mode = mode
        self.closed = False
        _FakeQueryRouter.instances.append(self)

    def embed(self, texts: list[str]) -> EmbedResult:
        vector = np.zeros(DIM, dtype=np.float32)
        vector[0] = 1.0
        matrix = np.stack([vector for _ in texts]).astype(np.float32)
        return EmbedResult(
            vectors=matrix,
            usage=Usage(
                model="BAAI/bge-m3",
                input_tokens=5,
                requests=1,
                cost_cny=0.0,
            ),
            model="BAAI/bge-m3",
            fallback_used=False,
        )

    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> RerankResult:
        scores = {
            "target chunk body": 0.9,
            "other chunk body": 0.1,
        }
        items = [
            RerankItem(
                index=index,
                score=scores.get(doc, 0.5),
            )
            for index, doc in enumerate(documents)
        ]
        items.sort(key=lambda item: item.score, reverse=True)
        return RerankResult(
            items=items[:top_n],
            usage=Usage(
                model="BAAI/bge-reranker-v2-m3",
                input_tokens=10,
                requests=1,
                cost_cny=0.0,
            ),
            model="BAAI/bge-reranker-v2-m3",
            fallback_used=False,
        )

    def close(self) -> None:
        self.closed = True


def test_eval_cli_real_package_with_fake_router_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _FakeQueryRouter.instances.clear()
    monkeypatch.setenv("SILICONFLOW_API_KEY", SECRET_KEY)

    vectors: list[np.ndarray] = []
    for axis in (0, 1):
        vector = np.zeros(DIM, dtype=np.float32)
        vector[axis] = 1.0
        vectors.append(vector)
    package = _build_package(
        tmp_path,
        chunks=[
            {
                "parent_id": "parent-target",
                "title": "Target_Document_Title_Long",
                "content": "target chunk body",
            },
            {
                "parent_id": "parent-other",
                "title": "Other_Document_Title_Long",
                "content": "other chunk body",
            },
        ],
        vectors=vectors,
        parents={
            "parent-target": {"title": "Target_Document_Title_Long"},
            "parent-other": {"title": "Other_Document_Title_Long"},
        },
    )
    queries = _write_queries(
        tmp_path / "queries.jsonl",
        [
            {
                "qid": "e2e-1",
                "query": "target query",
                "targets": ["parent-target"],
                "qtype": "qa",
            }
        ],
    )
    report_path = tmp_path / "e2e-report.json"

    monkeypatch.setattr(cli_module, "ModelRouter", _FakeQueryRouter)
    rc = cli_module.main(
        [
            "eval",
            "--package",
            str(package),
            "--queries",
            str(queries),
            "--report",
            str(report_path),
            "--require-healthy",
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall"]["hit@8"] == 1.0
    assert report["overall"]["title_hit@8"] == 1.0
    assert report["queries"][0]["hits"][0]["parent_id"] == "parent-target"
    assert _FakeQueryRouter.instances
    router = _FakeQueryRouter.instances[-1]
    assert router.mode == "query"
    assert router.api_key == SECRET_KEY
    assert router.closed is True


BENCH_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def test_bench_vector_search_pins_single_thread_env_before_import() -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "bench_vector_search.py"
    )
    env = dict(os.environ)
    for name in BENCH_THREAD_ENV_VARS:
        env[name] = "8"

    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--rows" in help_result.stdout

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--rows",
            "64",
            "--dim",
            "16",
            "--block-rows",
            "16",
            "--queries",
            "2",
            "--top-k",
            "4",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["rows"] == 64
    assert payload["dim"] == 16
    assert payload["block_rows"] == 16
    assert payload["queries"] == 2
    assert payload["p50_ms"] >= 0.0
    assert payload["p95_ms"] >= payload["p50_ms"]
    assert payload["thread_env"] == {
        name: "1" for name in BENCH_THREAD_ENV_VARS
    }
