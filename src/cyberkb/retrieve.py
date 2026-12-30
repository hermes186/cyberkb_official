"""Read-only hybrid retrieval over an immutable index package.

Combines memory-mapped dense vector search with SQLite FTS5 BM25, fuses both
ranked lists with authority-weighted reciprocal rank fusion (RRF), reranks the
fused candidates and degrades gracefully when a provider or SQLite stage is
unavailable.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from pydantic import ValidationError

from .config import Settings
from .manifest import (
    Manifest,
    ManifestIncompatible,
    load_manifest,
    verify_compatible,
)
from .models import Degradation, SearchHit
from .siliconflow import ModelRouter
from .vector_index import VectorIndex

_RRF_K = 60
_CANDIDATE_LIMIT = 50
_DEFAULT_MAX_CHARS = 12000
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "or",
        "not",
        "of",
        "to",
        "in",
        "for",
        "with",
        "on",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "this",
        "that",
        "from",
        "as",
        "at",
        "an",
        "it",
    }
)

_DEGRADED_EMBEDDING_UNAVAILABLE = "embedding_unavailable"
_DEGRADED_EMBEDDING_FALLBACK = "embedding_fallback_free"
_DEGRADED_BM25_UNAVAILABLE = "bm25_unavailable"
_DEGRADED_RERANK_UNAVAILABLE = "rerank_unavailable"
_DEGRADED_RERANK_FALLBACK = "rerank_fallback_free"
_DETAIL_ROUTER_NOT_CONFIGURED = "router_not_configured"
_DETAIL_FALLBACK_TO_FREE = "fallback_to_free"


@dataclass(frozen=True)
class SearchResponse:
    kb_version: str
    hits: list[SearchHit]
    degraded: list[Degradation]
    candidates: int


@dataclass
class GetResponse:
    found: bool
    parent_id: str
    source_id: str | None
    title: str | None
    kind: str | None
    text: str
    truncated: bool
    metadata: dict | None


@dataclass
class BugResponse:
    found: bool
    parent_id: str | None
    source_id: str | None
    title: str | None
    text: str
    truncated: bool


def fts_query(q: str) -> str | None:
    """Turn a natural-language query into a safe FTS5 OR query string."""

    if not q:
        return None
    tokens = _TOKEN_RE.findall(q.lower())
    seen: set[str] = set()
    quoted: list[str] = []
    for token in tokens:
        if len(token) < 2 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        escaped = token.replace('"', '""')
        quoted.append(f'"{escaped}"')
    if not quoted:
        return None
    return " OR ".join(quoted)


def _dedupe_degradations(items: Sequence[Degradation]) -> list[Degradation]:
    """Drop repeated degradation codes, keeping the first detail in order."""

    seen: set[str] = set()
    result: list[Degradation] = []
    for item in items:
        if item.code in seen:
            continue
        seen.add(item.code)
        result.append(item)
    return result


class KnowledgeBase:
    """Read-only retrieval view over a validated immutable package."""

    def __init__(
        self,
        *,
        package_dir: Path,
        manifest: Manifest,
        router: ModelRouter | None,
        connection: sqlite3.Connection,
        vectors: VectorIndex,
        source_arr: np.ndarray,
        kind_arr: np.ndarray,
        synthetic_arr: np.ndarray,
        authority_arr: np.ndarray,
    ) -> None:
        self._package_dir = package_dir
        self._manifest = manifest
        self._router = router
        self._connection = connection
        self._vectors = vectors
        self._source_arr = source_arr
        self._kind_arr = kind_arr
        self._synthetic_arr = synthetic_arr
        self._authority_arr = authority_arr
        self._n_chunks = len(source_arr)
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_cond = threading.Condition(self._lifecycle_lock)
        self._active_ops = 0
        self._counters: dict[str, int] = {
            "queries": 0,
            "embedding_fallbacks": 0,
            "rerank_fallbacks": 0,
            "embedding_unavailable": 0,
            "rerank_unavailable": 0,
        }
        self._closed = False

    @classmethod
    def open(
        cls,
        package_dir: Path,
        *,
        router: ModelRouter | None,
        settings: Settings,
    ) -> "KnowledgeBase":
        package_dir = Path(package_dir)
        manifest_path = package_dir / "manifest.json"
        try:
            manifest = load_manifest(manifest_path)
        except ValidationError as exc:
            errors = exc.errors()
            message = errors[0].get("msg", str(exc)) if errors else str(exc)
            raise ManifestIncompatible(f"invalid manifest: {message}") from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ManifestIncompatible(
                f"invalid manifest JSON: {type(exc).__name__}"
            ) from None
        verify_compatible(manifest, settings)

        sqlite_path = package_dir / "chunks.sqlite"
        readonly_uri = f"{sqlite_path.resolve().as_uri()}?mode=ro&immutable=1"
        connection = sqlite3.connect(
            readonly_uri,
            uri=True,
            check_same_thread=False,
        )
        vectors: VectorIndex | None = None
        try:
            connection.execute("PRAGMA query_only=ON")
            rows = connection.execute(
                "SELECT id, source_id, kind, synthetic, authority "
                "FROM chunks ORDER BY id"
            ).fetchall()
            n_chunks = int(manifest.counts.chunks)
            if len(rows) != n_chunks:
                raise ValueError(
                    f"chunks row count {len(rows)} does not match manifest "
                    f"counts.chunks {n_chunks}"
                )
            source_list: list[str] = [""] * n_chunks
            kind_list: list[str] = [""] * n_chunks
            synthetic_arr = np.zeros(n_chunks, dtype=bool)
            authority_arr = np.zeros(n_chunks, dtype=np.float64)
            seen = bytearray(n_chunks)
            for row in rows:
                chunk_id = int(row[0])
                if chunk_id < 0 or chunk_id >= n_chunks or seen[chunk_id]:
                    raise ValueError(
                        "chunk ids must be contiguous from 0 to "
                        f"{n_chunks - 1}"
                    )
                seen[chunk_id] = 1
                source_list[chunk_id] = str(row[1])
                kind_list[chunk_id] = str(row[2])
                synthetic_arr[chunk_id] = bool(row[3])
                authority_arr[chunk_id] = float(row[4])
            vectors = VectorIndex(
                package_dir / "vectors.f32",
                n=n_chunks,
                dim=manifest.embedding.dimensions,
            )
            source_arr = np.array(source_list, dtype=object)
            kind_arr = np.array(kind_list, dtype=object)
        except Exception:
            if vectors is not None:
                vectors.close()
            connection.close()
            raise

        return cls(
            package_dir=package_dir,
            manifest=manifest,
            router=router,
            connection=connection,
            vectors=vectors,
            source_arr=source_arr,
            kind_arr=kind_arr,
            synthetic_arr=synthetic_arr,
            authority_arr=authority_arr,
        )

    def __enter__(self) -> "KnowledgeBase":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextmanager
    def _operation(self) -> Iterator[None]:
        """Track an in-flight public call so ``close`` can wait for it."""

        with self._lifecycle_cond:
            if self._closed:
                raise RuntimeError("KnowledgeBase is closed")
            self._active_ops += 1
        try:
            yield
        finally:
            with self._lifecycle_cond:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._lifecycle_cond.notify_all()

    def _increment(self, key: str) -> None:
        with self._lock:
            self._counters[key] += 1

    def _build_allowed_mask(
        self,
        source: str | None,
        kind: str | None,
        include_synthetic: bool,
    ) -> np.ndarray:
        allowed = np.ones(self._n_chunks, dtype=bool)
        if source is not None:
            allowed &= self._source_arr == source
        if kind is not None:
            allowed &= self._kind_arr == kind
        if not include_synthetic:
            allowed &= ~self._synthetic_arr
        return allowed

    def _bm25_search_locked(
        self,
        fts: str,
        source: str | None,
        kind: str | None,
        include_synthetic: bool,
    ) -> list[int]:
        sql = (
            "SELECT f.rowid FROM chunks_fts f "
            "JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH ?"
        )
        params: list[Any] = [fts]
        if source is not None:
            sql += " AND c.source_id = ?"
            params.append(source)
        if kind is not None:
            sql += " AND c.kind = ?"
            params.append(kind)
        if not include_synthetic:
            sql += " AND c.synthetic = 0"
        sql += " ORDER BY bm25(chunks_fts), f.rowid LIMIT ?"
        params.append(_CANDIDATE_LIMIT)
        rows = self._connection.execute(sql, params).fetchall()
        return [int(row[0]) for row in rows]

    def _fetch_chunks_locked(self, ids: Sequence[int]) -> dict[int, tuple]:
        if not ids:
            return {}
        placeholders = ", ".join("?" for _ in ids)
        rows = self._connection.execute(
            "SELECT id, parent_id, title, source_id, kind, content, "
            "authority, synthetic FROM chunks "
            f"WHERE id IN ({placeholders})",
            list(ids),
        ).fetchall()
        return {int(row[0]): row for row in rows}

    def search(
        self,
        query: str,
        top_k: int = 8,
        source: str | None = None,
        kind: str | None = None,
        include_synthetic: bool = True,
    ) -> SearchResponse:
        with self._operation():
            return self._search(
                query,
                top_k=top_k,
                source=source,
                kind=kind,
                include_synthetic=include_synthetic,
            )

    def _search(
        self,
        query: str,
        top_k: int = 8,
        source: str | None = None,
        kind: str | None = None,
        include_synthetic: bool = True,
    ) -> SearchResponse:
        query_text = (query or "").strip()
        kb_version = self._manifest.kb_version
        if not query_text or top_k <= 0:
            return SearchResponse(
                kb_version=kb_version,
                hits=[],
                degraded=[],
                candidates=0,
            )
        with self._lock:
            self._counters["queries"] += 1

        degraded: list[Degradation] = []
        allowed = self._build_allowed_mask(source, kind, include_synthetic)

        dense_ids: list[int] = []
        if self._router is None:
            degraded.append(
                Degradation(
                    _DEGRADED_EMBEDDING_UNAVAILABLE,
                    _DETAIL_ROUTER_NOT_CONFIGURED,
                )
            )
            self._increment("embedding_unavailable")
        else:
            try:
                embed_result = self._router.embed([query_text])
            except Exception as exc:
                degraded.append(
                    Degradation(
                        _DEGRADED_EMBEDDING_UNAVAILABLE,
                        type(exc).__name__,
                    )
                )
                self._increment("embedding_unavailable")
            else:
                if embed_result.fallback_used:
                    degraded.append(
                        Degradation(
                            _DEGRADED_EMBEDDING_FALLBACK,
                            _DETAIL_FALLBACK_TO_FREE,
                        )
                    )
                    self._increment("embedding_fallbacks")
                try:
                    matrix = np.asarray(
                        embed_result.vectors, dtype=np.float32
                    )
                    if matrix.ndim == 2:
                        if matrix.shape[0] < 1:
                            raise ValueError("embedding result has no vectors")
                        query_vector = matrix[0]
                    elif matrix.ndim == 1:
                        query_vector = matrix
                    else:
                        raise ValueError("embedding result has invalid shape")
                    norm = float(
                        np.linalg.norm(query_vector.astype(np.float64))
                    )
                    if not math.isfinite(norm) or norm == 0.0:
                        raise ValueError(
                            "embedding vector has zero or non-finite norm"
                        )
                    query_vector = (
                        query_vector.astype(np.float64) / norm
                    ).astype(np.float32)
                    dense_ids = [
                        cid
                        for cid, _ in self._vectors.search(
                            query_vector, _CANDIDATE_LIMIT, allowed
                        )
                    ]
                except Exception as exc:
                    degraded.append(
                        Degradation(
                            _DEGRADED_EMBEDDING_UNAVAILABLE,
                            type(exc).__name__,
                        )
                    )
                    self._increment("embedding_unavailable")
                    dense_ids = []

        bm25_ids: list[int] = []
        fts = fts_query(query_text)
        if fts is not None:
            try:
                with self._lock:
                    bm25_ids = self._bm25_search_locked(
                        fts, source, kind, include_synthetic
                    )
            except sqlite3.DatabaseError as exc:
                degraded.append(
                    Degradation(
                        _DEGRADED_BM25_UNAVAILABLE,
                        type(exc).__name__,
                    )
                )
                bm25_ids = []

        fused_scores: dict[int, float] = {}

        def add_rrf(cids: Sequence[int]) -> None:
            for rank, cid in enumerate(cids, start=1):
                if cid < 0 or cid >= self._n_chunks:
                    continue
                authority = float(self._authority_arr[cid])
                fused_scores[cid] = (
                    fused_scores.get(cid, 0.0)
                    + authority / (_RRF_K + rank)
                )

        add_rrf(dense_ids)
        add_rrf(bm25_ids)
        fused = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:_CANDIDATE_LIMIT]
        if not fused:
            return SearchResponse(
                kb_version=kb_version,
                hits=[],
                degraded=_dedupe_degradations(degraded),
                candidates=0,
            )

        fused_ids = [cid for cid, _ in fused]
        fused_rrf = {cid: score for cid, score in fused}
        with self._lock:
            rows_by_id = self._fetch_chunks_locked(fused_ids)
        fused_ids = [cid for cid in fused_ids if cid in rows_by_id]
        if not fused_ids:
            return SearchResponse(
                kb_version=kb_version,
                hits=[],
                degraded=_dedupe_degradations(degraded),
                candidates=0,
            )
        candidates = len(fused_ids)
        documents = [rows_by_id[cid][5] for cid in fused_ids]

        rerank_degraded = False
        rerank_scores: dict[int, float | None] = {}
        final_scores: dict[int, float] = {}
        if self._router is None:
            degraded.append(
                Degradation(
                    _DEGRADED_RERANK_UNAVAILABLE,
                    _DETAIL_ROUTER_NOT_CONFIGURED,
                )
            )
            self._increment("rerank_unavailable")
            rerank_degraded = True
        else:
            try:
                rerank_result = self._router.rerank(
                    query_text,
                    documents,
                    top_n=len(documents),
                )
                if rerank_result.fallback_used:
                    degraded.append(
                        Degradation(
                            _DEGRADED_RERANK_FALLBACK,
                            _DETAIL_FALLBACK_TO_FREE,
                        )
                    )
                    self._increment("rerank_fallbacks")
                for cid in fused_ids:
                    final_scores[cid] = 0.0
                    rerank_scores[cid] = None
                for item in rerank_result.items:
                    index = item.index
                    if isinstance(index, bool) or not isinstance(
                        index, (int, np.integer)
                    ):
                        continue
                    index = int(index)
                    if not 0 <= index < len(fused_ids):
                        continue
                    score = float(item.score)
                    if not math.isfinite(score):
                        continue
                    cid = fused_ids[index]
                    rerank_scores[cid] = score
                    final_scores[cid] = score * float(
                        self._authority_arr[cid]
                    )
            except Exception as exc:
                degraded.append(
                    Degradation(
                        _DEGRADED_RERANK_UNAVAILABLE,
                        type(exc).__name__,
                    )
                )
                self._increment("rerank_unavailable")
                rerank_degraded = True
                rerank_scores.clear()
                final_scores.clear()

        if rerank_degraded:
            scored: list[tuple[int, float, float | None]] = [
                (cid, fused_rrf[cid], None) for cid in fused_ids
            ]
        else:
            scored = [
                (
                    cid,
                    final_scores.get(cid, 0.0),
                    rerank_scores.get(cid),
                )
                for cid in fused_ids
            ]
        scored.sort(key=lambda entry: (-entry[1], entry[0]))

        hits: list[SearchHit] = []
        seen_parents: set[str] = set()
        for cid, score, rerank_score in scored:
            if len(hits) >= top_k:
                break
            row = rows_by_id.get(cid)
            if row is None:
                continue
            parent_id = row[1]
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            hits.append(
                SearchHit(
                    chunk_id=int(cid),
                    parent_id=parent_id,
                    title=row[2],
                    source_id=row[3],
                    kind=row[4],
                    content=row[5],
                    score=float(score),
                    rerank_score=(
                        None
                        if rerank_score is None
                        else float(rerank_score)
                    ),
                    authority=float(row[6]),
                    synthetic=bool(row[7]),
                )
            )

        return SearchResponse(
            kb_version=kb_version,
            hits=hits,
            degraded=_dedupe_degradations(degraded),
            candidates=candidates,
        )

    def get(
        self,
        parent_id: str,
        chunk_id: int | None = None,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> GetResponse:
        with self._operation():
            return self._get(
                parent_id, chunk_id=chunk_id, max_chars=max_chars
            )

    def _get(
        self,
        parent_id: str,
        chunk_id: int | None = None,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> GetResponse:
        with self._lock:
            if chunk_id is not None:
                owned = self._connection.execute(
                    "SELECT 1 FROM chunks WHERE id = ? AND parent_id = ?",
                    (int(chunk_id), parent_id),
                ).fetchone()
                if owned is None:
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
            row = self._connection.execute(
                "SELECT parent_id, source_id, kind, title, metadata, "
                "content FROM parents WHERE parent_id = ?",
                (parent_id,),
            ).fetchone()
        if row is None:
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
        content = str(row[5])
        limit = max(0, int(max_chars))
        text = content[:limit]
        truncated = len(content) > limit
        metadata: dict | None
        try:
            parsed = json.loads(row[4])
        except (TypeError, ValueError):
            metadata = None
        else:
            metadata = parsed if isinstance(parsed, dict) else None
        return GetResponse(
            found=True,
            parent_id=str(row[0]),
            source_id=row[1],
            title=row[3],
            kind=row[2],
            text=text,
            truncated=truncated,
            metadata=metadata,
        )

    def bug(
        self,
        defect_id: str,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> BugResponse:
        with self._operation():
            return self._bug(defect_id, max_chars=max_chars)

    def _bug(
        self,
        defect_id: str,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> BugResponse:
        normalized = (defect_id or "").strip().lower().replace("_", "-")
        candidates: list[str] = []
        if normalized.startswith("arvo:"):
            ident = normalized[len("arvo:") :].strip()
            if ident:
                candidates.append(f"arvo:{ident}")
        elif normalized.startswith("oss-fuzz:"):
            ident = normalized[len("oss-fuzz:") :].strip()
            if ident:
                candidates.append(f"oss-fuzz:{ident}")
        elif normalized:
            candidates.append(f"arvo:{normalized}")
            candidates.append(f"oss-fuzz:{normalized}")

        for parent_id in candidates:
            response = self._get(parent_id, max_chars=max_chars)
            if response.found:
                return BugResponse(
                    found=True,
                    parent_id=response.parent_id,
                    source_id=response.source_id,
                    title=response.title,
                    text=response.text,
                    truncated=response.truncated,
                )
        return BugResponse(
            found=False,
            parent_id=None,
            source_id=None,
            title=None,
            text="",
            truncated=False,
        )

    def list_sources(self) -> list[dict]:
        with self._operation():
            return self._list_sources()

    def _list_sources(self) -> list[dict]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT source_id, path, route, authority, synthetic, kind, "
                "xet_hash, file_sha256, records, chunks, tokens "
                "FROM sources ORDER BY source_id"
            ).fetchall()
        return [
            {
                "source_id": row[0],
                "path": row[1],
                "route": row[2],
                "authority": (
                    float(row[3]) if row[3] is not None else None
                ),
                "synthetic": bool(row[4]),
                "kind": row[5],
                "xet_hash": row[6],
                "file_sha256": row[7],
                "records": int(row[8]) if row[8] is not None else 0,
                "chunks": int(row[9]) if row[9] is not None else 0,
                "tokens": int(row[10]) if row[10] is not None else 0,
            }
            for row in rows
        ]

    def stats(self) -> dict:
        with self._operation():
            return self._stats()

    def _stats(self) -> dict:
        manifest = self._manifest
        with self._lock:
            counters = dict(self._counters)
        package_bytes = 0
        try:
            for path in self._package_dir.iterdir():
                if path.is_file():
                    package_bytes += path.stat().st_size
        except OSError:
            package_bytes = 0
        return {
            "kb_version": manifest.kb_version,
            "schema_version": manifest.schema_version,
            "created_at": manifest.created_at,
            "counts": manifest.counts.model_dump(mode="json"),
            "embedding": manifest.embedding.model_dump(mode="json"),
            "rerank": manifest.rerank.model_dump(mode="json"),
            "chunking": manifest.chunking.model_dump(mode="json"),
            "package_bytes": package_bytes,
            "queries": counters["queries"],
            "embedding_fallbacks": counters["embedding_fallbacks"],
            "rerank_fallbacks": counters["rerank_fallbacks"],
            "embedding_unavailable": counters["embedding_unavailable"],
            "rerank_unavailable": counters["rerank_unavailable"],
        }

    def close(self) -> None:
        with self._lifecycle_cond:
            if self._closed:
                return
            self._closed = True
            while self._active_ops > 0:
                self._lifecycle_cond.wait()
            connection = self._connection
            vectors = self._vectors
        try:
            vectors.close()
        finally:
            connection.close()
