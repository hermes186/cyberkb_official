"""Offline retrieval evaluation for CyberKB.

``run_eval`` runs each JSONL query against a :class:`KnowledgeBase` with
``top_k=8`` and writes a JSON report containing strict and title-level hit
metrics, degradation codes, per-query latency and aggregate latency
percentiles. The report never contains raw query text, chunk/parent content,
titles or credentials — only identifiers, metric flags, degradation codes and
timings.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .package import atomic_write_json
from .retrieve import KnowledgeBase

# The 40-query empirical trial baseline (7600 chunks, free bge-m3 embed +
# free bge-reranker-v2-m3 rerank) scored strict hit@8 = 0.70. The
# ``--require-healthy`` gate treats that value as the minimum acceptable
# overall strict hit@8.
REQUIRE_HEALTHY_MIN_HIT_AT_8 = 0.70
EVAL_TOP_K = 8
TITLE_SUBSTRING_MIN_LEN = 12
_DEFAULT_QTYPE = "unspecified"
_REPORT_SCHEMA_VERSION = 1


class EvalInputError(ValueError):
    """Raised when the JSONL query file is missing or malformed."""


@dataclass(frozen=True)
class _Query:
    qid: int | str
    query: str
    targets: tuple[str, ...]
    qtype: str


def normalize_title(value: str) -> str:
    """Lowercase, map underscores to spaces, collapse whitespace, strip."""

    return " ".join((value or "").lower().replace("_", " ").split())


def _titles_match(hit_title: str, target_title: str) -> bool:
    """Compare two already-normalized titles using the trial's rule.

    Titles match when equal, or when both are at least
    ``TITLE_SUBSTRING_MIN_LEN`` (12) characters and one is a substring of
    the other.
    """

    if not hit_title or not target_title:
        return False
    if hit_title == target_title:
        return True
    return (
        len(hit_title) >= TITLE_SUBSTRING_MIN_LEN
        and len(target_title) >= TITLE_SUBSTRING_MIN_LEN
        and (hit_title in target_title or target_title in hit_title)
    )


def _percentile_nearest_rank(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (no interpolation), pure Python."""

    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(float(value) for value in values)
    n = len(ordered)
    rank = math.ceil((pct / 100.0) * n - 1e-12)
    rank = min(max(rank, 1), n)
    return ordered[rank - 1]


def _load_queries(queries_path: Path) -> list[_Query]:
    path = Path(queries_path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalInputError(
            f"cannot read queries file {path.name}: {type(exc).__name__}"
        ) from None

    queries: list[_Query] = []
    seen_qids: set[tuple[str, int | str]] = set()
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            raise EvalInputError(
                f"{path.name}: line {line_no}: invalid JSON"
            ) from None
        if not isinstance(payload, dict):
            raise EvalInputError(
                f"{path.name}: line {line_no}: each line must be a JSON object"
            )

        if "qid" not in payload:
            raise EvalInputError(
                f"{path.name}: line {line_no}: missing required field 'qid'"
            )
        qid = payload["qid"]
        if isinstance(qid, bool) or not isinstance(qid, (int, str)):
            raise EvalInputError(
                f"{path.name}: line {line_no}: 'qid' must be a string or integer"
            )
        if isinstance(qid, str):
            qid = qid.strip()
            if not qid:
                raise EvalInputError(
                    f"{path.name}: line {line_no}: 'qid' must not be empty"
                )
        qid_key = (type(qid).__name__, qid)
        if qid_key in seen_qids:
            raise EvalInputError(
                f"{path.name}: line {line_no}: duplicate qid {qid!r}"
            )
        seen_qids.add(qid_key)

        if "query" not in payload:
            raise EvalInputError(
                f"{path.name}: line {line_no}: missing required field 'query'"
            )
        query = payload["query"]
        if not isinstance(query, str) or not query.strip():
            raise EvalInputError(
                f"{path.name}: line {line_no}: 'query' must be a non-empty string"
            )
        query = query.strip()

        if "targets" not in payload:
            raise EvalInputError(
                f"{path.name}: line {line_no}: missing required field 'targets'"
            )
        raw_targets = payload["targets"]
        if not isinstance(raw_targets, list):
            raise EvalInputError(
                f"{path.name}: line {line_no}: 'targets' must be a list of strings"
            )
        targets: list[str] = []
        seen_targets: set[str] = set()
        for item in raw_targets:
            if not isinstance(item, str) or not item.strip():
                raise EvalInputError(
                    f"{path.name}: line {line_no}: 'targets' entries must be "
                    "non-empty strings"
                )
            target = item.strip()
            if target not in seen_targets:
                seen_targets.add(target)
                targets.append(target)

        if "qtype" in payload and payload["qtype"] is not None:
            qtype = payload["qtype"]
            if not isinstance(qtype, str) or not qtype.strip():
                raise EvalInputError(
                    f"{path.name}: line {line_no}: 'qtype' must be a "
                    "non-empty string when present"
                )
            qtype = qtype.strip()
        else:
            qtype = _DEFAULT_QTYPE

        queries.append(
            _Query(
                qid=qid,
                query=query,
                targets=tuple(targets),
                qtype=qtype,
            )
        )

    if not queries:
        raise EvalInputError(f"{path.name}: no queries found")
    return queries


def _round(value: float, digits: int) -> float:
    return round(float(value), digits)


def _summarize(
    records: Sequence[dict[str, Any]],
    latencies_ms: Sequence[float],
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "hit@1": 0.0,
            "hit@8": 0.0,
            "title_hit@1": 0.0,
            "title_hit@8": 0.0,
            "degraded_rate": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "unknown_targets": 0,
        }
    hit1 = sum(1 for record in records if record["hit@1"]) / n
    hit8 = sum(1 for record in records if record["hit@8"]) / n
    title1 = sum(1 for record in records if record["title_hit@1"]) / n
    title8 = sum(1 for record in records if record["title_hit@8"]) / n
    degraded = sum(1 for record in records if record["degraded_flag"]) / n
    return {
        "n": n,
        "hit@1": hit1,
        "hit@8": hit8,
        "title_hit@1": title1,
        "title_hit@8": title8,
        "degraded_rate": degraded,
        "p50_ms": _round(_percentile_nearest_rank(latencies_ms, 50), 3),
        "p95_ms": _round(_percentile_nearest_rank(latencies_ms, 95), 3),
        "unknown_targets": sum(
            int(record["unknown_targets"]) for record in records
        ),
    }


def run_eval(
    kb: KnowledgeBase, queries_path: Path, report_path: Path
) -> dict[str, Any]:
    """Evaluate ``kb.search(query, top_k=8)`` over a JSONL query file.

    Writes the JSON report atomically to ``report_path`` and returns it.
    """

    queries_path = Path(queries_path)
    report_path = Path(report_path)
    queries = _load_queries(queries_path)

    # Resolve target titles through the public ``KnowledgeBase.get`` API.
    title_cache: dict[str, str | None] = {}
    for query in queries:
        for target_id in query.targets:
            if target_id in title_cache:
                continue
            response = kb.get(target_id, max_chars=0)
            if getattr(response, "found", False):
                title = getattr(response, "title", None)
                title_cache[target_id] = title if isinstance(title, str) else ""
            else:
                title_cache[target_id] = None

    kb_version = ""
    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for query in queries:
        target_set = set(query.targets)
        target_titles: list[str] = []
        unknown_targets = 0
        for target_id in query.targets:
            resolved = title_cache.get(target_id)
            if resolved is None:
                unknown_targets += 1
                continue
            normalized = normalize_title(resolved)
            if normalized:
                target_titles.append(normalized)

        started = time.perf_counter()
        response = kb.search(query.query, top_k=EVAL_TOP_K)
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(latency_ms)
        if not kb_version:
            kb_version = str(getattr(response, "kb_version", "") or "")

        hits = list(response.hits)[:EVAL_TOP_K]
        strict_rank: int | None = None
        title_rank: int | None = None
        for rank, hit in enumerate(hits, start=1):
            if strict_rank is None and hit.parent_id in target_set:
                strict_rank = rank
            if title_rank is None and target_titles:
                hit_title = normalize_title(hit.title)
                if hit_title and any(
                    _titles_match(hit_title, target_title)
                    for target_title in target_titles
                ):
                    title_rank = rank

        degraded_codes: list[str] = []
        for item in response.degraded:
            code = str(item.code)
            if code not in degraded_codes:
                degraded_codes.append(code)

        record: dict[str, Any] = {
            "qid": query.qid,
            "qtype": query.qtype,
            "strict_rank": strict_rank,
            "title_rank": title_rank,
            "hit@1": strict_rank == 1,
            "hit@8": strict_rank is not None and strict_rank <= EVAL_TOP_K,
            "title_hit@1": title_rank == 1,
            "title_hit@8": (
                title_rank is not None and title_rank <= EVAL_TOP_K
            ),
            "degraded": degraded_codes,
            "degraded_flag": bool(degraded_codes),
            "latency_ms": _round(latency_ms, 3),
            "n_targets": len(query.targets),
            "unknown_targets": unknown_targets,
            "hits": [
                {
                    "rank": rank,
                    "chunk_id": int(hit.chunk_id),
                    "parent_id": hit.parent_id,
                    "source_id": hit.source_id,
                    "kind": hit.kind,
                    "score": float(hit.score),
                    "rerank_score": (
                        None
                        if hit.rerank_score is None
                        else float(hit.rerank_score)
                    ),
                    "authority": float(hit.authority),
                    "synthetic": bool(hit.synthetic),
                }
                for rank, hit in enumerate(hits, start=1)
            ],
        }
        records.append(record)

    overall = _summarize(records, latencies_ms)
    by_qtype: dict[str, dict[str, Any]] = {}
    for qtype in sorted({record["qtype"] for record in records}):
        indices = [
            index
            for index, record in enumerate(records)
            if record["qtype"] == qtype
        ]
        by_qtype[qtype] = _summarize(
            [records[index] for index in indices],
            [latencies_ms[index] for index in indices],
        )

    n = len(records)
    strict_hits_at_8 = sum(1 for record in records if record["hit@8"])
    degraded_queries = sum(1 for record in records if record["degraded_flag"])
    raw_hit_at_8 = strict_hits_at_8 / n
    hit_at_8_pass = raw_hit_at_8 >= REQUIRE_HEALTHY_MIN_HIT_AT_8
    healthy = hit_at_8_pass and degraded_queries == 0

    report: dict[str, Any] = {
        "schema_version": _REPORT_SCHEMA_VERSION,
        "kb_version": kb_version,
        "queries_file": queries_path.name,
        "top_k": EVAL_TOP_K,
        "metric_definitions": {
            "strict": (
                "hit@k is true when any of the first k returned hits has "
                "parent_id in the query targets; queries with empty or "
                "unknown-only targets always count as a miss"
            ),
            "title": (
                "title_hit@k uses normalized titles (lowercase, '_' -> ' ', "
                "whitespace collapsed and stripped); a hit matches a known "
                "target title when normalized titles are equal, or both are "
                f">= {TITLE_SUBSTRING_MIN_LEN} characters and one is a "
                "substring of the other; target titles are resolved with "
                "KnowledgeBase.get and unknown targets contribute no title"
            ),
            "degraded": (
                "a query is degraded when SearchResponse.degraded is "
                "non-empty; degraded_rate is the fraction of such queries"
            ),
            "latency": (
                "latency_ms is perf_counter time around KnowledgeBase.search "
                "(top_k=8); p50/p95 use the nearest-rank method without "
                "interpolation"
            ),
        },
        "title_substring_min_len": TITLE_SUBSTRING_MIN_LEN,
        "overall": overall,
        "by_qtype": by_qtype,
        "gate": {
            "min_hit_at_8": REQUIRE_HEALTHY_MIN_HIT_AT_8,
            "hit_at_8": overall["hit@8"],
            "hit_at_8_pass": hit_at_8_pass,
            "degraded_queries": degraded_queries,
            "degraded_pass": degraded_queries == 0,
            "healthy": healthy,
        },
        "queries": records,
    }
    atomic_write_json(report_path, report)
    return report
