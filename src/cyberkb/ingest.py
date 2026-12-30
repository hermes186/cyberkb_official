"""Resumable sharded ingest pipeline.

Records are streamed from the pinned snapshot through the adapters, cleaned
and quarantine-gated, chunked, deduplicated by normalized fingerprint and
embedded in commit units.  A commit unit is embedded in batches of at most 64
texts / 22,000 tokens and persisted with :func:`commit_shard`, which writes
the shard files and advances the checkpoint atomically.  Uncommitted work is
simply redone on resume; committed shards are never embedded again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .adapters import AdapterStats, DuplicateParentId, iter_records
from .checkpoint import (
    EMBED_DIM,
    IngestState,
    ModelsUsed,
    Position,
    QuarantineSampleState,
    ResumeMismatch,
    SourceProgress,
    _atomic_write_text,
    commit_shard,
    config_fingerprint,
    load_committed_index,
    load_or_init_state,
    registry_digest,
    run_paths,
    write_checkpoint,
)
from .chunker import ChunkDraft, ChunkingConfig, TokenCounter, chunk_record_with_stats
from .clean import QuarantineSample, normalized_fingerprint, quarantine_reason
from .config import Settings
from .hf_source import SnapshotDriftError
from .models import RawRecord, SourceFileRef, SourceSpec
from .sources import Registry

logger = logging.getLogger(__name__)

_MAX_BATCH_TEXTS = 64
_MAX_BATCH_TOKENS = 22_000
_MAX_QUARANTINE_SAMPLES_PER_RULE = 20
_VECTOR_NORM_TOLERANCE = 1e-3
_MAX_ERROR_CHARS = 300

_SECRET_PATTERNS = (
    (re.compile(r"sk-[A-Za-z0-9_\-]{4,}"), "[REDACTED]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    (
        re.compile(
            r"(?i)(api[_-]?key|authorization|access[_-]?token)\s*[:=]\s*[^\s,;]+"
        ),
        r"\1=[REDACTED]",
    ),
)


class IngestError(Exception):
    """Readable ingest failure (contains run_id/completed chunks, no secrets)."""


@dataclass(frozen=True)
class IngestConfig:
    snapshot_path: Path
    work_dir: Path
    run_id: str
    free_tpm: int = 600_000
    pro_tpm: int = 1_000_000
    commit_chunks: int = 500
    commit_tokens: int = 200_000
    max_chunks: int | None = None
    max_sources: int | None = None


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ReportCounts(_Model):
    files: int = 0
    sources: int = 0
    records: int = 0
    parents: int = 0
    chunks: int = 0
    tokens: int = 0
    quarantine: int = 0
    tail_dropped_tokens: int = 0
    too_short_tokens: int = 0
    duplicates_dropped: int = 0


class SourceReport(_Model):
    source_id: str
    path: str
    size: int = 0
    xet_hash: str = ""
    uploaded_at: str | None = None
    sha256: str | None = None
    records: int = 0
    chunks: int = 0
    tokens: int = 0
    quarantine: int = 0
    completed: bool = False


class IngestReport(_Model):
    schema_version: int = 1
    run_id: str
    completed: bool
    partial_run: bool
    stop_reason: str
    config_fingerprint: str
    snapshot_sha256: str
    counts: ReportCounts = Field(default_factory=ReportCounts)
    quarantine_counts: dict[str, int] = Field(default_factory=dict)
    quarantine_samples: list[QuarantineSampleState] = Field(default_factory=list)
    tokens_by_model: dict[str, int] = Field(default_factory=dict)
    cost_cny: float = 0.0
    models_used: ModelsUsed = Field(default_factory=ModelsUsed)
    sources: list[SourceReport] = Field(default_factory=list)
    adapter_stats: dict[str, int] = Field(default_factory=dict)
    chunk_duplicates_dropped: int = 0


def _sanitize(message: str, settings: Settings | None) -> str:
    text = str(message)
    secret = getattr(settings, "siliconflow_api_key", "") if settings else ""
    if secret:
        text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text[:_MAX_ERROR_CHARS]


def _load_snapshot(
    snapshot_path: Path,
) -> tuple[bytes, dict, list[SourceFileRef], str]:
    raw = Path(snapshot_path).read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    files = data.get("files")
    if not isinstance(files, list):
        raise ValueError(f"snapshot {snapshot_path} has no files list")
    refs: list[SourceFileRef] = []
    for entry in files:
        refs.append(
            SourceFileRef(
                source_id=str(entry["source_id"]),
                path=str(entry["path"]),
                size=int(entry["size"]),
                xet_hash=str(entry["xet_hash"]),
                uploaded_at=entry.get("uploaded_at"),
            )
        )
    return raw, data, refs, sha256


def _group_sources(
    refs: Sequence[SourceFileRef],
) -> tuple[list[str], dict[str, list[SourceFileRef]]]:
    order: list[str] = []
    grouped: dict[str, list[SourceFileRef]] = {}
    for ref in refs:
        if ref.source_id not in grouped:
            order.append(ref.source_id)
            grouped[ref.source_id] = []
        grouped[ref.source_id].append(ref)
    return order, grouped


def _common_dir_prefix(paths: Sequence[str], fallback: str) -> str:
    parts_list = [PurePosixPath(path).parts for path in paths]
    if not parts_list:
        return fallback
    prefix: list[str] = []
    for column in zip(*parts_list):
        if len(set(column)) == 1:
            prefix.append(column[0])
        else:
            break
    if prefix and len(prefix) == min(len(parts) for parts in parts_list):
        prefix = prefix[:-1]
    return "/".join(prefix) if prefix else fallback


def _combined_hash(lines: Sequence[str]) -> str:
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_manifest_info(
    source_id: str, refs: Sequence[SourceFileRef]
) -> dict[str, Any]:
    if len(refs) == 1:
        ref = refs[0]
        return {
            "source_id": source_id,
            "path": ref.path,
            "size": int(ref.size),
            "xet_hash": ref.xet_hash,
            "uploaded_at": ref.uploaded_at,
        }
    sorted_refs = sorted(refs, key=lambda ref: ref.path)
    return {
        "source_id": source_id,
        "path": _common_dir_prefix([ref.path for ref in sorted_refs], source_id),
        "size": sum(int(ref.size) for ref in sorted_refs),
        "xet_hash": _combined_hash(
            [f"{ref.path}\t{ref.xet_hash}" for ref in sorted_refs]
        ),
        "uploaded_at": None,
    }


def _source_content_sha256(
    refs: Sequence[SourceFileRef], file_sha256: Mapping[str, str]
) -> str | None:
    if len(refs) == 1:
        return file_sha256.get(refs[0].path)
    sorted_refs = sorted(refs, key=lambda ref: ref.path)
    if any(ref.path not in file_sha256 for ref in sorted_refs):
        return None
    return _combined_hash(
        [f"{ref.path}\t{file_sha256[ref.path]}" for ref in sorted_refs]
    )


class _HashingResponse:
    """Response proxy that hashes bytes and verifies the pinned byte count."""

    def __init__(
        self,
        response: Any,
        *,
        path: str,
        expected: SourceFileRef | None,
        file_sha256: dict[str, str],
    ) -> None:
        self._response = response
        self._path = path
        self._expected = expected
        self._file_sha256 = file_sha256

    def iter_bytes(self, *args: Any, **kwargs: Any) -> Iterator[bytes]:
        hasher = hashlib.sha256()
        total = 0
        for chunk in self._response.iter_bytes(*args, **kwargs):
            if chunk:
                hasher.update(chunk)
                total += len(chunk)
            yield chunk
        # Only reached when the stream was consumed to EOF; an early close
        # (for example a max_chunks stop mid-file) intentionally skips this.
        if self._expected is not None:
            if total != self._expected.size:
                raise SnapshotDriftError(
                    path=self._path,
                    expected_xet_hash=(
                        f"{self._expected.xet_hash} (size={self._expected.size})"
                    ),
                    actual_etag=f"stream-bytes:{total}",
                )
            self._file_sha256[self._path] = hasher.hexdigest()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)


class _HashingClient:
    """Client proxy passed to ``iter_records`` to hash every consumed file."""

    def __init__(
        self,
        client: Any,
        *,
        file_sha256: dict[str, str],
    ) -> None:
        self._client = client
        self._file_sha256 = file_sha256

    @contextmanager
    def open_stream(
        self, path: str, expected: SourceFileRef | None = None
    ) -> Iterator[_HashingResponse]:
        with self._client.open_stream(path, expected=expected) as response:
            yield _HashingResponse(
                response,
                path=path,
                expected=expected,
                file_sha256=self._file_sha256,
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _validate_vectors(vectors: Any, expected_count: int) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape != (expected_count, EMBED_DIM):
        raise ValueError(
            f"vectors must have shape ({expected_count}, {EMBED_DIM}), "
            f"got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("vectors must contain only finite values")
    norms = np.linalg.norm(array.astype(np.float64), axis=1)
    if not np.all(np.abs(norms - 1.0) <= _VECTOR_NORM_TOLERANCE):
        raise ValueError("vectors must be L2-normalized (norm within 1e-3 of 1)")
    return array


def _parent_row(record: RawRecord) -> dict[str, Any]:
    return {
        "parent_id": record.parent_id,
        "source_id": record.source_id,
        "kind": record.kind,
        "title": record.title,
        "metadata": record.metadata,
        "content": record.text,
    }


def _snapshot_files_for_manifest(
    snapshot_data: dict,
    source_order: Sequence[str],
    source_refs: Mapping[str, Sequence[SourceFileRef]],
    state: IngestState,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for entry in snapshot_data.get("files", []):
        source_id = str(entry["source_id"])
        refs = source_refs.get(source_id, ())
        path = str(entry["path"])
        sha: str | None = None
        progress = state.sources.get(source_id)
        if progress is not None:
            sha = progress.file_sha256.get(path)
            if sha is None and len(refs) == 1:
                sha = progress.sha256
        result.append(
            {
                "source_id": source_id,
                "path": path,
                "size": int(entry["size"]),
                "xet_hash": str(entry["xet_hash"]),
                "uploaded_at": entry.get("uploaded_at"),
                "sha256": sha,
            }
        )
    return result


def _build_sources(
    source_order: Sequence[str],
    source_refs: Mapping[str, Sequence[SourceFileRef]],
    state: IngestState,
) -> tuple[list[dict[str, Any]], list[SourceReport]]:
    manifest_sources: list[dict[str, Any]] = []
    reports: list[SourceReport] = []
    for source_id in source_order:
        refs = source_refs[source_id]
        info = _source_manifest_info(source_id, refs)
        progress = state.sources.get(source_id) or SourceProgress(
            source_id=source_id
        )
        manifest_sources.append(
            {
                "source_id": source_id,
                "path": info["path"],
                "size": info["size"],
                "xet_hash": info["xet_hash"],
                "uploaded_at": info["uploaded_at"],
                "sha256": progress.sha256,
                "records": progress.records,
                "chunks": progress.chunks,
                "tokens": progress.tokens,
                "quarantine": progress.quarantine,
            }
        )
        reports.append(
            SourceReport(
                source_id=source_id,
                path=info["path"],
                size=info["size"],
                xet_hash=info["xet_hash"],
                uploaded_at=info["uploaded_at"],
                sha256=progress.sha256,
                records=progress.records,
                chunks=progress.chunks,
                tokens=progress.tokens,
                quarantine=progress.quarantine,
                completed=progress.completed,
            )
        )
    return manifest_sources, reports


def _build_report(
    *,
    state: IngestState,
    source_order: Sequence[str],
    source_refs: Mapping[str, Sequence[SourceFileRef]],
    adapter_stats: AdapterStats,
    completed: bool,
    partial_run: bool,
    stop_reason: str,
) -> IngestReport:
    manifest_sources, source_reports = _build_sources(
        source_order, source_refs, state
    )
    counts = ReportCounts(
        files=sum(len(refs) for refs in source_refs.values()),
        sources=len(source_order),
        records=sum(entry["records"] for entry in manifest_sources),
        parents=state.counts.parents,
        chunks=state.counts.chunks,
        tokens=state.counts.tokens,
        quarantine=sum(entry["quarantine"] for entry in manifest_sources),
        tail_dropped_tokens=state.counts.tail_dropped_tokens,
        too_short_tokens=state.counts.too_short_tokens,
        duplicates_dropped=(
            state.chunk_duplicates_dropped + adapter_stats.duplicates_dropped
        ),
    )
    return IngestReport(
        run_id=state.run_id,
        completed=completed,
        partial_run=partial_run,
        stop_reason=stop_reason,
        config_fingerprint=state.config_fingerprint,
        snapshot_sha256=state.snapshot_sha256,
        counts=counts,
        quarantine_counts=dict(state.quarantine_counts),
        quarantine_samples=list(state.quarantine_samples),
        tokens_by_model=dict(state.tokens_by_model),
        cost_cny=float(state.cost_cny),
        models_used=state.models_used.model_copy(deep=True),
        sources=source_reports,
        adapter_stats=asdict(adapter_stats),
        chunk_duplicates_dropped=state.chunk_duplicates_dropped,
    )


def _build_manifest_input(
    *,
    state: IngestState,
    snapshot_data: dict,
    snapshot_sha256: str,
    source_order: Sequence[str],
    source_refs: Mapping[str, Sequence[SourceFileRef]],
    chunking: ChunkingConfig,
    completed: bool,
    partial_run: bool,
) -> dict[str, Any]:
    manifest_sources, _reports = _build_sources(source_order, source_refs, state)
    return {
        "schema": 1,
        "run_id": state.run_id,
        "completed": completed,
        "partial_run": partial_run,
        "config_fingerprint": state.config_fingerprint,
        "snapshot": {
            "sha256": snapshot_sha256,
            "repo_id": snapshot_data.get("repo_id"),
            "listed_at": snapshot_data.get("listed_at"),
            "files": _snapshot_files_for_manifest(
                snapshot_data, source_order, source_refs, state
            ),
        },
        "sources": manifest_sources,
        "counts": {
            "files": sum(len(refs) for refs in source_refs.values()),
            "sources": len(source_order),
            "records": sum(entry["records"] for entry in manifest_sources),
            "parents": state.counts.parents,
            "chunks": state.counts.chunks,
            "tokens": state.counts.tokens,
            "quarantine": sum(entry["quarantine"] for entry in manifest_sources),
        },
        "tokens_by_model": dict(state.tokens_by_model),
        "cost_cny": float(state.cost_cny),
        "models_used": {
            "embed": list(state.models_used.embed),
            "rerank": list(state.models_used.rerank),
        },
        "chunking": {
            "tokenizer": chunking.tokenizer_repo,
            "target_tokens": chunking.target_tokens,
            "min_tokens": chunking.min_tokens,
            "max_tokens": chunking.max_tokens,
            "overlap_ratio": chunking.overlap_ratio,
        },
    }


def _write_json(path: Path, payload: object) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )


def run_ingest(
    config: IngestConfig,
    *,
    registry: Registry,
    client: Any,
    router: Any,
    counter: TokenCounter,
    settings: Settings,
    chunking: ChunkingConfig | None = None,
) -> IngestReport:
    paths = run_paths(config.work_dir, config.run_id)
    run_id = config.run_id
    chunking_cfg = chunking if chunking is not None else ChunkingConfig()
    chunking_cfg.validate()

    _raw_snapshot, snapshot_data, refs, snapshot_sha256 = _load_snapshot(
        config.snapshot_path
    )
    fingerprint = config_fingerprint(
        snapshot_sha256,
        chunking_cfg,
        commit_chunks=config.commit_chunks,
        commit_tokens=config.commit_tokens,
        registry_sha256=registry_digest(registry),
    )
    state = load_or_init_state(paths, snapshot_sha256, fingerprint)
    index = load_committed_index(paths, state.next_shard)
    seen_hashes: set[str] = set(index.seen_hashes)
    parent_fingerprints: dict[str, str] = dict(index.parent_fingerprints)

    _write_json(
        paths.run_json,
        {
            "run_id": run_id,
            "snapshot_sha256": snapshot_sha256,
            "config_fingerprint": fingerprint,
        },
    )

    source_order, source_refs = _group_sources(refs)
    ref_source_by_path: dict[str, str] = {}
    for ref in refs:
        ref_source_by_path.setdefault(ref.path, ref.source_id)
    for source_id in source_order:
        state.sources.setdefault(
            source_id, SourceProgress(source_id=source_id)
        )
    specs_by_source: dict[str, SourceSpec] = {
        spec.source_id: spec for spec in registry.rules
    }
    for source_id in source_order:
        if source_id not in specs_by_source:
            matched = registry.match(source_refs[source_id][0].path)
            if matched is not None:
                specs_by_source[source_id] = matched

    file_sha256: dict[str, str] = {}
    proxy_client = _HashingClient(client, file_sha256=file_sha256)
    adapter_stats = AdapterStats()
    completed_set: set[str] = set(state.sources_completed)
    initial_position = state.position.model_copy()
    sample_counts: Counter[str] = Counter(
        sample.rule for sample in state.quarantine_samples
    )

    started = time.monotonic()
    batch_count = 0
    run_start_chunks = state.counts.chunks

    unit_chunks: list[ChunkDraft] = []
    unit_parents: list[dict[str, Any]] = []
    unit_parent_ids: set[str] = set()
    unit_tokens = 0
    unit_seen_hashes: set[str] = set()
    unit_source_chunks: dict[str, int] = {}
    unit_source_tokens: dict[str, int] = {}

    pending_position = initial_position.model_copy()
    active_source_index: int | None = None
    active_source_id: str | None = None
    processed_sources_this_run = 0
    stop_reason = "completed"
    completed = False
    partial_run = False
    stopped = False
    drift_error: SnapshotDriftError | None = None

    def sync_derived() -> None:
        state.adapter_stats = asdict(adapter_stats)
        state.counts.duplicates_dropped = (
            state.chunk_duplicates_dropped + adapter_stats.duplicates_dropped
        )

    def log_progress(shard_seq: int, model: str) -> None:
        elapsed = max(time.monotonic() - started, 1e-6)
        tokens_per_min = state.counts.tokens / elapsed * 60.0
        logger.info(
            "ingest progress run_id=%s shard=%d completed_chunks=%d "
            "tokens_per_min=%.1f model=%s",
            run_id,
            shard_seq,
            state.counts.chunks,
            tokens_per_min,
            model,
        )

    def finalize_source(
        source_index: int, source_id: str, *, advance_position: bool = True
    ) -> None:
        nonlocal pending_position, processed_sources_this_run
        progress = state.sources.get(source_id)
        if progress is None:
            progress = SourceProgress(source_id=source_id)
            state.sources[source_id] = progress
        progress.completed = True
        progress.sha256 = _source_content_sha256(
            source_refs.get(source_id, ()), file_sha256
        )
        progress.file_sha256 = {
            ref.path: file_sha256[ref.path]
            for ref in source_refs.get(source_id, ())
            if ref.path in file_sha256
        }
        if source_id not in state.sources_completed:
            state.sources_completed.append(source_id)
        completed_set.add(source_id)
        if advance_position:
            pending_position = Position(
                source_index=source_index + 1, record_index=0, chunk_index=0
            )
            processed_sources_this_run += 1

    def embed_and_commit() -> None:
        nonlocal state, unit_chunks, unit_parents, unit_parent_ids
        nonlocal unit_tokens, unit_seen_hashes, unit_source_chunks
        nonlocal unit_source_tokens, batch_count
        if not unit_chunks:
            return
        chunks_batch = list(unit_chunks)
        vectors_parts: list[np.ndarray] = []
        models_for_unit: list[str] = []
        index_in_unit = 0
        last_model = ""
        while index_in_unit < len(chunks_batch):
            batch: list[ChunkDraft] = []
            batch_tokens = 0
            while (
                index_in_unit < len(chunks_batch)
                and len(batch) < _MAX_BATCH_TEXTS
            ):
                chunk = chunks_batch[index_in_unit]
                tokens = int(counter.count(chunk.content))
                if batch and batch_tokens + tokens > _MAX_BATCH_TOKENS:
                    break
                batch.append(chunk)
                batch_tokens += tokens
                index_in_unit += 1
            texts = [chunk.content for chunk in batch]
            try:
                result = router.embed(texts)
            except Exception as exc:
                raise IngestError(
                    f"ingest failed run_id={run_id} "
                    f"completed_chunks={state.counts.chunks}: "
                    f"embed batch failed: {_sanitize(str(exc), settings)}"
                ) from None
            try:
                vectors = _validate_vectors(result.vectors, len(batch))
            except ValueError as exc:
                raise IngestError(
                    f"ingest failed run_id={run_id} "
                    f"completed_chunks={state.counts.chunks}: "
                    f"invalid embedding response: {exc}"
                ) from None
            vectors_parts.append(vectors)
            usage = result.usage
            model_name = str(
                getattr(usage, "model", "") or getattr(result, "model", "") or ""
            )
            batch_model = str(getattr(result, "model", "") or model_name)
            if not batch_model:
                raise IngestError(
                    f"ingest failed run_id={run_id} "
                    f"completed_chunks={state.counts.chunks}: "
                    "invalid embedding response: missing model name"
                )
            if not model_name:
                model_name = batch_model
            models_for_unit.extend([batch_model] * len(batch))
            state.tokens_by_model[model_name] = (
                state.tokens_by_model.get(model_name, 0)
                + int(usage.input_tokens)
            )
            if model_name not in state.models_used.embed:
                state.models_used.embed.append(model_name)
            state.cost_cny += float(usage.cost_cny)
            last_model = batch_model
            batch_count += 1
            if batch_count % 20 == 0:
                log_progress(state.next_shard, last_model)

        if len(vectors_parts) == 1:
            vectors = vectors_parts[0]
        else:
            vectors = np.concatenate(vectors_parts, axis=0)

        sync_derived()
        for source_id, count in unit_source_chunks.items():
            progress = state.sources.get(source_id)
            if progress is None:
                progress = SourceProgress(source_id=source_id)
                state.sources[source_id] = progress
            progress.chunks += int(count)
            progress.tokens += int(unit_source_tokens.get(source_id, 0))
        state.position = pending_position
        new_state = commit_shard(
            paths,
            state,
            chunks_batch,
            list(unit_parents),
            vectors,
            embed_models=models_for_unit,
        )
        seen_hashes.update(unit_seen_hashes)
        for parent_row in unit_parents:
            parent_fingerprints[parent_row["parent_id"]] = (
                normalized_fingerprint(parent_row["content"])
            )
        state = new_state
        log_progress(state.next_shard - 1, last_model)
        unit_chunks = []
        unit_parents = []
        unit_parent_ids = set()
        unit_tokens = 0
        unit_seen_hashes = set()
        unit_source_chunks = {}
        unit_source_tokens = {}

    def process_record(
        source_index: int,
        record_index: int,
        record: RawRecord,
        *,
        in_progress: bool,
        resume_chunk_index: int,
    ) -> None:
        nonlocal pending_position, stopped, stop_reason, partial_run, completed
        nonlocal unit_chunks, unit_parents, unit_parent_ids, unit_tokens
        nonlocal unit_seen_hashes, unit_source_chunks, unit_source_tokens
        source_id = record.source_id
        is_fresh = not in_progress
        if is_fresh:
            progress = state.sources.get(source_id)
            if progress is None:
                progress = SourceProgress(source_id=source_id)
                state.sources[source_id] = progress
            progress.records += 1

        record_path = str(
            record.metadata.get("path")
            or (source_refs[source_id][0].path if source_refs.get(source_id) else "")
        )

        # Parent identity is checked even for an in-progress record on resume so
        # conflicting content for an already committed parent is rejected.
        parent_fp = normalized_fingerprint(record.text)
        existing_fp = parent_fingerprints.get(record.parent_id)
        if existing_fp is not None and existing_fp != parent_fp:
            raise DuplicateParentId(
                record.parent_id, first_path="committed shard", path=record_path
            )

        next_record_position = Position(
            source_index=source_index,
            record_index=record_index + 1,
            chunk_index=0,
        )

        rule = quarantine_reason(record.text)
        if rule is not None:
            progress = state.sources[source_id]
            progress.quarantine += 1
            state.quarantine_counts[rule] = (
                state.quarantine_counts.get(rule, 0) + 1
            )
            if sample_counts[rule] < _MAX_QUARANTINE_SAMPLES_PER_RULE:
                sample = QuarantineSample.from_text(
                    path=record_path,
                    record_index=record_index,
                    rule=rule,
                    text=record.text,
                )
                state.quarantine_samples.append(
                    QuarantineSampleState(
                        path=sample.path,
                        record_index=sample.record_index,
                        rule=sample.rule,
                        digest=sample.digest,
                    )
                )
                sample_counts[rule] += 1
            pending_position = next_record_position
            return

        spec = specs_by_source.get(source_id)
        if spec is None:
            matched = registry.match(record_path)
            if matched is None:
                raise ValueError(
                    f"unknown source_id {source_id!r} for {record_path!r}"
                )
            spec = matched
            specs_by_source[source_id] = spec

        chunk_stats = chunk_record_with_stats(
            record, counter, spec, chunking_cfg
        )
        if is_fresh:
            state.counts.tail_dropped_tokens += chunk_stats.tail_dropped_tokens
            state.counts.too_short_tokens += chunk_stats.too_short_tokens
        chunks = chunk_stats.chunks
        total_chunks = len(chunks)
        if total_chunks == 0:
            pending_position = next_record_position
            return

        for chunk in chunks:
            if chunk.chunk_index < resume_chunk_index:
                continue
            if chunk.chunk_index + 1 < total_chunks:
                next_position = Position(
                    source_index=source_index,
                    record_index=record_index,
                    chunk_index=chunk.chunk_index + 1,
                )
            else:
                next_position = next_record_position

            chunk_fp = normalized_fingerprint(chunk.content)
            if chunk_fp in seen_hashes or chunk_fp in unit_seen_hashes:
                state.chunk_duplicates_dropped += 1
                pending_position = next_position
                continue

            unit_chunks.append(chunk)
            unit_seen_hashes.add(chunk_fp)
            unit_tokens += int(chunk.token_count)
            unit_source_chunks[source_id] = (
                unit_source_chunks.get(source_id, 0) + 1
            )
            unit_source_tokens[source_id] = (
                unit_source_tokens.get(source_id, 0)
                + int(chunk.token_count)
            )
            if (
                record.parent_id not in parent_fingerprints
                and record.parent_id not in unit_parent_ids
            ):
                unit_parents.append(_parent_row(record))
                unit_parent_ids.add(record.parent_id)
            pending_position = next_position

            should_commit = (
                len(unit_chunks) >= config.commit_chunks
                or unit_tokens >= config.commit_tokens
                or (
                    config.max_chunks is not None
                    and (state.counts.chunks - run_start_chunks)
                    + len(unit_chunks)
                    >= config.max_chunks
                )
            )
            if should_commit:
                embed_and_commit()
                if (
                    config.max_chunks is not None
                    and (state.counts.chunks - run_start_chunks)
                    >= config.max_chunks
                ):
                    stopped = True
                    stop_reason = "max_chunks"
                    partial_run = True
                    completed = False
                    return

    if config.max_chunks is not None and config.max_chunks <= 0:
        stopped = True
        stop_reason = "max_chunks"
        partial_run = True
        completed = False

    if not stopped:
        # Jump straight to the resume source: completed sources before the
        # cursor are never reopened or re-hashed. The in-progress source is
        # still streamed from its start so adapter record indices and parent
        # dedup match the original run; records before the cursor are skipped.
        start_source_index = next(
            (
                idx
                for idx, source_id in enumerate(source_order)
                if idx >= initial_position.source_index
                and source_id not in completed_set
            ),
            len(source_order),
        )
        refs_for_run = [
            ref
            for idx, source_id in enumerate(source_order)
            if idx >= start_source_index
            for ref in source_refs[source_id]
        ]
        if refs_for_run:
            records_iter = iter_records(
                proxy_client, refs_for_run, registry, stats=adapter_stats
            )
            try:
                while not stopped:
                    try:
                        local_source_index, record_index, record = next(
                            records_iter
                        )
                    except StopIteration:
                        break
                    except SnapshotDriftError as exc:
                        drift_error = exc
                        break
                    except DuplicateParentId:
                        raise
                    except Exception as exc:
                        raise IngestError(
                            f"ingest failed run_id={run_id} "
                            f"completed_chunks={state.counts.chunks}: "
                            f"{_sanitize(f'{type(exc).__name__}: {exc}', settings)}"
                        ) from None

                    source_index = local_source_index + start_source_index
                    source_id = (
                        source_order[source_index]
                        if source_index < len(source_order)
                        else record.source_id
                    )
                    if source_index != active_source_index:
                        if active_source_index is not None and active_source_id:
                            # Commit any pending chunks from the completed source
                            # before persisting its finalized progress, so the
                            # checkpoint never marks a source complete while its
                            # chunks are still uncommitted.
                            if unit_chunks:
                                state.position = pending_position
                                embed_and_commit()
                            finalize_source(
                                active_source_index, active_source_id
                            )
                            state.position = pending_position
                            sync_derived()
                            write_checkpoint(paths, state)
                            if (
                                config.max_sources is not None
                                and processed_sources_this_run
                                >= config.max_sources
                            ):
                                stopped = True
                                stop_reason = "max_sources"
                                partial_run = True
                                completed = False
                                break
                        active_source_index = None
                        active_source_id = None
                        if (
                            source_index < initial_position.source_index
                            or source_id in completed_set
                        ):
                            continue
                        active_source_index = source_index
                        active_source_id = source_id
                    if source_id in completed_set:
                        continue
                    if source_index < initial_position.source_index:
                        continue
                    if (
                        source_index == initial_position.source_index
                        and record_index < initial_position.record_index
                    ):
                        continue
                    is_resume_record = (
                        source_index == initial_position.source_index
                        and record_index == initial_position.record_index
                    )
                    resume_chunk_index = (
                        initial_position.chunk_index if is_resume_record else 0
                    )
                    process_record(
                        source_index,
                        record_index,
                        record,
                        in_progress=is_resume_record
                        and initial_position.chunk_index > 0,
                        resume_chunk_index=resume_chunk_index,
                    )
            finally:
                records_iter.close()

    if drift_error is not None:
        # Uncommitted work is discarded by reloading the last committed
        # checkpoint (which already contains any source finalized before the
        # drifting source), and adapter stats are restored from that committed
        # checkpoint rather than the current in-memory counters.
        state = load_or_init_state(paths, snapshot_sha256, fingerprint)
        for source_id in source_order:
            state.sources.setdefault(
                source_id, SourceProgress(source_id=source_id)
            )
        committed_adapter_stats = AdapterStats(
            **{
                field: int(state.adapter_stats.get(field, 0))
                for field in AdapterStats.__dataclass_fields__
            }
        )
        drift_source_id = ref_source_by_path.get(drift_error.path)
        if drift_source_id is not None:
            progress = state.sources.get(drift_source_id)
            if progress is None:
                progress = SourceProgress(source_id=drift_source_id)
                state.sources[drift_source_id] = progress
            progress.completed = False
            progress.sha256 = None
            progress.file_sha256 = {}
            if drift_source_id in state.sources_completed:
                state.sources_completed = [
                    source_id
                    for source_id in state.sources_completed
                    if source_id != drift_source_id
                ]
        state.completed = False
        write_checkpoint(paths, state)
        report = _build_report(
            state=state,
            source_order=source_order,
            source_refs=source_refs,
            adapter_stats=committed_adapter_stats,
            completed=False,
            partial_run=True,
            stop_reason="snapshot_drift",
        )
        _write_json(paths.root / "report.json", report.model_dump(mode="json"))
        manifest_input = _build_manifest_input(
            state=state,
            snapshot_data=snapshot_data,
            snapshot_sha256=snapshot_sha256,
            source_order=source_order,
            source_refs=source_refs,
            chunking=chunking_cfg,
            completed=False,
            partial_run=True,
        )
        _write_json(paths.root / "manifest_input.json", manifest_input)
        raise drift_error

    if not stopped:
        if active_source_index is not None and active_source_id:
            finalize_source(active_source_index, active_source_id)
        for source_index, source_id in enumerate(source_order):
            if source_id not in completed_set:
                finalize_source(
                    source_index, source_id, advance_position=False
                )
        if unit_chunks:
            state.position = pending_position
            embed_and_commit()
        completed = True
        partial_run = False
        stop_reason = "completed"
        state.completed = True
        sync_derived()
        state.position = pending_position
        write_checkpoint(paths, state)
    else:
        if unit_chunks:
            state.position = pending_position
            embed_and_commit()
        state.completed = False
        sync_derived()
        write_checkpoint(paths, state)

    report = _build_report(
        state=state,
        source_order=source_order,
        source_refs=source_refs,
        adapter_stats=adapter_stats,
        completed=completed,
        partial_run=partial_run,
        stop_reason=stop_reason,
    )
    _write_json(paths.root / "report.json", report.model_dump(mode="json"))
    manifest_input = _build_manifest_input(
        state=state,
        snapshot_data=snapshot_data,
        snapshot_sha256=snapshot_sha256,
        source_order=source_order,
        source_refs=source_refs,
        chunking=chunking_cfg,
        completed=completed,
        partial_run=partial_run,
    )
    _write_json(paths.root / "manifest_input.json", manifest_input)
    return report
