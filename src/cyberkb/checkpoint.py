"""Atomic shard commits, checkpoint persistence and resume state.

Shard files are written to ``.tmp`` siblings, fsynced and renamed in a fixed
order (chunks, parents, vectors); only after all three exist is the checkpoint
atomically replaced.  Any failure therefore leaves the previous checkpoint in
place, and shard files at or beyond ``next_shard`` are treated as uncommitted
orphans that are removed on resume.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .adapters import DuplicateParentId
from .chunker import ChunkingConfig
from .clean import normalized_fingerprint
from .models import ChunkDraft
from .sources import Registry

EMBED_DIM = 1024
VECTOR_BYTES = EMBED_DIM * 4

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SHARD_FILE_RE = re.compile(
    r"^(\d{5})\.(chunks\.jsonl|parents\.jsonl|vectors\.f32)(\.tmp)?$"
)


class CheckpointError(Exception):
    """Raised when persisted checkpoint/shard state is unusable."""


class ResumeMismatch(CheckpointError):
    """Raised when an existing run's snapshot or config fingerprint differs."""

    def __init__(self, run_id: str, reason: str) -> None:
        self.run_id = run_id
        self.reason = reason
        super().__init__(f"resume mismatch for run_id={run_id}: {reason}")


@dataclass(frozen=True)
class RunPaths:
    root: Path
    run_json: Path
    checkpoint_json: Path
    shards_dir: Path


def run_paths(work_dir: Path, run_id: str) -> RunPaths:
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            "run_id must match [A-Za-z0-9._-]{1,64}, "
            f"got {run_id!r}"
        )
    if run_id in {".", ".."}:
        raise ValueError(f"run_id must not be {run_id!r}")
    root = Path(work_dir) / "runs" / run_id
    return RunPaths(
        root=root,
        run_json=root / "run.json",
        checkpoint_json=root / "checkpoint.json",
        shards_dir=root / "shards",
    )


def canonical_json(payload: object) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def registry_digest(registry: Registry) -> str:
    payload = {
        "exclude": list(registry.exclude),
        "rules": [asdict(rule) for rule in registry.rules],
    }
    return sha256_text(canonical_json(payload))


def config_fingerprint(
    snapshot_sha256: str,
    chunking: ChunkingConfig,
    *,
    commit_chunks: int,
    commit_tokens: int,
    registry_sha256: str,
) -> str:
    payload = {
        "snapshot_sha256": snapshot_sha256,
        "chunking": asdict(chunking),
        "commit_chunks": int(commit_chunks),
        "commit_tokens": int(commit_tokens),
        "registry_sha256": registry_sha256,
    }
    return sha256_text(canonical_json(payload))


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Position(_StrictModel):
    source_index: int = Field(default=0, ge=0)
    record_index: int = Field(default=0, ge=0)
    chunk_index: int = Field(default=0, ge=0)


class Counts(_StrictModel):
    chunks: int = Field(default=0, ge=0)
    parents: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    tail_dropped_tokens: int = Field(default=0, ge=0)
    duplicates_dropped: int = Field(default=0, ge=0)
    too_short_tokens: int = Field(default=0, ge=0)


class ModelsUsed(_StrictModel):
    embed: list[str] = Field(default_factory=list)
    rerank: list[str] = Field(default_factory=list)


class SourceProgress(_StrictModel):
    source_id: str
    sha256: str | None = None
    # Per-file content digests keyed by snapshot path, recorded for
    # manifest_input.snapshot.files[].sha256 (including multi-file sources).
    file_sha256: dict[str, str] = Field(default_factory=dict)
    records: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    quarantine: int = Field(default=0, ge=0)
    completed: bool = False


class QuarantineSampleState(_StrictModel):
    path: str
    record_index: int = Field(ge=0)
    rule: str
    digest: str


with warnings.catch_warnings():
    # ``schema`` is the persisted key required by the brief; Pydantic warns
    # because BaseModel has a deprecated ``schema`` method.
    warnings.filterwarnings("ignore", message='Field name "schema"')

    class IngestState(_StrictModel):
        schema: Literal[1] = 1
        run_id: str
        snapshot_sha256: str
        config_fingerprint: str
        position: Position = Field(default_factory=Position)
        next_shard: int = Field(default=0, ge=0)
        counts: Counts = Field(default_factory=Counts)
        quarantine_counts: dict[str, int] = Field(default_factory=dict)
        models_used: ModelsUsed = Field(default_factory=ModelsUsed)
        tokens_by_model: dict[str, int] = Field(default_factory=dict)
        cost_cny: float = 0.0
        sources_completed: list[str] = Field(default_factory=list)
        completed: bool = False
        # Extra resumable bookkeeping beyond the brief's required fields:
        # per-source manifest counts, adapter/chunk duplicate split and the
        # bounded quarantine audit samples.
        sources: dict[str, SourceProgress] = Field(default_factory=dict)
        quarantine_samples: list[QuarantineSampleState] = Field(
            default_factory=list
        )
        chunk_duplicates_dropped: int = Field(default=0, ge=0)
        adapter_stats: dict[str, int] = Field(default_factory=dict)


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def _atomic_write_text(path: Path, text: str) -> Path:
    return _atomic_write_bytes(path, text.encode("utf-8"))


def write_checkpoint(paths: RunPaths, state: IngestState) -> Path:
    payload = state.model_dump(mode="json")
    return _atomic_write_text(
        paths.checkpoint_json,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


@dataclass(frozen=True)
class CommittedIndex:
    seen_hashes: set[str]
    parent_fingerprints: dict[str, str]
    chunk_count: int
    parent_count: int
    vector_bytes: int


def _shard_paths(paths: RunPaths, seq: int) -> tuple[Path, Path, Path]:
    base = f"{seq:05d}"
    return (
        paths.shards_dir / f"{base}.chunks.jsonl",
        paths.shards_dir / f"{base}.parents.jsonl",
        paths.shards_dir / f"{base}.vectors.f32",
    )


def load_committed_index(paths: RunPaths, next_shard: int) -> CommittedIndex:
    seen_hashes: set[str] = set()
    parent_fingerprints: dict[str, str] = {}
    chunk_count = 0
    parent_count = 0
    vector_bytes = 0
    run_id = paths.root.name

    for seq in range(next_shard):
        chunks_path, parents_path, vectors_path = _shard_paths(paths, seq)
        for shard_file in (chunks_path, parents_path, vectors_path):
            if not shard_file.is_file():
                raise CheckpointError(
                    f"missing committed shard file {shard_file.name} "
                    f"for run_id={run_id}"
                )
        try:
            chunk_rows = [
                json.loads(line)
                for line in chunks_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            parent_rows = [
                json.loads(line)
                for line in parents_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointError(
                f"unreadable committed shard {seq:05d} for run_id={run_id}: "
                f"{type(exc).__name__}"
            ) from None
        for row in chunk_rows:
            if not isinstance(row, dict) or not isinstance(row.get("content"), str):
                raise CheckpointError(
                    f"malformed chunk row in shard {seq:05d} for run_id={run_id}"
                )
            seen_hashes.add(normalized_fingerprint(row["content"]))
        for row in parent_rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("parent_id"), str)
                or not isinstance(row.get("content"), str)
            ):
                raise CheckpointError(
                    f"malformed parent row in shard {seq:05d} for run_id={run_id}"
                )
            parent_id = row["parent_id"]
            fingerprint = normalized_fingerprint(row["content"])
            existing = parent_fingerprints.get(parent_id)
            if existing is not None and existing != fingerprint:
                raise DuplicateParentId(
                    parent_id,
                    first_path=f"shard {seq:05d}",
                    path=f"shard {seq:05d}",
                )
            parent_fingerprints[parent_id] = fingerprint
        raw = vectors_path.read_bytes()
        expected_bytes = len(chunk_rows) * VECTOR_BYTES
        if len(raw) != expected_bytes:
            raise CheckpointError(
                f"vector size mismatch in shard {seq:05d} for run_id={run_id}: "
                f"expected {expected_bytes} bytes, got {len(raw)}"
            )
        chunk_count += len(chunk_rows)
        parent_count += len(parent_rows)
        vector_bytes += len(raw)

    return CommittedIndex(
        seen_hashes=seen_hashes,
        parent_fingerprints=parent_fingerprints,
        chunk_count=chunk_count,
        parent_count=parent_count,
        vector_bytes=vector_bytes,
    )


def _clean_orphans(paths: RunPaths, next_shard: int) -> None:
    if not paths.shards_dir.is_dir():
        return
    for entry in paths.shards_dir.iterdir():
        if not entry.is_file():
            continue
        if entry.name.endswith(".tmp"):
            entry.unlink()
            continue
        match = _SHARD_FILE_RE.match(entry.name)
        if match is None:
            continue
        seq = int(match.group(1))
        if seq >= next_shard:
            entry.unlink()


def load_or_init_state(
    paths: RunPaths,
    snapshot_sha256: str,
    fingerprint: str,
) -> IngestState:
    run_id = paths.root.name
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.shards_dir.mkdir(parents=True, exist_ok=True)

    if paths.checkpoint_json.exists():
        try:
            raw = json.loads(paths.checkpoint_json.read_text(encoding="utf-8"))
            state = IngestState.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise CheckpointError(
                f"invalid checkpoint for run_id={run_id}: "
                f"{type(exc).__name__}"
            ) from None
        if state.run_id != run_id:
            raise ResumeMismatch(
                run_id, f"checkpoint belongs to run_id={state.run_id}"
            )
        if state.snapshot_sha256 != snapshot_sha256:
            raise ResumeMismatch(
                run_id,
                "snapshot_sha256 differs "
                f"(checkpoint={state.snapshot_sha256}, current={snapshot_sha256})",
            )
        if state.config_fingerprint != fingerprint:
            raise ResumeMismatch(
                run_id,
                "config_fingerprint differs "
                f"(checkpoint={state.config_fingerprint}, current={fingerprint})",
            )
        _clean_orphans(paths, state.next_shard)
        index = load_committed_index(paths, state.next_shard)
        if index.chunk_count != state.counts.chunks:
            raise CheckpointError(
                f"checkpoint chunk count {state.counts.chunks} does not match "
                f"committed shards ({index.chunk_count}) for run_id={run_id}"
            )
        if index.parent_count != state.counts.parents:
            raise CheckpointError(
                f"checkpoint parent count {state.counts.parents} does not match "
                f"committed shards ({index.parent_count}) for run_id={run_id}"
            )
        return state

    state = IngestState(
        run_id=run_id,
        snapshot_sha256=snapshot_sha256,
        config_fingerprint=fingerprint,
    )
    write_checkpoint(paths, state)
    return state


def commit_shard(
    paths: RunPaths,
    state: IngestState,
    chunks: Sequence[ChunkDraft],
    parents: Sequence[dict],
    vectors: np.ndarray,
    *,
    embed_model: str | None = None,
    embed_models: Sequence[str] | None = None,
) -> IngestState:
    chunk_list = list(chunks)
    if embed_models is not None:
        if embed_model is not None:
            raise ValueError("pass either embed_model or embed_models, not both")
        models = list(embed_models)
        if len(models) != len(chunk_list):
            raise ValueError(
                "embed_models must have one entry per chunk "
                f"({len(chunk_list)}), got {len(models)}"
            )
        if any(not isinstance(model, str) or not model.strip() for model in models):
            raise ValueError("embed_models must contain non-empty strings")
    else:
        if not isinstance(embed_model, str) or not embed_model.strip():
            raise ValueError("embed_model must be a non-empty string")
        models = [embed_model] * len(chunk_list)

    parent_list = list(parents)
    array = np.asarray(vectors, dtype=np.float32)
    if chunk_list:
        if array.ndim != 2 or array.shape != (len(chunk_list), EMBED_DIM):
            raise ValueError(
                "vectors must have shape "
                f"({len(chunk_list)}, {EMBED_DIM}), got {array.shape}"
            )
    elif array.size != 0:
        raise ValueError("vectors must be empty when chunks is empty")
    else:
        array = np.empty((0, EMBED_DIM), dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("vectors must contain only finite values")

    chunk_rows = []
    for chunk, model in zip(chunk_list, models):
        row = asdict(chunk)
        row["embed_model"] = model
        row["embed_tokens"] = int(chunk.token_count)
        chunk_rows.append(row)
    chunk_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in chunk_rows
    )
    parent_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in parent_list
    )
    vector_bytes = array.astype("<f4", copy=False).tobytes(order="C")

    seq = state.next_shard
    chunks_path, parents_path, vectors_path = _shard_paths(paths, seq)
    _atomic_write_text(chunks_path, chunk_text)
    _atomic_write_text(parents_path, parent_text)
    _atomic_write_bytes(vectors_path, vector_bytes)

    new_state = state.model_copy(deep=True)
    new_state.next_shard = seq + 1
    new_state.counts.chunks += len(chunk_list)
    new_state.counts.parents += len(parent_list)
    new_state.counts.tokens += sum(int(chunk.token_count) for chunk in chunk_list)
    write_checkpoint(paths, new_state)
    return new_state
