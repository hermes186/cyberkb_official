"""Immutable index package assembly, validation, installation and rollback.

A package is a directory ``kb-<version>/`` containing ``manifest.json``,
``manifest.sha256``, ``chunks.sqlite`` (relational tables plus an external
content FTS5 index) and ``vectors.f32`` (concatenated ``<f4`` unit vectors in
global chunk id order).  Packages are archived deterministically as
``kb-<version>.tar.zst`` with a sibling ``.tar.zst.sha256`` file, installed
under ``data_dir/packages/<version>`` and activated through an atomically
written ``data_dir/current.json`` pointer.  Archives keep the
``kb-<version>/`` top-level directory, while installation moves the package
to ``data_dir/packages/<version>`` and points ``current.json`` at
``"packages/<version>"``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import zstandard
from pydantic import ValidationError

from .checkpoint import canonical_json
from .manifest import (
    BucketInfo,
    ChunkingInfo,
    EmbeddingInfo,
    Manifest,
    ManifestCounts,
    ManifestFile,
    RerankInfo,
    load_manifest,
    write_manifest,
)
from .models import AUTHORITY_WEIGHTS
from .sources import Registry

EMBED_DIM = 1024
VECTOR_BYTES = EMBED_DIM * 4
_VECTOR_NORM_TOLERANCE = 1e-3
_SAMPLE_COUNT = 32
_COPY_BUFFER = 1024 * 1024

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ARCHIVE_ROOT_RE = re.compile(r"^kb-[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHARD_FILE_RE = re.compile(
    r"^(\d{5})\.(chunks\.jsonl|parents\.jsonl|vectors\.f32)$"
)
_CHECKSUM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_CHUNK_FIELDS = {
    "parent_id",
    "chunk_index",
    "content",
    "token_count",
    "title",
    "source_id",
    "kind",
    "authority",
    "synthetic",
    "embed_model",
    "embed_tokens",
}
_PARENT_FIELDS = {
    "parent_id",
    "source_id",
    "kind",
    "title",
    "metadata",
    "content",
}
_COUNT_FIELDS = (
    "files",
    "sources",
    "records",
    "parents",
    "chunks",
    "tokens",
    "quarantine",
)


class PackageInvalid(Exception):
    """Raised when a run or package fails validation."""

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            errors = [errors]
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class PackagePointerError(ValueError):
    """Raised when ``current.json`` is missing, malformed or escapes."""


@dataclass(frozen=True)
class ValidationReport:
    package_dir: Path
    kb_version: str
    schema_version: int
    sources: int
    parents: int
    chunks: int
    full: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_COPY_BUFFER), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write JSON via a sibling temp file, fsync and os.replace."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    tmp = target.with_name(
        f".{target.name}.tmp-{secrets.token_hex(6)}"
    )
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


# ---------------------------------------------------------------------------
# build_package
# ---------------------------------------------------------------------------


def _valid_version(kb_version: Any) -> bool:
    return (
        isinstance(kb_version, str)
        and bool(_VERSION_RE.fullmatch(kb_version))
        and ".." not in kb_version
    )


def _registry_spec(registry: Registry, source_id: str):
    for rule in registry.rules:
        if rule.source_id == source_id:
            return rule
    return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _load_shards(
    run_dir: Path, errors: list[str]
) -> tuple[
    list[int],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, list[Path]],
]:
    """Read and structurally validate all shards in order."""

    shards_dir = run_dir / "shards"
    found: dict[int, dict[str, Path]] = {}
    if not shards_dir.is_dir():
        errors.append(f"shards directory missing: {shards_dir}")
        return [], [], [], {}, {}
    for entry in sorted(shards_dir.iterdir()):
        if not entry.is_file():
            continue
        match = _SHARD_FILE_RE.fullmatch(entry.name)
        if match is None:
            if entry.name.endswith(".tmp"):
                errors.append(
                    f"uncommitted shard temp file present: {entry.name}"
                )
            else:
                errors.append(
                    f"unexpected file in shards directory: {entry.name}"
                )
            continue
        seq = int(match.group(1))
        found.setdefault(seq, {})[match.group(2)] = entry

    seqs = sorted(found)
    if seqs != list(range(len(seqs))):
        errors.append(
            "shard numbering must be contiguous from 0; "
            f"found {seqs}"
        )
    complete_seqs: list[int] = []
    for seq in seqs:
        files = found[seq]
        missing = {
            "chunks.jsonl",
            "parents.jsonl",
            "vectors.f32",
        } - set(files)
        if missing:
            errors.append(
                f"shard {seq:05d} missing files: {sorted(missing)}"
            )
            continue
        complete_seqs.append(seq)

    chunks: list[dict[str, Any]] = []
    parents_map: dict[str, dict[str, Any]] = {}
    parent_order: list[str] = []
    vector_paths: dict[str, list[Path]] = {"paths": []}
    seen_pairs: set[tuple[str, int]] = set()

    for seq in complete_seqs:
        files = found[seq]
        chunks_path = files["chunks.jsonl"]
        parents_path = files["parents.jsonl"]
        vectors_path = files["vectors.f32"]

        shard_chunks: list[dict[str, Any]] = []
        try:
            raw_lines = chunks_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(
                f"shard {seq:05d} chunks unreadable: {type(exc).__name__}"
            )
            raw_lines = []
        for line_no, line in enumerate(raw_lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append(
                    f"shard {seq:05d} chunks line {line_no}: invalid JSON"
                )
                continue
            problem = _validate_chunk_row(row)
            if problem:
                errors.append(
                    f"shard {seq:05d} chunks line {line_no}: {problem}"
                )
                continue
            pair = (row["parent_id"], row["chunk_index"])
            if pair in seen_pairs:
                errors.append(
                    "duplicate chunk (parent_id, chunk_index): "
                    f"{pair[0]!r}/{pair[1]}"
                )
            seen_pairs.add(pair)
            shard_chunks.append(row)

        try:
            parent_lines = parents_path.read_text(
                encoding="utf-8"
            ).splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(
                f"shard {seq:05d} parents unreadable: {type(exc).__name__}"
            )
            parent_lines = []
        for line_no, line in enumerate(parent_lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append(
                    f"shard {seq:05d} parents line {line_no}: invalid JSON"
                )
                continue
            problem = _validate_parent_row(row)
            if problem:
                errors.append(
                    f"shard {seq:05d} parents line {line_no}: {problem}"
                )
                continue
            parent_id = row["parent_id"]
            existing = parents_map.get(parent_id)
            if existing is not None:
                if (
                    existing["content"] != row["content"]
                    or existing["metadata"] != row["metadata"]
                    or existing["source_id"] != row["source_id"]
                    or existing["kind"] != row["kind"]
                    or existing["title"] != row["title"]
                ):
                    errors.append(
                        f"conflicting duplicate parent row {parent_id!r} "
                        f"in shard {seq:05d}"
                    )
                continue
            parents_map[parent_id] = row
            parent_order.append(parent_id)

        try:
            vector_size = vectors_path.stat().st_size
        except OSError as exc:
            errors.append(
                f"shard {seq:05d} vectors unreadable: {type(exc).__name__}"
            )
            continue
        expected_size = len(shard_chunks) * VECTOR_BYTES
        if vector_size != expected_size:
            errors.append(
                f"shard {seq:05d} vectors size {vector_size} does not match "
                f"{len(shard_chunks)} chunks ({expected_size} bytes)"
            )
        vector_paths["paths"].append(vectors_path)
        chunks.extend(shard_chunks)

    return seqs, chunks, parent_order, parents_map, vector_paths


def _validate_chunk_row(row: Any) -> str | None:
    if not isinstance(row, dict):
        return "row is not an object"
    missing = sorted(_CHUNK_FIELDS - set(row))
    if missing:
        return f"missing fields {missing}"
    if not isinstance(row["parent_id"], str) or not row["parent_id"]:
        return "parent_id must be a non-empty string"
    if not _is_int(row["chunk_index"]) or row["chunk_index"] < 0:
        return "chunk_index must be a non-negative integer"
    if not isinstance(row["content"], str):
        return "content must be a string"
    if not _is_int(row["token_count"]) or row["token_count"] < 0:
        return "token_count must be a non-negative integer"
    if not isinstance(row["title"], str):
        return "title must be a string"
    if not isinstance(row["source_id"], str) or not row["source_id"]:
        return "source_id must be a non-empty string"
    if not isinstance(row["kind"], str) or not row["kind"]:
        return "kind must be a non-empty string"
    if not _is_number(row["authority"]):
        return "authority must be a finite number"
    if not isinstance(row["synthetic"], bool):
        return "synthetic must be a boolean"
    if not isinstance(row["embed_model"], str) or not row["embed_model"].strip():
        return "embed_model must be a non-empty string"
    if not _is_int(row["embed_tokens"]) or row["embed_tokens"] < 0:
        return "embed_tokens must be a non-negative integer"
    return None


def _validate_parent_row(row: Any) -> str | None:
    if not isinstance(row, dict):
        return "row is not an object"
    missing = sorted(_PARENT_FIELDS - set(row))
    if missing:
        return f"missing fields {missing}"
    if not isinstance(row["parent_id"], str) or not row["parent_id"]:
        return "parent_id must be a non-empty string"
    if not isinstance(row["source_id"], str) or not row["source_id"]:
        return "source_id must be a non-empty string"
    if not isinstance(row["kind"], str) or not row["kind"]:
        return "kind must be a non-empty string"
    if not isinstance(row["title"], str):
        return "title must be a string"
    if not isinstance(row["metadata"], dict):
        return "metadata must be an object"
    if not isinstance(row["content"], str):
        return "content must be a string"
    return None


def _validate_manifest_input(
    run_dir: Path, kb_version: str, registry: Registry
) -> tuple[dict[str, Any], list[ManifestFile], list[dict[str, Any]]]:
    """Validate manifest_input + shards; return (input, files, chunks)."""

    errors: list[str] = []
    if not _valid_version(kb_version):
        raise PackageInvalid([f"invalid kb_version: {kb_version!r}"])

    input_path = run_dir / "manifest_input.json"
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackageInvalid(
            [f"cannot read manifest_input.json: {type(exc).__name__}"]
        ) from None
    if not isinstance(raw, dict):
        raise PackageInvalid(["manifest_input.json must be a JSON object"])

    if raw.get("schema") != 1:
        errors.append(
            f"unsupported manifest_input schema: {raw.get('schema')!r}"
        )
    if raw.get("completed") is not True:
        errors.append(
            "run is not completed: completed="
            f"{raw.get('completed')!r}"
        )
    if raw.get("partial_run") is not False:
        errors.append(
            "run is partial: partial_run="
            f"{raw.get('partial_run')!r}"
        )

    snapshot = raw.get("snapshot")
    repo_id = ""
    listed_at = ""
    snapshot_files: list[Any] | None = None
    if not isinstance(snapshot, dict):
        errors.append("manifest_input.snapshot must be an object")
    else:
        repo_id = snapshot.get("repo_id")
        listed_at = snapshot.get("listed_at")
        if not isinstance(repo_id, str) or not repo_id.strip():
            errors.append("manifest_input.snapshot.repo_id is missing")
            repo_id = ""
        if not isinstance(listed_at, str) or not listed_at.strip():
            errors.append("manifest_input.snapshot.listed_at is missing")
            listed_at = ""
        snapshot_files = snapshot.get("files")
        if not isinstance(snapshot_files, list):
            errors.append("manifest_input.snapshot.files must be a list")
            snapshot_files = None

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list):
        errors.append("manifest_input.sources must be a list")
        raw_sources = []

    files: list[ManifestFile] = []
    source_ids: set[str] = set()
    for index, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            errors.append(f"sources[{index}] must be an object")
            continue
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            errors.append(
                f"sources[{index}].sha256 must be a non-null 64-hex digest"
            )
        try:
            file_model = ManifestFile.model_validate(entry)
        except ValidationError as exc:
            errors.append(
                f"sources[{index}] invalid: "
                f"{exc.errors()[0].get('msg', 'validation error')}"
            )
            continue
        if file_model.source_id in source_ids:
            errors.append(
                f"duplicate source_id in sources: {file_model.source_id!r}"
            )
        source_ids.add(file_model.source_id)
        files.append(file_model)

    counts = raw.get("counts")
    if not isinstance(counts, dict):
        errors.append("manifest_input.counts must be an object")
        counts = {}
    for key in _COUNT_FIELDS:
        value = counts.get(key)
        if not _is_int(value) or value < 0:
            errors.append(
                f"counts.{key} must be a non-negative integer"
            )

    if all(_is_int(counts.get(key)) for key in _COUNT_FIELDS):
        sums = {
            "sources": len(files),
            "records": sum(entry.records for entry in files),
            "chunks": sum(entry.chunks for entry in files),
            "tokens": sum(entry.tokens for entry in files),
            "quarantine": sum(entry.quarantine for entry in files),
        }
        for key, expected in sums.items():
            if counts.get(key) != expected:
                errors.append(
                    f"counts.{key}={counts.get(key)} does not match "
                    f"the sum over sources ({expected})"
                )
        if (
            snapshot_files is not None
            and counts.get("files") != len(snapshot_files)
        ):
            errors.append(
                f"counts.files={counts.get('files')} does not match "
                f"snapshot.files ({len(snapshot_files)})"
            )

    chunking: ChunkingInfo | None = None
    raw_chunking = raw.get("chunking")
    try:
        chunking = ChunkingInfo.model_validate(raw_chunking)
    except ValidationError as exc:
        errors.append(
            "manifest_input.chunking is invalid: "
            f"{exc.errors()[0].get('msg', 'validation error')}"
        )

    # Registry rules for every source.
    registry_specs: dict[str, Any] = {}
    for entry in files:
        spec = _registry_spec(registry, entry.source_id)
        if spec is None:
            errors.append(
                f"no registry rule for source_id {entry.source_id!r}"
            )
        else:
            registry_specs[entry.source_id] = spec

    seqs, chunks, parent_order, parents_map, vector_paths = _load_shards(
        run_dir, errors
    )
    total_chunks = len(chunks)
    total_tokens = sum(int(row["token_count"]) for row in chunks)

    # Referential integrity and per-source counts.
    chunk_sources = {row["source_id"] for row in chunks}
    for source_id in sorted(chunk_sources - source_ids):
        errors.append(
            f"chunks reference unknown source_id {source_id!r}"
        )
    referenced_parents = {row["parent_id"] for row in chunks}
    for parent_id in sorted(referenced_parents - set(parents_map)):
        errors.append(
            f"chunks reference missing parent_id {parent_id!r}"
        )
    for parent_id, parent in parents_map.items():
        if parent["source_id"] not in source_ids:
            errors.append(
                f"parent {parent_id!r} references unknown source_id "
                f"{parent['source_id']!r}"
            )
    kept_parent_ids = [
        parent_id
        for parent_id in parent_order
        if parent_id in referenced_parents
    ]
    source_chunk_counts: dict[str, int] = {}
    source_tokens: dict[str, int] = {}
    for row in chunks:
        sid = row["source_id"]
        source_chunk_counts[sid] = source_chunk_counts.get(sid, 0) + 1
        source_tokens[sid] = source_tokens.get(sid, 0) + int(
            row["token_count"]
        )
    for entry in files:
        if source_chunk_counts.get(entry.source_id, 0) != entry.chunks:
            errors.append(
                f"source {entry.source_id!r} chunks={entry.chunks} does "
                "not match shard chunk rows "
                f"({source_chunk_counts.get(entry.source_id, 0)})"
            )
        if source_tokens.get(entry.source_id, 0) != entry.tokens:
            errors.append(
                f"source {entry.source_id!r} tokens={entry.tokens} does "
                "not match shard chunk tokens "
                f"({source_tokens.get(entry.source_id, 0)})"
            )

    if all(_is_int(counts.get(key)) for key in _COUNT_FIELDS):
        if counts.get("chunks") != total_chunks:
            errors.append(
                f"counts.chunks={counts.get('chunks')} does not match "
                f"shard chunk rows ({total_chunks})"
            )
        if counts.get("tokens") != total_tokens:
            errors.append(
                f"counts.tokens={counts.get('tokens')} does not match "
                f"shard chunk tokens ({total_tokens})"
            )
        if counts.get("parents") != len(kept_parent_ids):
            errors.append(
                f"counts.parents={counts.get('parents')} does not match "
                f"deduplicated referenced parent rows "
                f"({len(kept_parent_ids)})"
            )
    if total_chunks > 0 and not seqs:
        errors.append("no shards found for non-empty run")
    if total_chunks == 0 and seqs:
        errors.append("shards present but no chunk rows found")

    if errors:
        raise PackageInvalid(errors)
    if chunking is None:
        raise PackageInvalid(["manifest_input.chunking is invalid"])

    enriched = {
        "raw": raw,
        "repo_id": repo_id,
        "listed_at": listed_at,
        "files": files,
        "counts": counts,
        "chunking": chunking,
        "registry_specs": registry_specs,
        "chunks": chunks,
        "parent_order": kept_parent_ids,
        "parents_map": parents_map,
        "vector_paths": vector_paths["paths"],
    }
    return enriched, files, chunks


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


def build_package(
    run_dir: Path, out_dir: Path, kb_version: str, registry: Registry
) -> Path:
    """Build an immutable package directory from a completed run."""

    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    if not _valid_version(kb_version):
        raise PackageInvalid([f"invalid kb_version: {kb_version!r}"])

    (
        info,
        files,
        chunks,
    ) = _validate_manifest_input(run_dir, kb_version, registry)

    destination = out_dir / f"kb-{kb_version}"
    if destination.exists():
        raise PackageInvalid(
            [f"destination already exists: {destination}"]
        )
    if out_dir.exists() and not out_dir.is_dir():
        raise PackageInvalid([f"out_dir is not a directory: {out_dir}"])

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / (
        f".tmp-kb-{kb_version}-{secrets.token_hex(6)}"
    )
    tmp_dir.mkdir()
    try:
        counts = info["counts"]
        chunking: ChunkingInfo = info["chunking"]
        parent_order: list[str] = info["parent_order"]
        parents_map: dict[str, dict[str, Any]] = info["parents_map"]
        registry_specs = info["registry_specs"]

        n_chunks_by_parent: dict[str, int] = {}
        for row in chunks:
            pid = row["parent_id"]
            n_chunks_by_parent[pid] = n_chunks_by_parent.get(pid, 0) + 1

        embedding = EmbeddingInfo()
        embedding_json = canonical_json(
            embedding.model_dump(mode="json")
        )
        chunking_json = canonical_json(chunking.model_dump(mode="json"))

        sqlite_path = tmp_dir / "chunks.sqlite"
        connection = sqlite3.connect(str(sqlite_path))
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.executescript(_SQLITE_SCHEMA)
            connection.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                [
                    ("schema_version", "1"),
                    ("kb_version", kb_version),
                    ("embedding_json", embedding_json),
                    ("chunking_json", chunking_json),
                ],
            )
            source_rows = []
            for entry in files:
                spec = registry_specs[entry.source_id]
                route = spec.route
                authority = float(AUTHORITY_WEIGHTS[route])
                synthetic = 1 if route == "synthetic" else 0
                source_rows.append(
                    (
                        entry.source_id,
                        entry.path,
                        route,
                        authority,
                        synthetic,
                        spec.kind,
                        entry.xet_hash,
                        entry.sha256,
                        entry.records,
                        entry.chunks,
                        entry.tokens,
                    )
                )
            connection.executemany(
                "INSERT INTO sources(source_id, path, route, authority, "
                "synthetic, kind, xet_hash, file_sha256, records, chunks, "
                "tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                source_rows,
            )
            parent_rows = []
            for parent_id in parent_order:
                parent = parents_map[parent_id]
                parent_rows.append(
                    (
                        parent_id,
                        parent["source_id"],
                        parent["kind"],
                        parent["title"],
                        canonical_json(parent["metadata"]),
                        parent["content"],
                        n_chunks_by_parent.get(parent_id, 0),
                    )
                )
            connection.executemany(
                "INSERT INTO parents(parent_id, source_id, kind, title, "
                "metadata, content, n_chunks) VALUES (?, ?, ?, ?, ?, ?, ?)",
                parent_rows,
            )
            chunk_rows = []
            for chunk_id, row in enumerate(chunks):
                chunk_rows.append(
                    (
                        chunk_id,
                        row["parent_id"],
                        row["source_id"],
                        row["kind"],
                        row["title"],
                        row["content"],
                        int(row["token_count"]),
                        int(row["chunk_index"]),
                        float(row["authority"]),
                        1 if row["synthetic"] else 0,
                    )
                )
            connection.executemany(
                "INSERT INTO chunks(id, parent_id, source_id, kind, title, "
                "content, token_count, chunk_index, authority, synthetic) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                chunk_rows,
            )
            connection.execute(
                "INSERT INTO chunks_fts(rowid, title, content) "
                "SELECT id, title, content FROM chunks"
            )
            connection.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')"
            )
            connection.commit()
        finally:
            connection.close()

        vectors_path = tmp_dir / "vectors.f32"
        with open(vectors_path, "wb") as out_handle:
            for shard_vectors in info["vector_paths"]:
                with open(shard_vectors, "rb") as in_handle:
                    shutil.copyfileobj(
                        in_handle, out_handle, length=_COPY_BUFFER
                    )
            out_handle.flush()
            os.fsync(out_handle.fileno())
        expected_vector_bytes = len(chunks) * VECTOR_BYTES
        if vectors_path.stat().st_size != expected_vector_bytes:
            raise PackageInvalid(
                [
                    "vectors.f32 size "
                    f"{vectors_path.stat().st_size} does not match "
                    f"{len(chunks)} chunks ({expected_vector_bytes} bytes)"
                ]
            )

        sqlite_sha = _sha256_file(sqlite_path)
        vectors_sha = _sha256_file(vectors_path)

        manifest = Manifest(
            schema_version=1,
            kb_version=kb_version,
            created_at=_utc_now(),
            bucket=BucketInfo(
                repo_id=info["repo_id"], listed_at=info["listed_at"]
            ),
            embedding=embedding,
            rerank=RerankInfo(),
            chunking=chunking,
            files=files,
            counts=ManifestCounts(
                files=counts["files"],
                sources=len(files),
                records=sum(entry.records for entry in files),
                parents=len(parent_order),
                chunks=len(chunks),
                tokens=sum(int(row["token_count"]) for row in chunks),
                quarantine=sum(entry.quarantine for entry in files),
            ),
            checksums={
                "chunks.sqlite": sqlite_sha,
                "vectors.f32": vectors_sha,
            },
        )
        write_manifest(manifest, tmp_dir / "manifest.json")
        manifest_sha = _sha256_file(tmp_dir / "manifest.json")
        (tmp_dir / "manifest.sha256").write_text(
            f"{manifest_sha}  manifest.json\n",
            encoding="utf-8",
            newline="\n",
        )

        tmp_dir.rename(destination)
    except ValidationError as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise PackageInvalid(
            [f"manifest validation failed: {exc.errors()[0].get('msg', str(exc))}"]
        ) from None
    except PackageInvalid:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return destination


# ---------------------------------------------------------------------------
# validate_package
# ---------------------------------------------------------------------------


def _safe_checksum_name(name: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(_CHECKSUM_NAME_RE.fullmatch(name))
        and ".." not in name
    )


# Unicode word tokens (matching the spirit of unicode61: letters/digits,
# splitting on punctuation and underscore, no ASCII-only restriction).
_FTS_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_PROBE_TOKEN_LIMIT = 5


def _fts_probe_tokens(*texts: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for match in _FTS_WORD_RE.finditer(text):
            token = match.group(0)
            if token and token not in seen:
                seen.add(token)
                tokens.append(token)
                if len(tokens) >= _FTS_PROBE_TOKEN_LIMIT:
                    return tokens
    return tokens


def _fts_quote(token: str) -> str:
    """Quote a token as an FTS5 string so operators/keywords stay literal."""

    return '"' + token.replace('"', '""') + '"'


def _sample_indices(count: int) -> list[int]:
    if count <= 0:
        return []
    first = range(0, min(_SAMPLE_COUNT, count))
    middle_start = max(0, count // 2 - _SAMPLE_COUNT // 2)
    middle = range(middle_start, min(count, middle_start + _SAMPLE_COUNT))
    last_start = max(0, count - _SAMPLE_COUNT)
    last = range(last_start, count)
    return sorted(set(first) | set(middle) | set(last))


def validate_package(
    package_dir: Path, *, full: bool = True
) -> ValidationReport:
    """Validate an extracted package directory; raise PackageInvalid."""

    package_dir = Path(package_dir)
    if not package_dir.is_dir():
        raise PackageInvalid(
            [f"package directory not found: {package_dir}"]
        )
    errors: list[str] = []

    manifest_path = package_dir / "manifest.json"
    manifest_bytes: bytes | None = None
    manifest: Manifest | None = None
    if not manifest_path.is_file():
        errors.append("missing manifest.json")
    else:
        try:
            manifest_bytes = manifest_path.read_bytes()
            manifest = Manifest.model_validate(
                json.loads(manifest_bytes.decode("utf-8"))
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            detail = str(exc)
            if isinstance(exc, ValidationError):
                first = exc.errors()[0]
                detail = f"{'.'.join(str(part) for part in first.get('loc', ()))}: {first.get('msg', 'invalid')}"
            errors.append(f"invalid manifest.json: {detail}")
            manifest = None

    sha_path = package_dir / "manifest.sha256"
    if not sha_path.is_file():
        errors.append("missing manifest.sha256")
    elif manifest_bytes is not None:
        try:
            tokens = sha_path.read_text(encoding="utf-8").strip().split()
        except (OSError, UnicodeDecodeError):
            tokens = []
        expected_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        if len(tokens) < 1 or not _SHA256_RE.fullmatch(tokens[0]):
            errors.append("malformed manifest.sha256")
        elif len(tokens) >= 2 and tokens[1] != "manifest.json":
            errors.append(
                f"manifest.sha256 names {tokens[1]!r}, expected 'manifest.json'"
            )
        elif tokens[0] != expected_manifest_sha:
            errors.append(
                "manifest.sha256 does not match manifest.json "
                f"(expected {expected_manifest_sha}, got {tokens[0]})"
            )

    if manifest is None:
        raise PackageInvalid(errors)

    embedding = manifest.embedding
    if embedding.provider != "siliconflow":
        errors.append(
            f"embedding.provider must be 'siliconflow', got {embedding.provider!r}"
        )
    if embedding.dimensions != EMBED_DIM:
        errors.append(
            f"embedding.dimensions must be 1024, got {embedding.dimensions}"
        )
    if embedding.normalization != "l2":
        errors.append(
            f"embedding.normalization must be 'l2', got {embedding.normalization!r}"
        )

    for name in ("chunks.sqlite", "vectors.f32"):
        if not (package_dir / name).is_file():
            errors.append(f"missing {name}")
    if "chunks.sqlite" not in manifest.checksums:
        errors.append("manifest checksums missing chunks.sqlite")
    if "vectors.f32" not in manifest.checksums:
        errors.append("manifest checksums missing vectors.f32")
    for name in manifest.checksums:
        if not _safe_checksum_name(name):
            errors.append(f"unsafe checksum file name: {name!r}")
            continue
        if not (package_dir / name).is_file():
            errors.append(f"missing checksummed file {name}")

    sqlite_path = package_dir / "chunks.sqlite"
    if sqlite_path.is_file() and sqlite_path.stat().st_size == 0:
        errors.append("chunks.sqlite is empty")

    vectors_path = package_dir / "vectors.f32"
    vectors_size_ok = False
    if vectors_path.is_file():
        size = vectors_path.stat().st_size
        expected_size = manifest.counts.chunks * VECTOR_BYTES
        if size != expected_size:
            errors.append(
                f"vectors.f32 size {size} does not match expected "
                f"{expected_size} bytes for {manifest.counts.chunks} chunks"
            )
        else:
            vectors_size_ok = True

    if full:
        for name, expected in manifest.checksums.items():
            if not _safe_checksum_name(name):
                continue
            path = package_dir / name
            if not path.is_file():
                continue
            actual = _sha256_file(path)
            if actual != expected:
                errors.append(
                    f"checksum mismatch for {name}: expected {expected}, "
                    f"got {actual}"
                )

    if sqlite_path.is_file() and sqlite_path.stat().st_size > 0:
        # Packages are immutable: never open the SQLite file read-write and
        # never create journal/WAL files next to it.
        readonly_uri = (
            f"{sqlite_path.resolve().as_uri()}?mode=ro&immutable=1"
        )
        try:
            connection = sqlite3.connect(readonly_uri, uri=True)
        except sqlite3.DatabaseError as exc:
            errors.append(f"sqlite database unreadable: {exc}")
            connection = None
        if connection is not None:
            try:
                try:
                    integrity_rows = connection.execute(
                        "PRAGMA integrity_check"
                    ).fetchall()
                    if not integrity_rows or integrity_rows[0][0] != "ok":
                        errors.append(
                            "sqlite integrity_check failed: "
                            f"{integrity_rows[:1]}"
                        )
                except sqlite3.DatabaseError as exc:
                    errors.append(f"sqlite database is corrupt: {exc}")

                meta: dict[str, str] = {}
                meta_ok = False
                try:
                    meta = dict(
                        connection.execute(
                            "SELECT key, value FROM meta"
                        ).fetchall()
                    )
                    meta_ok = True
                except sqlite3.DatabaseError as exc:
                    errors.append(f"sqlite meta table unreadable: {exc}")
                if meta_ok:
                    for key in (
                        "schema_version",
                        "kb_version",
                        "embedding_json",
                        "chunking_json",
                    ):
                        if key not in meta:
                            errors.append(
                                f"sqlite meta missing key {key!r}"
                            )
                    if (
                        "schema_version" in meta
                        and meta["schema_version"] != "1"
                    ):
                        errors.append(
                            "sqlite meta schema_version must be '1', got "
                            f"{meta['schema_version']!r}"
                        )
                    if (
                        "kb_version" in meta
                        and meta["kb_version"] != manifest.kb_version
                    ):
                        errors.append(
                            "sqlite meta kb_version "
                            f"{meta['kb_version']!r} does not match manifest "
                            f"{manifest.kb_version!r}"
                        )
                    if "embedding_json" in meta:
                        try:
                            embedding_meta = json.loads(
                                meta["embedding_json"]
                            )
                            if (
                                embedding_meta.get("provider") != "siliconflow"
                                or embedding_meta.get("dimensions")
                                != EMBED_DIM
                                or embedding_meta.get("normalization") != "l2"
                            ):
                                errors.append(
                                    "sqlite meta embedding_json must describe "
                                    "siliconflow/1024/l2"
                                )
                        except (json.JSONDecodeError, AttributeError):
                            errors.append(
                                "sqlite meta embedding_json is not valid JSON"
                            )
                    if "chunking_json" in meta:
                        try:
                            chunking_meta = json.loads(
                                meta["chunking_json"]
                            )
                            if chunking_meta != manifest.chunking.model_dump(
                                mode="json"
                            ):
                                errors.append(
                                    "sqlite meta chunking_json does not match "
                                    "manifest chunking"
                                )
                        except json.JSONDecodeError:
                            errors.append(
                                "sqlite meta chunking_json is not valid JSON"
                            )

                try:
                    row = connection.execute(
                        "SELECT (SELECT COUNT(*) FROM chunks), "
                        "(SELECT COUNT(*) FROM parents), "
                        "(SELECT COUNT(*) FROM sources)"
                    ).fetchone()
                    chunks_n, parents_n, sources_n = (
                        int(row[0]),
                        int(row[1]),
                        int(row[2]),
                    )
                except sqlite3.DatabaseError as exc:
                    errors.append(f"sqlite schema unreadable: {exc}")
                else:
                    if chunks_n != manifest.counts.chunks:
                        errors.append(
                            f"chunks row count {chunks_n} does not match "
                            f"manifest counts.chunks {manifest.counts.chunks}"
                        )
                    if parents_n != manifest.counts.parents:
                        errors.append(
                            f"parents row count {parents_n} does not match "
                            f"manifest counts.parents {manifest.counts.parents}"
                        )
                    if sources_n != manifest.counts.sources:
                        errors.append(
                            f"sources row count {sources_n} does not match "
                            f"manifest counts.sources {manifest.counts.sources}"
                        )
                    try:
                        fts_n = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM chunks_fts"
                            ).fetchone()[0]
                        )
                        if fts_n != chunks_n:
                            errors.append(
                                f"chunks_fts row count {fts_n} does not match "
                                f"chunks count {chunks_n}"
                            )
                    except sqlite3.DatabaseError as exc:
                        errors.append(
                            f"chunks_fts table unreadable: {exc}"
                        )
                    # Read-only FTS consistency check: a token taken from
                    # sampled chunk rows (fetched by bounded id query, never
                    # the full chunks table) must resolve to that chunk's
                    # rowid through the FTS index; no write statement is
                    # issued. Tokens are quoted as FTS5 strings and tried as
                    # Unicode words so mixed-script tokens, diacritics,
                    # punctuation and FTS5 operators remain literal.
                    try:
                        sample_ids: list[int] = []
                        for position in _sample_indices(chunks_n):
                            id_row = connection.execute(
                                "SELECT id FROM chunks ORDER BY id "
                                "LIMIT 1 OFFSET ?",
                                (position,),
                            ).fetchone()
                            if id_row is not None:
                                sample_ids.append(int(id_row[0]))
                        missing_from_fts: list[int] = []
                        if sample_ids:
                            placeholders = ", ".join(
                                "?" for _ in sample_ids
                            )
                            sample_rows = connection.execute(
                                "SELECT id, title, content FROM chunks "
                                f"WHERE id IN ({placeholders}) ORDER BY id",
                                sample_ids,
                            ).fetchall()
                            for chunk_id, title, content in sample_rows:
                                tokens = _fts_probe_tokens(title, content)
                                if not tokens:
                                    continue
                                matched = False
                                for token in tokens:
                                    hits = {
                                        int(row[0])
                                        for row in connection.execute(
                                            "SELECT rowid FROM chunks_fts "
                                            "WHERE chunks_fts MATCH ?",
                                            (_fts_quote(token),),
                                        )
                                    }
                                    if int(chunk_id) in hits:
                                        matched = True
                                        break
                                if not matched:
                                    missing_from_fts.append(int(chunk_id))
                        if missing_from_fts:
                            errors.append(
                                "chunks_fts index missing sampled chunk ids "
                                f"{missing_from_fts[:5]}"
                            )
                    except sqlite3.DatabaseError as exc:
                        errors.append(
                            f"chunks_fts consistency check failed: {exc}"
                        )
                    try:
                        orphan_chunks = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM chunks c LEFT JOIN "
                                "parents p ON c.parent_id = p.parent_id "
                                "WHERE p.parent_id IS NULL"
                            ).fetchone()[0]
                        )
                        if orphan_chunks:
                            errors.append(
                                f"{orphan_chunks} chunks reference missing "
                                "parent rows"
                            )
                        bad_parent_counts = int(
                            connection.execute(
                                "SELECT COUNT(*) FROM parents p WHERE "
                                "p.n_chunks != (SELECT COUNT(*) FROM chunks c "
                                "WHERE c.parent_id = p.parent_id)"
                            ).fetchone()[0]
                        )
                        if bad_parent_counts:
                            errors.append(
                                f"{bad_parent_counts} parents have n_chunks "
                                "that does not match their chunk rows"
                            )
                    except sqlite3.DatabaseError as exc:
                        errors.append(
                            f"sqlite referential check failed: {exc}"
                        )
            finally:
                connection.close()

    if vectors_path.is_file() and vectors_size_ok:
        chunk_count = manifest.counts.chunks
        indices = _sample_indices(chunk_count)
        bad_finite: list[int] = []
        bad_norm: list[tuple[int, float]] = []
        if indices:
            try:
                with open(vectors_path, "rb") as handle:
                    for index in indices:
                        handle.seek(index * VECTOR_BYTES)
                        raw = handle.read(VECTOR_BYTES)
                        if len(raw) != VECTOR_BYTES:
                            errors.append(
                                "vectors.f32 truncated at chunk id "
                                f"{index}"
                            )
                            break
                        vector = np.frombuffer(raw, dtype="<f4")
                        if not np.isfinite(vector).all():
                            bad_finite.append(index)
                            continue
                        norm = float(
                            np.linalg.norm(vector.astype(np.float64))
                        )
                        if abs(norm - 1.0) > _VECTOR_NORM_TOLERANCE:
                            bad_norm.append((index, norm))
            except OSError as exc:
                errors.append(
                    f"vectors.f32 unreadable: {type(exc).__name__}"
                )
        if bad_finite:
            errors.append(
                "vectors.f32 contains non-finite values at chunk ids "
                f"{bad_finite[:5]}"
            )
        if bad_norm:
            first_index, first_norm = bad_norm[0]
            errors.append(
                "vectors.f32 has non-unit L2 norm at chunk ids "
                f"{[index for index, _norm in bad_norm[:5]]} "
                f"(chunk id {first_index} norm={first_norm:.6f})"
            )

    if errors:
        raise PackageInvalid(errors)
    return ValidationReport(
        package_dir=package_dir,
        kb_version=manifest.kb_version,
        schema_version=manifest.schema_version,
        sources=manifest.counts.sources,
        parents=manifest.counts.parents,
        chunks=manifest.counts.chunks,
        full=full,
    )


# ---------------------------------------------------------------------------
# create_archive
# ---------------------------------------------------------------------------


def create_archive(
    package_dir: Path, out_tar: Path, level: int = 3
) -> Path:
    """Write a deterministic ``.tar.zst`` archive and its sha256 file."""

    package_dir = Path(package_dir)
    out_tar = Path(out_tar)
    if not package_dir.is_dir():
        raise PackageInvalid(
            [f"package directory not found: {package_dir}"]
        )
    root_name = package_dir.name
    if not root_name or not _ARCHIVE_ROOT_RE.fullmatch(root_name):
        raise PackageInvalid(
            [f"invalid package directory name: {root_name!r}"]
        )

    entries: list[tuple[str, Path]] = []
    for path in package_dir.rglob("*"):
        if path.is_symlink():
            raise PackageInvalid(
                [f"refusing to archive symlink: {path.name}"]
            )
        relative = path.relative_to(package_dir).as_posix()
        entries.append((f"{root_name}/{relative}", path))
    entries.sort(key=lambda item: item[0])

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_name(
        f".{out_tar.name}.tmp-{secrets.token_hex(6)}"
    )
    sha_path = out_tar.with_name(out_tar.name + ".sha256")
    tmp_sha = sha_path.with_name(
        f".{sha_path.name}.tmp-{secrets.token_hex(6)}"
    )
    try:
        with open(tmp_tar, "wb") as handle:
            compressor = zstandard.ZstdCompressor(
                level=level,
                write_checksum=False,
                write_content_size=True,
                threads=0,
            )
            with compressor.stream_writer(handle, closefd=False) as writer:
                with tarfile.open(
                    fileobj=writer,
                    mode="w",
                    format=tarfile.USTAR_FORMAT,
                ) as tar:
                    root_info = tarfile.TarInfo(root_name)
                    root_info.type = tarfile.DIRTYPE
                    root_info.mode = 0o755
                    root_info.size = 0
                    root_info.mtime = 0
                    root_info.uid = 0
                    root_info.gid = 0
                    root_info.uname = ""
                    root_info.gname = ""
                    tar.addfile(root_info)
                    for arcname, path in entries:
                        info = tarfile.TarInfo(arcname)
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        if path.is_dir():
                            info.type = tarfile.DIRTYPE
                            info.mode = 0o755
                            info.size = 0
                            tar.addfile(info)
                        elif path.is_file():
                            info.type = tarfile.REGTYPE
                            info.mode = 0o644
                            info.size = path.stat().st_size
                            with open(path, "rb") as source:
                                tar.addfile(info, source)
                        else:
                            raise PackageInvalid(
                                [
                                    "unsupported file type in package: "
                                    f"{path.name}"
                                ]
                            )
                writer.flush()
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha256_file(tmp_tar)
        os.replace(tmp_tar, out_tar)
        tmp_sha.write_text(
            f"{digest}  {out_tar.name}\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(tmp_sha, sha_path)
    except BaseException:
        for leftover in (tmp_tar, tmp_sha):
            try:
                leftover.unlink()
            except OSError:
                pass
        raise
    return out_tar


# ---------------------------------------------------------------------------
# install / activate / active
# ---------------------------------------------------------------------------


def _extract_archive(tar_path: Path, incoming: Path) -> Path:
    incoming_resolved = incoming.resolve()
    top_name: str | None = None
    seen_files: set[str] = set()
    decompressor = zstandard.ZstdDecompressor()
    try:
        with open(tar_path, "rb") as raw_handle:
            with decompressor.stream_reader(raw_handle) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as tar:
                    for member in tar:
                        name = member.name
                        if (
                            not isinstance(name, str)
                            or not name
                            or "\x00" in name
                        ):
                            raise PackageInvalid(
                                ["archive contains an invalid member name"]
                            )
                        if "\\" in name or ":" in name:
                            raise PackageInvalid(
                                [f"unsafe archive member name: {name!r}"]
                            )
                        pure = PurePosixPath(name)
                        if pure.is_absolute() or name.startswith("/"):
                            raise PackageInvalid(
                                [f"absolute archive member rejected: {name!r}"]
                            )
                        if any(part == ".." for part in pure.parts):
                            raise PackageInvalid(
                                [
                                    "path traversal archive member "
                                    f"rejected: {name!r}"
                                ]
                            )
                        parts = [
                            part
                            for part in pure.parts
                            if part not in ("", ".")
                        ]
                        if not parts:
                            raise PackageInvalid(
                                [f"empty archive member name: {name!r}"]
                            )
                        top = parts[0]
                        if not _ARCHIVE_ROOT_RE.fullmatch(top):
                            raise PackageInvalid(
                                [
                                    "archive member outside kb-<version> "
                                    f"root rejected: {name!r}"
                                ]
                            )
                        if top_name is None:
                            top_name = top
                        elif top != top_name:
                            raise PackageInvalid(
                                [
                                    "archive has multiple top-level "
                                    f"entries: {top_name!r}, {top!r}"
                                ]
                            )
                        if (
                            member.issym()
                            or member.islnk()
                            or member.ischr()
                            or member.isblk()
                            or member.isfifo()
                        ):
                            raise PackageInvalid(
                                [
                                    "link/device archive member rejected: "
                                    f"{name!r}"
                                ]
                            )
                        if not (member.isdir() or member.isreg()):
                            raise PackageInvalid(
                                [
                                    "unsupported archive member type: "
                                    f"{name!r}"
                                ]
                            )
                        target = incoming.joinpath(*parts)
                        if not target.resolve().is_relative_to(
                            incoming_resolved
                        ):
                            raise PackageInvalid(
                                [
                                    "archive member escapes destination: "
                                    f"{name!r}"
                                ]
                            )
                        if member.isdir():
                            if target.exists() and not target.is_dir():
                                raise PackageInvalid(
                                    [
                                        "archive directory conflicts with "
                                        f"file: {name!r}"
                                    ]
                                )
                            target.mkdir(parents=True, exist_ok=True)
                        else:
                            if len(parts) < 2:
                                raise PackageInvalid(
                                    [
                                        "archive file outside package root: "
                                        f"{name!r}"
                                    ]
                                )
                            if name in seen_files or target.exists():
                                raise PackageInvalid(
                                    [f"duplicate archive member: {name!r}"]
                                )
                            target.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            source = tar.extractfile(member)
                            if source is None:
                                raise PackageInvalid(
                                    [
                                        "cannot read archive member: "
                                        f"{name!r}"
                                    ]
                                )
                            written = 0
                            with open(target, "wb") as out_handle:
                                while True:
                                    block = source.read(_COPY_BUFFER)
                                    if not block:
                                        break
                                    written += len(block)
                                    out_handle.write(block)
                            if written != member.size:
                                raise PackageInvalid(
                                    [
                                        "truncated archive member: "
                                        f"{name!r}"
                                    ]
                                )
                            seen_files.add(name)
    except PackageInvalid:
        raise
    except (
        tarfile.TarError,
        zstandard.ZstdError,
        OSError,
        EOFError,
    ) as exc:
        raise PackageInvalid(
            [f"invalid archive: {type(exc).__name__}: {exc}"]
        ) from None
    if top_name is None:
        raise PackageInvalid(["archive is empty"])
    root = incoming / top_name
    if not root.is_dir():
        raise PackageInvalid(["archive has no package directory"])
    entries = list(incoming.iterdir())
    if len(entries) != 1 or entries[0].name != top_name:
        raise PackageInvalid(
            ["archive contains extra top-level entries"]
        )
    return root


def _tree_digest(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        for name in dirnames:
            if (base / name).is_symlink():
                raise PackageInvalid(
                    [f"symlink in package directory: {name}"]
                )
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise PackageInvalid(
                    [f"unsupported entry in package directory: {name}"]
                )
            relative = path.relative_to(root).as_posix()
            result[relative] = _sha256_file(path)
    return result


def install_package(
    tar_path: Path, sha256_path: Path, data_dir: Path
) -> Path:
    """Verify, safely extract, validate and install an archive."""

    tar_path = Path(tar_path)
    sha256_path = Path(sha256_path)
    data_dir = Path(data_dir)
    if not tar_path.is_file():
        raise PackageInvalid([f"archive not found: {tar_path}"])
    if not sha256_path.is_file():
        raise PackageInvalid([f"sha256 file not found: {sha256_path}"])
    try:
        tokens = sha256_path.read_text(encoding="utf-8").strip().split()
    except (OSError, UnicodeDecodeError) as exc:
        raise PackageInvalid(
            [f"cannot read sha256 file: {type(exc).__name__}"]
        ) from None
    if len(tokens) < 1 or not _SHA256_RE.fullmatch(tokens[0]):
        raise PackageInvalid(["malformed archive sha256 file"])
    if len(tokens) >= 2 and tokens[1].lstrip("*") != tar_path.name:
        raise PackageInvalid(
            [
                f"sha256 file names {tokens[1]!r}, expected "
                f"{tar_path.name!r}"
            ]
        )
    actual = _sha256_file(tar_path)
    if actual != tokens[0]:
        raise PackageInvalid(
            [
                "archive sha256 mismatch: expected "
                f"{tokens[0]}, got {actual}"
            ]
        )

    packages_dir = data_dir / "packages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    incoming = packages_dir / f".incoming-{secrets.token_hex(8)}"
    incoming.mkdir()
    try:
        try:
            root = _extract_archive(tar_path, incoming)
        except PackageInvalid:
            raise
        except Exception as exc:  # noqa: BLE001 - boundary
            raise PackageInvalid(
                [
                    "cannot extract archive: "
                    f"{type(exc).__name__}: {exc}"
                ]
            ) from None
        validate_package(root, full=True)
        manifest = load_manifest(root / "manifest.json")
        version = manifest.kb_version
        expected_root_name = f"kb-{version}"
        if (
            not _valid_version(version)
            or root.name != expected_root_name
        ):
            raise PackageInvalid(
                [
                    f"archive package directory {root.name!r} does not "
                    f"match manifest kb_version {version!r} "
                    f"(expected {expected_root_name!r})"
                ]
            )
        target = packages_dir / version
        if target.is_symlink():
            raise PackageInvalid(
                [
                    "existing target is a symlink and will not be "
                    f"overwritten: {target}"
                ]
            )
        if target.exists():
            if not target.is_dir():
                raise PackageInvalid(
                    [
                        "existing target is not a directory: "
                        f"{target}"
                    ]
                )
            try:
                validate_package(target, full=True)
            except PackageInvalid as exc:
                raise PackageInvalid(
                    [
                        "existing target package is invalid: "
                        + "; ".join(exc.errors)
                    ]
                ) from None
            if _tree_digest(root) != _tree_digest(target):
                raise PackageInvalid(
                    [
                        f"existing package {target.name!r} differs from "
                        "archive content; refusing to overwrite"
                    ]
                )
        else:
            root.rename(target)
        atomic_write_json(
            data_dir / "current.json",
            {
                "package": f"packages/{version}",
                "installed_at": _utc_now(),
            },
        )
        return target
    finally:
        shutil.rmtree(incoming, ignore_errors=True)


def activate_package(data_dir: Path, version: str) -> None:
    """Point ``current.json`` at an installed, lightly validated package."""

    data_dir = Path(data_dir)
    if not _valid_version(version):
        raise PackageInvalid(
            [f"invalid package version: {version!r}"]
        )
    packages_dir = data_dir / "packages"
    if version.startswith("kb-"):
        names = [version, version[len("kb-") :]]
    else:
        names = [version, f"kb-{version}"]
    candidate = None
    for name in names:
        if not name or not _valid_version(name):
            continue
        possible = packages_dir / name
        if possible.is_dir():
            candidate = possible
            break
    if candidate is None:
        raise PackageInvalid(
            [
                f"package {version!r} is not installed under "
                f"{packages_dir}"
            ]
        )
    resolved = candidate.resolve()
    packages_root = packages_dir.resolve()
    if (
        resolved == packages_root
        or not resolved.is_relative_to(packages_root)
        or not resolved.is_dir()
    ):
        raise PackageInvalid(
            [f"package path for {version!r} is invalid"]
        )
    validate_package(candidate, full=False)
    manifest = load_manifest(candidate / "manifest.json")
    if candidate.name not in {
        manifest.kb_version,
        f"kb-{manifest.kb_version}",
    }:
        raise PackageInvalid(
            [
                f"package directory {candidate.name!r} does not match "
                f"manifest kb_version {manifest.kb_version!r}"
            ]
        )
    atomic_write_json(
        data_dir / "current.json",
        {
            "package": f"packages/{candidate.name}",
            "installed_at": _utc_now(),
        },
    )


def active_package(data_dir: Path) -> Path:
    """Read ``current.json`` and return the active package directory."""

    data_dir = Path(data_dir)
    pointer_path = data_dir / "current.json"
    if not pointer_path.is_file():
        raise PackagePointerError(
            f"no active package pointer at {pointer_path}"
        )
    try:
        payload = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackagePointerError(
            f"invalid current.json pointer: {type(exc).__name__}"
        ) from None
    if not isinstance(payload, dict):
        raise PackagePointerError("current.json must be a JSON object")
    relative = payload.get("package")
    if not isinstance(relative, str) or not relative:
        raise PackagePointerError(
            "current.json 'package' must be a non-empty string"
        )
    if (
        "\\" in relative
        or ":" in relative
        or relative.startswith("/")
        or relative.startswith("~")
        or "\x00" in relative
    ):
        raise PackagePointerError(
            f"unsafe package pointer: {relative!r}"
        )
    raw_parts = relative.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise PackagePointerError(
            f"unsafe package pointer: {relative!r}"
        )
    pure = PurePosixPath(relative)
    if pure.is_absolute() or len(pure.parts) < 2 or pure.parts[0] != "packages":
        raise PackagePointerError(
            f"package pointer must stay under packages/: {relative!r}"
        )
    packages_root = (data_dir / "packages").resolve()
    target = data_dir.joinpath(*pure.parts)
    resolved = target.resolve()
    if resolved == packages_root or not resolved.is_relative_to(
        packages_root
    ):
        raise PackagePointerError(
            f"package pointer escapes packages directory: {relative!r}"
        )
    if not resolved.is_dir():
        raise PackagePointerError(
            f"active package directory is missing: {relative!r}"
        )
    return resolved
