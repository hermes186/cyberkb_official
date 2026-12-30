"""Tests for index package build, validation, archive, install and rollback."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import tarfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
import zstandard

from cyberkb import cli
from cyberkb.checkpoint import run_paths
from cyberkb.chunker import ChunkingConfig
from cyberkb.config import Settings
from cyberkb.ingest import IngestConfig, run_ingest
from cyberkb.manifest import load_manifest
from cyberkb.models import SourceFileRef, SourceSpec
from cyberkb.package import (
    PackageInvalid,
    PackagePointerError,
    ValidationReport,
    activate_package,
    active_package,
    atomic_write_json,
    build_package,
    create_archive,
    install_package,
    validate_package,
)
from cyberkb.siliconflow import EmbedResult, Usage
from cyberkb.sources import Registry

DIM = 1024
VECTOR_BYTES = DIM * 4
MODEL = "BAAI/bge-m3"
SHA_ALPHA = hashlib.sha256(b"alpha file contents").hexdigest()


def unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(DIM).astype(np.float32)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def make_registry(*, route: str = "curated") -> Registry:
    return Registry(
        [
            SourceSpec(
                source_id="alpha",
                match="alpha/*.jsonl",
                scope="file",
                format="jsonl-instruction",
                kind="qa",
                route=route,  # type: ignore[arg-type]
            )
        ]
    )


def chunk_row(
    parent_id: str,
    chunk_index: int,
    content: str,
    *,
    source_id: str = "alpha",
    kind: str = "qa",
    title: str = "Title",
    token_count: int | None = None,
    authority: float = 0.85,
    synthetic: bool = False,
    embed_model: str = MODEL,
) -> dict[str, Any]:
    tokens = token_count if token_count is not None else len(content.split())
    return {
        "parent_id": parent_id,
        "chunk_index": chunk_index,
        "content": content,
        "token_count": tokens,
        "title": title,
        "source_id": source_id,
        "kind": kind,
        "authority": authority,
        "synthetic": synthetic,
        "embed_model": embed_model,
        "embed_tokens": tokens,
    }


def parent_row(
    parent_id: str,
    content: str,
    *,
    source_id: str = "alpha",
    kind: str = "qa",
    title: str = "Title",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "parent_id": parent_id,
        "source_id": source_id,
        "kind": kind,
        "title": title,
        "metadata": metadata if metadata is not None else {"origin": parent_id},
        "content": content,
    }


def default_shards() -> list[tuple[list[dict], list[dict], np.ndarray]]:
    p1 = parent_row("alpha:p1", "Parent one full text", title="Alpha Heading")
    p2 = parent_row("alpha:p2", "Parent two full text", title="Beta Heading")
    p3 = parent_row("alpha:p3", "Orphan parent text", title="Orphan")
    shard0_chunks = [
        chunk_row(
            "alpha:p1", 0, "alpha needleone first body", title="Alpha Heading"
        ),
        chunk_row(
            "alpha:p1", 1, "alpha second body", title="Alpha Heading"
        ),
    ]
    shard0_parents = [p1]
    shard1_chunks = [
        chunk_row(
            "alpha:p2", 0, "beta unique_xyzzy body", title="Beta Heading"
        ),
        chunk_row(
            "alpha:p2", 1, "beta more body", title="Beta Heading"
        ),
    ]
    shard1_parents = [dict(p1), p2, p3]
    vectors0 = np.stack([unit_vector(1), unit_vector(2)])
    vectors1 = np.stack([unit_vector(3), unit_vector(4)])
    return [
        (shard0_chunks, shard0_parents, vectors0),
        (shard1_chunks, shard1_parents, vectors1),
    ]


def write_shards(
    run_dir: Path,
    shards: list[tuple[list[dict], list[dict], Any]],
) -> None:
    shards_dir = run_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    for seq, (chunks, parents, vectors) in enumerate(shards):
        base = f"{seq:05d}"
        (shards_dir / f"{base}.chunks.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in chunks),
            encoding="utf-8",
            newline="\n",
        )
        (shards_dir / f"{base}.parents.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in parents),
            encoding="utf-8",
            newline="\n",
        )
        if isinstance(vectors, (bytes, bytearray)):
            raw = bytes(vectors)
        else:
            array = np.asarray(vectors, dtype="<f4")
            raw = array.tobytes()
        (shards_dir / f"{base}.vectors.f32").write_bytes(raw)


def manifest_input_for(
    shards: list[tuple[list[dict], list[dict], Any]],
    *,
    completed: bool = True,
    partial_run: bool = False,
    source_sha256: str | None = SHA_ALPHA,
) -> dict[str, Any]:
    chunks = [row for shard in shards for row in shard[0]]
    parents: dict[str, dict] = {}
    for shard in shards:
        for row in shard[1]:
            parents.setdefault(row["parent_id"], row)
    referenced = {row["parent_id"] for row in chunks}
    kept_parents = {pid: row for pid, row in parents.items() if pid in referenced}
    tokens = sum(int(row["token_count"]) for row in chunks)
    records = 2
    quarantine = 1
    counts = {
        "files": 1,
        "sources": 1,
        "records": records,
        "parents": len(kept_parents),
        "chunks": len(chunks),
        "tokens": tokens,
        "quarantine": quarantine,
    }
    return {
        "schema": 1,
        "run_id": "fake-run",
        "completed": completed,
        "partial_run": partial_run,
        "config_fingerprint": "f" * 64,
        "snapshot": {
            "sha256": "e" * 64,
            "repo_id": "test/cyber-data",
            "listed_at": "2026-01-01T00:00:00Z",
            "files": [
                {
                    "source_id": "alpha",
                    "path": "alpha/data.jsonl",
                    "size": 100,
                    "xet_hash": "x" * 64,
                    "uploaded_at": None,
                    "sha256": source_sha256,
                }
            ],
        },
        "sources": [
            {
                "source_id": "alpha",
                "path": "alpha/data.jsonl",
                "size": 100,
                "xet_hash": "x" * 64,
                "uploaded_at": None,
                "sha256": source_sha256,
                "records": records,
                "chunks": len(chunks),
                "tokens": tokens,
                "quarantine": quarantine,
            }
        ],
        "counts": counts,
        "tokens_by_model": {MODEL: tokens},
        "cost_cny": 0.0,
        "models_used": {"embed": [MODEL], "rerank": []},
        "chunking": {
            "tokenizer": "BAAI/bge-m3",
            "target_tokens": 400,
            "min_tokens": 300,
            "max_tokens": 450,
            "overlap_ratio": 0.12,
        },
    }


def write_fake_run(
    run_dir: Path,
    *,
    shards: list[tuple[list[dict], list[dict], Any]] | None = None,
    manifest_input: dict[str, Any] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    shard_data = default_shards() if shards is None else shards
    write_shards(run_dir, shard_data)
    data = (
        manifest_input_for(shard_data)
        if manifest_input is None
        else manifest_input
    )
    (run_dir / "manifest_input.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return run_dir


def build_valid_package(
    tmp_path: Path,
    *,
    name: str = "pkg",
    version: str = "v1",
    registry: Registry | None = None,
    shards: list[tuple[list[dict], list[dict], Any]] | None = None,
    manifest_input: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    run_dir = write_fake_run(
        tmp_path / f"{name}-run", shards=shards, manifest_input=manifest_input
    )
    out_dir = tmp_path / f"{name}-out"
    pkg = build_package(
        run_dir, out_dir, version, registry or make_registry()
    )
    return pkg, out_dir


def resign_manifest(pkg: Path, mutate) -> None:
    path = pkg / "manifest.json"
    data = json.loads(path.read_text("utf-8"))
    mutate(data)
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (pkg / "manifest.sha256").write_text(
        f"{digest}  manifest.json\n", encoding="utf-8", newline="\n"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def make_tar_zst(
    out_tar: Path,
    members: list[tuple[tarfile.TarInfo, bytes | None]],
) -> tuple[Path, Path]:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for info, data in members:
            if data is not None:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.addfile(info)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tar, "wb") as handle:
        compressor = zstandard.ZstdCompressor(level=3)
        with compressor.stream_writer(handle) as writer:
            writer.write(buffer.getvalue())
    digest = sha256_file(out_tar)
    sha_path = out_tar.with_name(out_tar.name + ".sha256")
    sha_path.write_text(
        f"{digest}  {out_tar.name}\n", encoding="utf-8", newline="\n"
    )
    return out_tar, sha_path


def tar_info(name: str, *, kind: bytes = tarfile.REGTYPE) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.mtime = 0
    return info


# ---------------------------------------------------------------------------
# build_package
# ---------------------------------------------------------------------------


def test_build_package_schema_counts_fts_and_vectors(tmp_path: Path) -> None:
    shards = default_shards()
    pkg, out_dir = build_valid_package(tmp_path, shards=shards)

    assert pkg == out_dir / "kb-v1"
    assert pkg.is_dir()
    for name in (
        "manifest.json",
        "manifest.sha256",
        "chunks.sqlite",
        "vectors.f32",
    ):
        assert (pkg / name).is_file(), name
    assert [entry.name for entry in out_dir.iterdir()] == ["kb-v1"]

    # manifest.json / manifest.sha256
    manifest = load_manifest(pkg / "manifest.json")
    assert manifest.schema_version == 1
    assert manifest.kb_version == "v1"
    assert manifest.bucket.repo_id == "test/cyber-data"
    assert manifest.bucket.listed_at == "2026-01-01T00:00:00Z"
    assert manifest.embedding.provider == "siliconflow"
    assert manifest.embedding.dimensions == 1024
    assert manifest.embedding.normalization == "l2"
    assert manifest.chunking.tokenizer == "BAAI/bge-m3"
    assert manifest.chunking.target_tokens == 400
    assert manifest.chunking.overlap_ratio == 0.12
    assert len(manifest.files) == 1
    file_entry = manifest.files[0]
    assert file_entry.source_id == "alpha"
    assert file_entry.sha256 == SHA_ALPHA
    assert file_entry.chunks == 4
    assert file_entry.records == 2
    assert file_entry.quarantine == 1
    assert manifest.counts.files == 1
    assert manifest.counts.sources == 1
    assert manifest.counts.records == 2
    assert manifest.counts.parents == 2
    assert manifest.counts.chunks == 4
    expected_tokens = sum(
        row["token_count"] for shard in shards for row in shard[0]
    )
    assert manifest.counts.tokens == expected_tokens
    assert manifest.counts.quarantine == 1
    assert manifest.checksums == {
        "chunks.sqlite": sha256_file(pkg / "chunks.sqlite"),
        "vectors.f32": sha256_file(pkg / "vectors.f32"),
    }
    manifest_sha_line = (pkg / "manifest.sha256").read_text("utf-8").strip()
    manifest_digest = sha256_file(pkg / "manifest.json")
    assert manifest_sha_line == f"{manifest_digest}  manifest.json"

    # vectors.f32 is the exact concatenation of shard vectors in id order.
    expected_vectors = b"".join(
        np.asarray(shard[2], dtype="<f4").tobytes() for shard in shards
    )
    raw_vectors = (pkg / "vectors.f32").read_bytes()
    assert len(raw_vectors) == 4 * VECTOR_BYTES
    assert raw_vectors == expected_vectors

    # SQLite schema, meta, sources, parents, chunks and indexes.
    connection = sqlite3.connect(pkg / "chunks.sqlite")
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            )
        }
        assert {"meta", "sources", "parents", "chunks", "chunks_fts"} <= tables
        meta = dict(connection.execute("SELECT key, value FROM meta"))
        assert meta["schema_version"] == "1"
        assert meta["kb_version"] == "v1"
        embedding_meta = json.loads(meta["embedding_json"])
        assert embedding_meta["provider"] == "siliconflow"
        assert embedding_meta["dimensions"] == 1024
        assert embedding_meta["normalization"] == "l2"
        chunking_meta = json.loads(meta["chunking_json"])
        assert chunking_meta["tokenizer"] == "BAAI/bge-m3"
        assert chunking_meta["target_tokens"] == 400

        sources_rows = connection.execute(
            "SELECT source_id, path, route, authority, synthetic, kind, "
            "xet_hash, file_sha256, records, chunks, tokens FROM sources"
        ).fetchall()
        assert sources_rows == [
            (
                "alpha",
                "alpha/data.jsonl",
                "curated",
                pytest.approx(0.85),
                0,
                "qa",
                "x" * 64,
                SHA_ALPHA,
                2,
                4,
                expected_tokens,
            )
        ]

        parents_rows = connection.execute(
            "SELECT parent_id, source_id, kind, title, metadata, content, "
            "n_chunks FROM parents ORDER BY parent_id"
        ).fetchall()
        assert [row[0] for row in parents_rows] == ["alpha:p1", "alpha:p2"]
        parent_map = {row[0]: row for row in parents_rows}
        assert parent_map["alpha:p1"][6] == 2
        assert parent_map["alpha:p2"][6] == 2
        assert parent_map["alpha:p1"][5] == "Parent one full text"
        assert json.loads(parent_map["alpha:p1"][4]) == {"origin": "alpha:p1"}

        chunk_rows_db = connection.execute(
            "SELECT id, parent_id, source_id, kind, title, content, "
            "token_count, chunk_index, authority, synthetic FROM chunks "
            "ORDER BY id"
        ).fetchall()
        assert [row[0] for row in chunk_rows_db] == [0, 1, 2, 3]
        assert [row[1] for row in chunk_rows_db] == [
            "alpha:p1",
            "alpha:p1",
            "alpha:p2",
            "alpha:p2",
        ]
        assert [row[7] for row in chunk_rows_db] == [0, 1, 0, 1]
        assert [row[5] for row in chunk_rows_db] == [
            "alpha needleone first body",
            "alpha second body",
            "beta unique_xyzzy body",
            "beta more body",
        ]
        assert all(row[8] == pytest.approx(0.85) for row in chunk_rows_db)
        assert all(row[9] == 0 for row in chunk_rows_db)

        index_rows = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='index' "
            "AND tbl_name='chunks'"
        ).fetchall()
        index_sql = " ".join((sql or "").lower() for _name, sql in index_rows)
        assert "parent_id" in index_sql and "chunk_index" in index_sql
        assert "source_id" in index_sql and "kind" in index_sql
        # Explicit named indexes exist as well.
        index_names = {name for name, _sql in index_rows}
        assert len(index_names) >= 2

        fts_sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='chunks_fts'"
        ).fetchone()[0]
        assert "content='chunks'" in fts_sql.replace('"', "'")
        assert "content_rowid='id'" in fts_sql.replace('"', "'")
        assert connection.execute(
            "SELECT COUNT(*) FROM chunks_fts"
        ).fetchone()[0] == 4

        title_hits = connection.execute(
            "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id = "
            "chunks_fts.rowid WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts)",
            ("Alpha",),
        ).fetchall()
        assert sorted(row[0] for row in title_hits) == [0, 1]
        content_hits = connection.execute(
            "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id = "
            "chunks_fts.rowid WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts)",
            ("unique_xyzzy",),
        ).fetchall()
        assert [row[0] for row in content_hits] == [2]
        ranked = connection.execute(
            "SELECT chunks_fts.rowid, bm25(chunks_fts) FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts)",
            ("body",),
        ).fetchall()
        assert len(ranked) == 4
        assert all(score < 0 for _rowid, score in ranked)
    finally:
        connection.close()

    report = validate_package(pkg, full=True)
    assert isinstance(report, ValidationReport)
    assert report.chunks == 4
    assert report.parents == 2
    assert report.sources == 1
    assert report.kb_version == "v1"
    assert report.full is True


def test_build_package_rejects_partial_or_drift_manifest_input(
    tmp_path: Path,
) -> None:
    shards = default_shards()
    base = manifest_input_for(shards)
    cases: list[tuple[str, dict[str, Any]]] = []

    data = json.loads(json.dumps(base))
    data["completed"] = False
    data["partial_run"] = True
    cases.append(("partial", data))

    data = json.loads(json.dumps(base))
    data["sources"][0]["sha256"] = None
    cases.append(("null-sha", data))

    data = json.loads(json.dumps(base))
    data["sources"][0]["sha256"] = "not-a-sha"
    cases.append(("bad-sha", data))

    data = json.loads(json.dumps(base))
    data["counts"]["chunks"] += 1
    cases.append(("counts-chunks", data))

    data = json.loads(json.dumps(base))
    data["counts"]["tokens"] += 5
    cases.append(("counts-tokens", data))

    data = json.loads(json.dumps(base))
    data["counts"]["quarantine"] += 1
    cases.append(("counts-quarantine", data))

    data = json.loads(json.dumps(base))
    data["counts"]["parents"] += 1
    cases.append(("counts-parents", data))

    for label, payload in cases:
        case_dir = tmp_path / f"case-{label}"
        run_dir = write_fake_run(
            case_dir / "run", shards=shards, manifest_input=payload
        )
        out_dir = case_dir / "out"
        with pytest.raises(PackageInvalid) as excinfo:
            build_package(run_dir, out_dir, "v1", make_registry())
        assert excinfo.value.errors, label
        assert not (out_dir / "kb-v1").exists(), label
        assert not out_dir.exists(), label


def test_build_package_rejects_inconsistent_shards(tmp_path: Path) -> None:
    # Non-contiguous shard numbering (0 and 2).
    shards = default_shards()
    run_dir = write_fake_run(tmp_path / "gap-run", shards=shards)
    shard_dir = run_dir / "shards"
    for suffix in ("chunks.jsonl", "parents.jsonl", "vectors.f32"):
        os.replace(
            shard_dir / f"00001.{suffix}", shard_dir / f"00002.{suffix}"
        )
    with pytest.raises(PackageInvalid):
        build_package(run_dir, tmp_path / "gap-out", "v1", make_registry())
    assert not (tmp_path / "gap-out" / "kb-v1").exists()

    # Truncated vectors for shard 1.
    bad_shards = default_shards()
    chunks1, parents1, vectors1 = bad_shards[1]
    bad_shards[1] = (
        chunks1,
        parents1,
        np.asarray(vectors1, dtype="<f4").tobytes()[:-4],
    )
    run_bad = write_fake_run(tmp_path / "vec-run", shards=bad_shards)
    with pytest.raises(PackageInvalid) as excinfo:
        build_package(
            run_bad, tmp_path / "vec-out", "v1", make_registry()
        )
    assert any("vector" in error.lower() for error in excinfo.value.errors)
    assert not (tmp_path / "vec-out" / "kb-v1").exists()

    # Unknown source (no registry rule).
    run_unknown = write_fake_run(tmp_path / "unknown-run")
    empty_registry = Registry([])
    with pytest.raises(PackageInvalid) as excinfo:
        build_package(
            run_unknown,
            tmp_path / "unknown-out",
            "v1",
            empty_registry,
        )
    assert any("registry" in error.lower() for error in excinfo.value.errors)


# ---------------------------------------------------------------------------
# validate_package
# ---------------------------------------------------------------------------


def test_validate_detects_corrupt_manifest_checksum(tmp_path: Path) -> None:
    pkg, _out = build_valid_package(tmp_path)

    # Manifest modified without updating manifest.sha256.
    bad_manifest = tmp_path / "bad-manifest"
    shutil.copytree(pkg, bad_manifest)
    data = json.loads((bad_manifest / "manifest.json").read_text("utf-8"))
    data["kb_version"] = "tampered"
    (bad_manifest / "manifest.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(bad_manifest, full=False)
    assert any(
        "manifest.sha256" in error for error in excinfo.value.errors
    )

    # Malformed manifest.sha256.
    bad_sha = tmp_path / "bad-sha-file"
    shutil.copytree(pkg, bad_sha)
    (bad_sha / "manifest.sha256").write_text(
        "not-a-digest\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(PackageInvalid):
        validate_package(bad_sha, full=False)

    # checksums entry mismatches vectors.f32 content (resigned manifest).
    bad_checksum = tmp_path / "bad-checksum"
    shutil.copytree(pkg, bad_checksum)
    vectors_path = bad_checksum / "vectors.f32"
    vectors = np.frombuffer(vectors_path.read_bytes(), dtype="<f4").copy()
    # Rotate vectors between two chunks: size and norms stay valid.
    rotated = np.concatenate(
        [vectors[VECTOR_BYTES // 4 : 2 * VECTOR_BYTES // 4], vectors[: VECTOR_BYTES // 4], vectors[2 * VECTOR_BYTES // 4 :]]
    )
    vectors_path.write_bytes(rotated.astype("<f4").tobytes())
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(bad_checksum, full=True)
    assert any(
        "vectors.f32" in error for error in excinfo.value.errors
    )
    # Without full hashing the swapped-but-valid vectors pass.
    validate_package(bad_checksum, full=False)

    # Missing required checksum entry.
    missing_checksum = tmp_path / "missing-checksum"
    shutil.copytree(pkg, missing_checksum)
    resign_manifest(
        missing_checksum,
        lambda payload: payload["checksums"].pop("vectors.f32"),
    )
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(missing_checksum, full=False)
    assert any(
        "vectors.f32" in error for error in excinfo.value.errors
    )


def test_validate_detects_truncated_vectors_or_wrong_chunk_count(
    tmp_path: Path,
) -> None:
    pkg, _out = build_valid_package(tmp_path)

    truncated = tmp_path / "truncated"
    shutil.copytree(pkg, truncated)
    vectors_path = truncated / "vectors.f32"
    raw = vectors_path.read_bytes()
    vectors_path.write_bytes(raw[:-4])
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(truncated, full=False)
    assert any(
        "vectors.f32" in error and "size" in error.lower()
        for error in excinfo.value.errors
    )

    wrong_count = tmp_path / "wrong-count"
    shutil.copytree(pkg, wrong_count)
    resign_manifest(
        wrong_count,
        lambda payload: payload["counts"].update(chunks=5),
    )
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(wrong_count, full=False)
    errors = "\n".join(excinfo.value.errors)
    assert "chunks" in errors
    assert "vectors.f32" in errors

    # SQLite chunks table row count differs from manifest even when
    # checksums/sha are re-signed (delete a chunk row).
    deleted_row = tmp_path / "deleted-row"
    shutil.copytree(pkg, deleted_row)
    connection = sqlite3.connect(deleted_row / "chunks.sqlite")
    try:
        connection.execute("DELETE FROM chunks WHERE id = 3")
        connection.commit()
    finally:
        connection.close()
    # Re-sign manifest checksum for the modified sqlite file.
    new_sqlite_sha = sha256_file(deleted_row / "chunks.sqlite")
    resign_manifest(
        deleted_row,
        lambda payload: payload["checksums"].update(
            {"chunks.sqlite": new_sqlite_sha}
        ),
    )
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(deleted_row, full=True)
    errors = "\n".join(excinfo.value.errors)
    assert "chunks" in errors


def test_validate_detects_corrupt_sqlite_and_bad_vector_norm(
    tmp_path: Path,
) -> None:
    pkg, _out = build_valid_package(tmp_path)

    corrupt_db = tmp_path / "corrupt-db"
    shutil.copytree(pkg, corrupt_db)
    (corrupt_db / "chunks.sqlite").write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(corrupt_db, full=False)
    assert any(
        "sqlite" in error.lower() for error in excinfo.value.errors
    )

    bad_norm = tmp_path / "bad-norm"
    shutil.copytree(pkg, bad_norm)
    vectors_path = bad_norm / "vectors.f32"
    array = np.frombuffer(vectors_path.read_bytes(), dtype="<f4").copy()
    array[:DIM] = array[:DIM] * 2.0  # norm 2, first sample
    vectors_path.write_bytes(array.tobytes())
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(bad_norm, full=False)
    assert any(
        "norm" in error.lower() for error in excinfo.value.errors
    )

    nan_vectors = tmp_path / "nan-vectors"
    shutil.copytree(pkg, nan_vectors)
    vectors_path = nan_vectors / "vectors.f32"
    array = np.frombuffer(vectors_path.read_bytes(), dtype="<f4").copy()
    array[-DIM] = np.nan  # last sample
    vectors_path.write_bytes(array.tobytes())
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(nan_vectors, full=False)
    errors = "\n".join(excinfo.value.errors).lower()
    assert "finite" in errors or "nan" in errors

    missing_file = tmp_path / "missing-file"
    shutil.copytree(pkg, missing_file)
    (missing_file / "vectors.f32").unlink()
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(missing_file, full=False)
    assert any(
        "vectors.f32" in error for error in excinfo.value.errors
    )


def test_validate_rejects_768_dim_or_non_l2_manifest(tmp_path: Path) -> None:
    pkg, _out = build_valid_package(tmp_path)

    for label, field, value in [
        ("dim", "dimensions", 768),
        ("norm", "normalization", "none"),
        ("provider", "provider", "openai"),
    ]:
        case = tmp_path / f"embed-{label}"
        shutil.copytree(pkg, case)
        resign_manifest(
            case,
            lambda payload, f=field, v=value: payload["embedding"].update(
                {f: v}
            ),
        )
        with pytest.raises(PackageInvalid) as excinfo:
            validate_package(case, full=False)
        assert excinfo.value.errors


# ---------------------------------------------------------------------------
# create_archive
# ---------------------------------------------------------------------------


def test_archive_is_deterministic_and_has_sha256(tmp_path: Path) -> None:
    pkg, _out = build_valid_package(tmp_path)
    archive_dir = tmp_path / "archives"
    out_tar = archive_dir / "kb-v1.tar.zst"

    result = create_archive(pkg, out_tar, level=3)
    assert result == out_tar
    assert out_tar.is_file()
    sha_path = archive_dir / "kb-v1.tar.zst.sha256"
    assert sha_path.is_file()
    digest = sha256_file(out_tar)
    assert sha_path.read_text("utf-8") == f"{digest}  kb-v1.tar.zst\n"

    # Second build into the same path and a second path yield identical bytes.
    first_bytes = out_tar.read_bytes()
    create_archive(pkg, out_tar, level=3)
    assert sha256_file(out_tar) == digest
    other_tar = archive_dir / "kb-v1-copy.tar.zst"
    create_archive(pkg, other_tar, level=3)
    assert other_tar.read_bytes() == first_bytes
    assert (
        archive_dir / "kb-v1-copy.tar.zst.sha256"
    ).read_text("utf-8") == f"{digest}  kb-v1-copy.tar.zst\n"

    # Inspect tar members.
    with open(out_tar, "rb") as handle:
        reader = zstandard.ZstdDecompressor().stream_reader(handle)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            members = list(tar)
    names = [member.name for member in members]
    assert names == sorted(names)
    assert all(name == "kb-v1" or name.startswith("kb-v1/") for name in names)
    file_names = {
        member.name for member in members if member.isfile()
    }
    assert file_names == {
        "kb-v1/manifest.json",
        "kb-v1/manifest.sha256",
        "kb-v1/chunks.sqlite",
        "kb-v1/vectors.f32",
    }
    for member in members:
        assert member.mtime == 0
        assert member.uid == 0
        assert member.gid == 0
        assert member.uname == ""
        assert member.gname == ""
        assert not (member.issym() or member.islnk())


# ---------------------------------------------------------------------------
# install / activate / rollback
# ---------------------------------------------------------------------------


def archive_for(
    tmp_path: Path, version: str, *, name: str | None = None
) -> tuple[Path, Path]:
    pkg, _out = build_valid_package(
        tmp_path, name=name or f"pkg-{version}", version=version
    )
    archive_dir = tmp_path / f"archives-{name or version}"
    tar_path = archive_dir / f"kb-{version}.tar.zst"
    create_archive(pkg, tar_path, level=3)
    sha_path = archive_dir / f"kb-{version}.tar.zst.sha256"
    return tar_path, sha_path


def test_install_verify_and_activate_rollback(tmp_path: Path) -> None:
    tar1, sha1 = archive_for(tmp_path, "v1")
    tar2, sha2 = archive_for(tmp_path, "v2")
    data_dir = tmp_path / "data"

    installed1 = install_package(tar1, sha1, data_dir)
    assert installed1 == data_dir / "packages" / "v1"
    assert installed1.is_dir()
    assert validate_package(installed1, full=True).kb_version == "v1"
    pointer = json.loads((data_dir / "current.json").read_text("utf-8"))
    assert pointer["package"] == "packages/v1"
    assert pointer["installed_at"].endswith("Z")
    assert active_package(data_dir) == installed1.resolve()
    assert not list((data_dir / "packages").glob(".incoming-*"))

    installed2 = install_package(tar2, sha2, data_dir)
    assert installed2 == data_dir / "packages" / "v2"
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v2"
    assert active_package(data_dir) == installed2.resolve()
    assert validate_package(installed2, full=True).kb_version == "v2"

    # Roll back to v1 using the installed short version.
    activate_package(data_dir, "v1")
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v1"
    assert active_package(data_dir) == installed1.resolve()
    # The kb-<version> alias also resolves an installed short directory.
    activate_package(data_dir, "kb-v2")
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v2"
    assert active_package(data_dir) == installed2.resolve()

    # Re-installing the same version with identical content is a no-op
    # success and does not overwrite or change the pointer.
    before_manifest = (installed1 / "manifest.json").read_bytes()
    activate_package(data_dir, "v1")
    reinstall = install_package(tar1, sha1, data_dir)
    assert reinstall == installed1
    assert (installed1 / "manifest.json").read_bytes() == before_manifest
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v1"
    assert not list((data_dir / "packages").glob(".incoming-*"))

    # Same version with different content must not silently overwrite.
    other_shards = default_shards()
    other_shards[0][0][0]["content"] = "changed content for v1"
    other_pkg, _ = build_valid_package(
        tmp_path, name="pkg-v1-other", version="v1", shards=other_shards
    )
    other_tar = tmp_path / "other-archives" / "kb-v1.tar.zst"
    create_archive(other_pkg, other_tar)
    other_sha = tmp_path / "other-archives" / "kb-v1.tar.zst.sha256"
    with pytest.raises(PackageInvalid):
        install_package(other_tar, other_sha, data_dir)
    assert (installed1 / "manifest.json").read_bytes() == before_manifest
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v1"
    assert not list((data_dir / "packages").glob(".incoming-*"))


def test_install_failure_keeps_current_pointer(tmp_path: Path) -> None:
    tar1, sha1 = archive_for(tmp_path, "v1")
    data_dir = tmp_path / "data"
    install_package(tar1, sha1, data_dir)
    pointer_before = (data_dir / "current.json").read_bytes()

    def assert_unchanged() -> None:
        assert (data_dir / "current.json").read_bytes() == pointer_before
        assert not list((data_dir / "packages").glob(".incoming-*"))

    # Bad archive sha256 (tampered archive bytes).
    bad_tar = tmp_path / "bad" / "kb-v2.tar.zst"
    bad_tar.parent.mkdir(parents=True)
    bad_tar.write_bytes(tar1.read_bytes() + b"tamper")
    bad_sha = tmp_path / "bad" / "kb-v2.tar.zst.sha256"
    bad_sha.write_text(
        f"{sha256_file(tar1)}  kb-v2.tar.zst\n", encoding="utf-8"
    )
    with pytest.raises(PackageInvalid):
        install_package(bad_tar, bad_sha, data_dir)
    assert_unchanged()

    # Path traversal member.
    traversal_tar, traversal_sha = make_tar_zst(
        tmp_path / "bad" / "traversal.tar.zst",
        [
            (
                tar_info("kb-evil"),
                None,
            ),
            (
                tar_info("kb-evil/../../escape.txt"),
                b"escaped",
            ),
        ],
    )
    with pytest.raises(PackageInvalid):
        install_package(traversal_tar, traversal_sha, data_dir)
    assert_unchanged()
    assert not (tmp_path / "escape.txt").exists()

    # Absolute path member.
    absolute_tar, absolute_sha = make_tar_zst(
        tmp_path / "bad" / "absolute.tar.zst",
        [
            (tar_info("kb-evil"), None),
            (tar_info("/abs-escape.txt"), b"escaped"),
        ],
    )
    with pytest.raises(PackageInvalid):
        install_package(absolute_tar, absolute_sha, data_dir)
    assert_unchanged()
    assert not Path("/abs-escape.txt").exists()

    # Symlink member.
    link_info = tar_info("kb-evil/link", kind=tarfile.SYMTYPE)
    link_info.linkname = "manifest.json"
    symlink_tar, symlink_sha = make_tar_zst(
        tmp_path / "bad" / "symlink.tar.zst",
        [
            (tar_info("kb-evil"), None),
            (link_info, None),
        ],
    )
    with pytest.raises(PackageInvalid):
        install_package(symlink_tar, symlink_sha, data_dir)
    assert_unchanged()

    # Structurally valid archive whose package is corrupt.
    pkg, _ = build_valid_package(tmp_path, name="corrupt", version="v3")
    (pkg / "chunks.sqlite").write_bytes(b"corrupt sqlite bytes" * 10)
    corrupt_tar = tmp_path / "bad" / "corrupt.tar.zst"
    create_archive(pkg, corrupt_tar)
    corrupt_sha = tmp_path / "bad" / "corrupt.tar.zst.sha256"
    with pytest.raises(PackageInvalid):
        install_package(corrupt_tar, corrupt_sha, data_dir)
    assert_unchanged()
    assert not (data_dir / "packages" / "v3").exists()

    # Fresh data dir: failures leave no current.json behind either.
    fresh = tmp_path / "fresh"
    with pytest.raises(PackageInvalid):
        install_package(corrupt_tar, corrupt_sha, fresh)
    assert not (fresh / "current.json").exists()
    assert not list((fresh / "packages").glob(".incoming-*"))


def test_active_package_rejects_escape_pointer(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    packages = data_dir / "packages"
    valid = packages / "kb-v1"
    valid.mkdir(parents=True)
    (data_dir / "current.json").write_text(
        json.dumps({"package": "packages/kb-v1"}), encoding="utf-8"
    )
    assert active_package(data_dir) == valid.resolve()

    bad_pointers = [
        "../outside",
        "packages/../outside",
        "packages/../../outside",
        "packages/kb-v1/../../outside",
        str(tmp_path / "outside"),
        "C:/Windows",
        "packages\\kb-v1",
        "packages/",
        "other/kb-v1",
        "",
    ]
    for pointer in bad_pointers:
        (data_dir / "current.json").write_text(
            json.dumps({"package": pointer}), encoding="utf-8"
        )
        with pytest.raises((PackagePointerError, ValueError)):
            active_package(data_dir)

    # Missing target directory.
    (data_dir / "current.json").write_text(
        json.dumps({"package": "packages/kb-missing"}), encoding="utf-8"
    )
    with pytest.raises((PackagePointerError, ValueError)):
        active_package(data_dir)

    # Malformed JSON / wrong shape / missing pointer.
    (data_dir / "current.json").write_text("{not json", encoding="utf-8")
    with pytest.raises((PackagePointerError, ValueError)):
        active_package(data_dir)
    (data_dir / "current.json").write_text(
        json.dumps({"package": 123}), encoding="utf-8"
    )
    with pytest.raises((PackagePointerError, ValueError)):
        active_package(data_dir)
    (data_dir / "current.json").unlink()
    with pytest.raises((PackagePointerError, ValueError)):
        active_package(data_dir)

    # activate_package rejects traversal-style version strings and
    # packages that fail validation.
    with pytest.raises(PackageInvalid):
        activate_package(data_dir, "../kb-v1")
    with pytest.raises(PackageInvalid):
        activate_package(data_dir, "kb-v1/../kb-v1")
    with pytest.raises(PackageInvalid):
        activate_package(data_dir, "kb-v1")  # empty dir fails validation


def build_fts_edge_case_package(tmp_path: Path) -> Path:
    parent = parent_row("alpha:p1", "Parent full text", title="API接口")
    titles = [
        "API接口",
        "Café guide",
        "AND gate",
        "OR",
        "NOT",
        "NEAR",
        "--- ___foo_bar baz-qux",
        "___",
    ]
    contents = [
        "接口文档 body alpha",
        "guide body beta",
        "logic body gamma",
        "either body delta",
        "negation body epsilon",
        "proximity body zeta",
        "punctuation body eta",
        "under_score token theta",
    ]
    chunks = [
        chunk_row("alpha:p1", index, content, title=title)
        for index, (title, content) in enumerate(zip(titles, contents))
    ]
    vectors = np.stack([unit_vector(100 + index) for index in range(8)])
    pkg, _out = build_valid_package(
        tmp_path,
        name="fts-edge",
        version="v1",
        shards=[(chunks, [parent], vectors)],
    )
    return pkg


def test_validate_fts_probe_handles_mixed_script_diacritics_operators_and_punctuation(
    tmp_path: Path,
) -> None:
    pkg = build_fts_edge_case_package(tmp_path)
    report = validate_package(pkg, full=True)
    assert report.chunks == 8
    assert report.parents == 1

    # Tampering with the FTS index for a sampled mixed-script chunk must
    # still be detected by the read-only probe.
    tampered = tmp_path / "fts-tampered"
    shutil.copytree(pkg, tampered)
    connection = sqlite3.connect(tampered / "chunks.sqlite")
    try:
        row = connection.execute(
            "SELECT id, title, content FROM chunks WHERE id = 0"
        ).fetchone()
        connection.execute(
            "INSERT INTO chunks_fts(chunks_fts, rowid, title, content) "
            "VALUES('delete', ?, ?, ?)",
            row,
        )
        connection.commit()
    finally:
        connection.close()
    new_sqlite_sha = sha256_file(tampered / "chunks.sqlite")
    resign_manifest(
        tampered,
        lambda payload: payload["checksums"].update(
            {"chunks.sqlite": new_sqlite_sha}
        ),
    )
    with pytest.raises(PackageInvalid) as excinfo:
        validate_package(tampered, full=True)
    errors = "\n".join(excinfo.value.errors)
    assert "chunks_fts index missing sampled chunk ids" in errors
    assert "[0]" in errors


def test_validate_samples_chunks_without_scanning_full_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg, _out = build_valid_package(tmp_path)
    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    validate_package(pkg, full=True)

    assert any("SELECT id FROM chunks ORDER BY id" in s for s in statements)
    # The FTS probe samples ids with bounded LIMIT/OFFSET queries instead of
    # materializing every chunk id in Python.
    id_selects = [
        statement
        for statement in statements
        if "SELECT id FROM chunks ORDER BY id" in statement
    ]
    assert id_selects
    assert all("LIMIT 1 OFFSET" in statement for statement in id_selects)
    content_selects = [
        statement
        for statement in statements
        if "FROM chunks" in statement and "content" in statement.lower()
    ]
    assert content_selects
    for statement in content_selects:
        assert "WHERE id IN" in statement
        assert "title, content" in statement
    assert not any(
        "FROM chunks ORDER BY id" in statement
        and "content" in statement.lower()
        for statement in statements
    )


def snapshot_tree(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            result[relative] = "dir"
        else:
            result[relative] = sha256_file(path)
    return result


def set_tree_readonly(root: Path, readonly: bool) -> None:
    directories = [path for path in root.rglob("*") if path.is_dir()]
    directories.append(root)
    files = [path for path in root.rglob("*") if path.is_file()]
    if readonly:
        for path in files:
            os.chmod(path, 0o444)
        for path in directories:
            os.chmod(path, 0o555)
    else:
        for path in directories:
            os.chmod(path, 0o755)
        for path in files:
            os.chmod(path, 0o666)


def test_validate_is_read_only_and_handles_read_only_package(
    tmp_path: Path,
) -> None:
    pkg, _out = build_valid_package(tmp_path, name="ro", version="v1")
    before = snapshot_tree(pkg)

    report = validate_package(pkg, full=True)
    assert report.kb_version == "v1"
    assert report.chunks == 4
    assert snapshot_tree(pkg) == before
    assert not any(
        entry.name.endswith(("-journal", "-wal", "-shm"))
        for entry in pkg.iterdir()
    )

    # A fully read-only package directory must validate without writes.
    set_tree_readonly(pkg, True)
    try:
        assert validate_package(pkg, full=True).kb_version == "v1"
        assert snapshot_tree(pkg) == before
    finally:
        set_tree_readonly(pkg, False)

    # Installed packages under packages/<version> are also read-only safe.
    tar_path = tmp_path / "dist" / "kb-v1.tar.zst"
    create_archive(pkg, tar_path)
    sha_path = tmp_path / "dist" / "kb-v1.tar.zst.sha256"
    data_dir = tmp_path / "data"
    installed = install_package(tar_path, sha_path, data_dir)
    assert installed == data_dir / "packages" / "v1"
    set_tree_readonly(installed, True)
    try:
        assert validate_package(installed, full=True).kb_version == "v1"
        activate_package(data_dir, "v1")
        assert active_package(data_dir) == installed.resolve()
        # Re-installing the same archive validates the existing read-only
        # target and succeeds without touching it.
        assert install_package(tar_path, sha_path, data_dir) == installed
        assert json.loads(
            (data_dir / "current.json").read_text("utf-8")
        )["package"] == "packages/v1"
    finally:
        set_tree_readonly(installed, False)


def test_validate_detects_empty_meta_table(tmp_path: Path) -> None:
    cases = [
        ("empty", "DELETE FROM meta"),
        ("missing-key", "DELETE FROM meta WHERE key = 'kb_version'"),
    ]
    for label, statement in cases:
        pkg, _out = build_valid_package(
            tmp_path, name=f"meta-{label}", version="v1"
        )
        connection = sqlite3.connect(pkg / "chunks.sqlite")
        try:
            connection.execute(statement)
            connection.commit()
        finally:
            connection.close()
        new_sqlite_sha = sha256_file(pkg / "chunks.sqlite")
        resign_manifest(
            pkg,
            lambda payload, digest=new_sqlite_sha: payload["checksums"].update(
                {"chunks.sqlite": digest}
            ),
        )
        with pytest.raises(PackageInvalid) as excinfo:
            validate_package(pkg, full=True)
        errors = "\n".join(excinfo.value.errors)
        assert "sqlite meta missing key" in errors, label


def test_install_rejects_symlinked_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg, _out = build_valid_package(tmp_path, name="sym", version="v1")
    tar_path = tmp_path / "dist" / "kb-v1.tar.zst"
    create_archive(pkg, tar_path)
    sha_path = tmp_path / "dist" / "kb-v1.tar.zst.sha256"
    data_dir = tmp_path / "data"
    packages = data_dir / "packages"
    packages.mkdir(parents=True)
    target = packages / "v1"
    shutil.copytree(pkg, target)

    real_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == target:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(PackageInvalid) as excinfo:
        install_package(tar_path, sha_path, data_dir)
    assert any(
        "symlink" in error.lower() for error in excinfo.value.errors
    )
    assert not (data_dir / "current.json").exists()
    assert not list(packages.glob(".incoming-*"))


def test_install_rejects_directory_name_manifest_version_mismatch(
    tmp_path: Path,
) -> None:
    pkg, _out = build_valid_package(tmp_path, name="mismatch", version="v1")
    renamed = tmp_path / "mismatch-out" / "kb-v2"
    pkg.rename(renamed)
    tar_path = tmp_path / "dist" / "kb-v2.tar.zst"
    create_archive(renamed, tar_path)
    sha_path = tmp_path / "dist" / "kb-v2.tar.zst.sha256"
    data_dir = tmp_path / "data"
    with pytest.raises(PackageInvalid) as excinfo:
        install_package(tar_path, sha_path, data_dir)
    errors = "\n".join(excinfo.value.errors)
    assert "kb-v2" in errors and "v1" in errors
    assert not (data_dir / "current.json").exists()
    assert not (data_dir / "packages" / "v1").exists()
    assert not (data_dir / "packages" / "v2").exists()
    assert not list((data_dir / "packages").glob(".incoming-*"))

    # Activating a directory whose name does not match its manifest
    # kb_version is rejected as well.
    shutil.copytree(renamed, data_dir / "packages" / "v2")
    with pytest.raises(PackageInvalid) as excinfo:
        activate_package(data_dir, "v2")
    errors = "\n".join(excinfo.value.errors)
    assert "kb_version" in errors
    assert not (data_dir / "current.json").exists()


def test_atomic_write_json_replaces_and_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "current.json"
    atomic_write_json(target, {"package": "packages/kb-v1", "n": 1})
    atomic_write_json(target, {"package": "packages/kb-v2", "n": 2})
    assert json.loads(target.read_text("utf-8")) == {
        "package": "packages/kb-v2",
        "n": 2,
    }
    assert [entry.name for entry in tmp_path.iterdir()] == ["current.json"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_pack_validate_install_and_activate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = write_fake_run(tmp_path / "run")
    out_dir = tmp_path / "out"
    sources_toml = tmp_path / "sources.toml"
    sources_toml.write_text(
        "\n".join(
            [
                "[[rules]]",
                'source_id = "alpha"',
                'match = "alpha/*.jsonl"',
                "scope = \"file\"",
                'format = "jsonl-instruction"',
                'kind = "qa"',
                'route = "curated"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    assert (
        cli.main(
            [
                "pack",
                "--run-dir",
                str(run_dir),
                "--out-dir",
                str(out_dir),
                "--version",
                "v1",
                "--sources",
                str(sources_toml),
            ]
        )
        == 0
    )
    pkg = out_dir / "kb-v1"
    assert pkg.is_dir()
    assert "kb-v1" in capsys.readouterr().out

    assert cli.main(["validate", "--package", str(pkg)]) == 0
    assert "ok" in capsys.readouterr().out.lower()
    assert cli.main(["validate", "--package", str(pkg), "--full"]) == 0
    capsys.readouterr()

    # --full controls sha256 verification: swap two valid vectors and
    # re-sign manifest.sha256 only; light validation passes, --full fails.
    vectors_path = pkg / "vectors.f32"
    array = np.frombuffer(vectors_path.read_bytes(), dtype="<f4").copy()
    swapped = np.concatenate([array[DIM : 2 * DIM], array[:DIM], array[2 * DIM :]])
    vectors_path.write_bytes(swapped.tobytes())
    assert cli.main(["validate", "--package", str(pkg)]) == 0
    capsys.readouterr()
    assert cli.main(["validate", "--package", str(pkg), "--full"]) == 1
    assert "checksum" in capsys.readouterr().err.lower()

    # Rebuild clean package, archive it, and exercise install/activate.
    clean_out = tmp_path / "clean-out"
    assert (
        cli.main(
            [
                "pack",
                "--run-dir",
                str(run_dir),
                "--out-dir",
                str(clean_out),
                "--version",
                "v1",
                "--sources",
                str(sources_toml),
            ]
        )
        == 0
    )
    capsys.readouterr()
    tar_path = tmp_path / "dist" / "kb-v1.tar.zst"
    create_archive(clean_out / "kb-v1", tar_path)
    sha_path = tmp_path / "dist" / "kb-v1.tar.zst.sha256"
    data_dir = tmp_path / "data"
    assert (
        cli.main(
            [
                "install-package",
                str(tar_path),
                "--sha256",
                str(sha_path),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    assert (data_dir / "packages" / "v1").is_dir()
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/v1"
    capsys.readouterr()
    assert (
        cli.main(
            [
                "activate",
                "--data-dir",
                str(data_dir),
                "--version",
                "kb-v1",
            ]
        )
        == 0
    )
    assert "ok" in capsys.readouterr().out.lower()

    # Packing a partial run fails with nonzero and no package.
    partial_dir = write_fake_run(
        tmp_path / "partial-run",
        manifest_input=manifest_input_for(
            default_shards(), completed=False, partial_run=True
        ),
    )
    partial_out = tmp_path / "partial-out"
    assert (
        cli.main(
            [
                "pack",
                "--run-dir",
                str(partial_dir),
                "--out-dir",
                str(partial_out),
                "--version",
                "v1",
                "--sources",
                str(sources_toml),
            ]
        )
        == 1
    )
    assert not (partial_out / "kb-v1").exists()


# ---------------------------------------------------------------------------
# End-to-end ingest -> pack -> validate
# ---------------------------------------------------------------------------


class _FakeTokenCounter:
    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        return [
            (match.start(), match.end())
            for match in re.finditer(r"\S+", text)
        ]

    def count(self, text: str) -> int:
        return len(self.encode_offsets(text))


class _FakeResponse:
    def __init__(self, data: bytes, etag: str) -> None:
        self._data = data
        self.headers = {"etag": f'"{etag}"'}

    def iter_bytes(self, chunk_size: int = 11) -> Iterator[bytes]:
        for offset in range(0, len(self._data), chunk_size):
            yield self._data[offset : offset + chunk_size]

    def close(self) -> None:
        return None


class _FakeBucket:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)

    @contextmanager
    def open_stream(self, path: str, expected: SourceFileRef | None = None):
        if expected is not None:
            etag = expected.xet_hash
        else:
            etag = "0" * 64
        yield _FakeResponse(self.files[path], etag)

    def close(self) -> None:
        return None


class _FakeRouter:
    def embed(self, texts: list[str]) -> EmbedResult:
        rows = []
        for text in texts:
            seed = int(
                hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16
            )
            rows.append(unit_vector(seed))
        vectors = np.stack(rows).astype(np.float32)
        tokens = sum(max(1, len(text) // 4) for text in texts)
        return EmbedResult(
            vectors=vectors,
            usage=Usage(
                model=MODEL,
                input_tokens=tokens,
                requests=1,
                cost_cny=0.0,
            ),
            model=MODEL,
            fallback_used=False,
        )

    def rerank(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ingest must not call rerank")


def test_ingest_to_pack_validate_end_to_end(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    paths = run_paths(work_dir, "e2e")
    paths.root.mkdir(parents=True)

    content = (
        "\n".join(
            [
                json.dumps(
                    {
                        "instruction": "Explain the topic.",
                        "input": "Question one.",
                        "output": " ".join(f"a{i}" for i in range(600)),
                    }
                ),
                json.dumps(
                    {
                        "instruction": "Explain the topic.",
                        "input": "Question two.",
                        "output": " ".join(f"b{i}" for i in range(900)),
                    }
                ),
            ]
        )
        + "\n"
    ).encode("utf-8")
    file_sha = hashlib.sha256(content).hexdigest()
    snapshot = {
        "repo_id": "test/cyber-data",
        "listed_at": "2026-01-01T00:00:00Z",
        "files": [
            {
                "source_id": "alpha",
                "path": "alpha/data.jsonl",
                "size": len(content),
                "xet_hash": file_sha,
                "uploaded_at": None,
            }
        ],
    }
    snapshot_path = paths.root / "snapshot.json"
    snapshot_path.write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    registry = Registry(
        [
            SourceSpec(
                source_id="alpha",
                match="alpha/*.jsonl",
                scope="file",
                format="jsonl-instruction",
                kind="qa",
                route="community",
            )
        ]
    )
    config = IngestConfig(
        snapshot_path=snapshot_path,
        work_dir=work_dir,
        run_id="e2e",
        commit_chunks=2,
    )
    report = run_ingest(
        config,
        registry=registry,
        client=_FakeBucket({"alpha/data.jsonl": content}),
        router=_FakeRouter(),
        counter=_FakeTokenCounter(),
        settings=Settings(mode="ingest"),
        chunking=ChunkingConfig(),
    )
    assert report.completed is True
    assert report.partial_run is False
    assert report.counts.chunks == 5

    out_dir = tmp_path / "out"
    pkg = build_package(paths.root, out_dir, "e2e", registry)
    assert pkg == out_dir / "kb-e2e"
    validation = validate_package(pkg, full=True)
    assert validation.chunks == report.counts.chunks
    assert validation.parents == report.counts.parents
    assert validation.sources == report.counts.sources

    manifest = load_manifest(pkg / "manifest.json")
    assert manifest.kb_version == "e2e"
    assert manifest.counts.chunks == report.counts.chunks
    assert manifest.counts.tokens == report.counts.tokens
    assert manifest.files[0].sha256 == file_sha
    assert manifest.files[0].path == "alpha/data.jsonl"

    connection = sqlite3.connect(pkg / "chunks.sqlite")
    try:
        assert (
            connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            == 5
        )
        hits = connection.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
            ("a42",),
        ).fetchone()[0]
        assert hits >= 1
        source_row = connection.execute(
            "SELECT route, authority, synthetic, kind FROM sources"
        ).fetchone()
        assert source_row[0] == "community"
        assert source_row[1] == pytest.approx(0.65)
        assert source_row[2] == 0
        assert source_row[3] == "qa"
    finally:
        connection.close()

    # Archive and install the end-to-end package.
    tar_path = tmp_path / "dist" / "kb-e2e.tar.zst"
    create_archive(pkg, tar_path)
    sha_path = tmp_path / "dist" / "kb-e2e.tar.zst.sha256"
    data_dir = tmp_path / "data"
    installed = install_package(tar_path, sha_path, data_dir)
    assert installed == data_dir / "packages" / "e2e"
    assert json.loads(
        (data_dir / "current.json").read_text("utf-8")
    )["package"] == "packages/e2e"
    assert active_package(data_dir) == installed.resolve()
