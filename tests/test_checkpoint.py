"""Tests for atomic shard commits, checkpoints and resume state."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cyberkb.checkpoint import (
    CheckpointError,
    CommittedIndex,
    Counts,
    IngestState,
    ModelsUsed,
    Position,
    ResumeMismatch,
    RunPaths,
    SourceProgress,
    commit_shard,
    config_fingerprint,
    load_committed_index,
    load_or_init_state,
    registry_digest,
    run_paths,
    write_checkpoint,
)
from cyberkb.chunker import ChunkingConfig
from cyberkb.clean import normalized_fingerprint
from cyberkb.models import ChunkDraft, SourceSpec
from cyberkb.sources import Registry

SNAP_SHA = "1" * 64
FINGERPRINT = "2" * 64
EMBED_MODEL = "BAAI/bge-m3"
DIM = 1024


def make_chunk(
    parent_id: str,
    chunk_index: int,
    content: str,
    *,
    source_id: str = "alpha",
    token_count: int | None = None,
) -> ChunkDraft:
    return ChunkDraft(
        parent_id=parent_id,
        chunk_index=chunk_index,
        content=content,
        token_count=len(content.split()) if token_count is None else token_count,
        title=f"Title {parent_id}",
        source_id=source_id,
        kind="qa",
        authority=0.65,
        synthetic=False,
    )


def make_parent(
    parent_id: str,
    content: str,
    *,
    source_id: str = "alpha",
) -> dict:
    return {
        "parent_id": parent_id,
        "source_id": source_id,
        "kind": "qa",
        "title": f"Title {parent_id}",
        "metadata": {"path": f"{source_id}/data.jsonl"},
        "content": content,
    }


def make_vectors(count: int) -> np.ndarray:
    rows = []
    for index in range(count):
        vector = np.zeros(DIM, dtype=np.float32)
        vector[index % DIM] = 1.0
        rows.append(vector)
    return np.stack(rows).astype(np.float32)


def fresh_state(paths: RunPaths) -> IngestState:
    return load_or_init_state(paths, SNAP_SHA, FINGERPRINT)


def test_run_paths_validates_run_id_and_layout(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-1.a_b")
    assert paths == RunPaths(
        root=tmp_path / "runs" / "run-1.a_b",
        run_json=tmp_path / "runs" / "run-1.a_b" / "run.json",
        checkpoint_json=tmp_path / "runs" / "run-1.a_b" / "checkpoint.json",
        shards_dir=tmp_path / "runs" / "run-1.a_b" / "shards",
    )
    assert isinstance(paths, RunPaths)

    for bad in ("", "a" * 65, "has space", "a/b", "a\\b", "..", ".", "x\ny"):
        with pytest.raises(ValueError):
            run_paths(tmp_path, bad)

    # 64 characters is the inclusive maximum.
    long_ok = run_paths(tmp_path, "a" * 64)
    assert long_ok.root.name == "a" * 64


def test_load_or_init_state_creates_skeleton_and_rejects_mismatch(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-a")

    state = fresh_state(paths)
    assert state.schema == 1
    assert state.run_id == "run-a"
    assert state.snapshot_sha256 == SNAP_SHA
    assert state.config_fingerprint == FINGERPRINT
    assert state.position == Position(source_index=0, record_index=0, chunk_index=0)
    assert state.next_shard == 0
    assert state.counts == Counts()
    assert state.quarantine_counts == {}
    assert state.models_used == ModelsUsed(embed=[], rerank=[])
    assert state.tokens_by_model == {}
    assert state.cost_cny == 0.0
    assert state.sources_completed == []
    assert state.completed is False
    assert paths.checkpoint_json.exists()
    assert paths.shards_dir.is_dir()

    # Reopening with the same pins returns an equivalent state.
    again = fresh_state(paths)
    assert again == state

    with pytest.raises(ResumeMismatch) as excinfo:
        load_or_init_state(paths, "f" * 64, FINGERPRINT)
    assert "run-a" in str(excinfo.value)

    with pytest.raises(ResumeMismatch) as excinfo:
        load_or_init_state(paths, SNAP_SHA, "e" * 64)
    assert "run-a" in str(excinfo.value)


def test_commit_shard_writes_files_in_order_and_checkpoint_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = run_paths(tmp_path, "run-order")
    state = fresh_state(paths)
    state.position = Position(source_index=0, record_index=1, chunk_index=2)
    chunks = [
        make_chunk("p1", 0, "alpha bravo", token_count=2),
        make_chunk("p2", 3, "charlie delta echo", token_count=3),
    ]
    parents = [make_parent("p1", "alpha bravo"), make_parent("p2", "charlie delta echo")]
    vectors = make_vectors(2)

    replace_calls: list[str] = []
    fsync_calls: list[int] = []
    real_replace = os.replace
    real_fsync = os.fsync

    def tracking_replace(src, dst):
        replace_calls.append(Path(dst).name)
        return real_replace(src, dst)

    def tracking_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "replace", tracking_replace)
    monkeypatch.setattr(os, "fsync", tracking_fsync)

    new_state = commit_shard(
        paths, state, chunks, parents, vectors, embed_model=EMBED_MODEL
    )

    assert replace_calls == [
        "00000.chunks.jsonl",
        "00000.parents.jsonl",
        "00000.vectors.f32",
        "checkpoint.json",
    ]
    assert len(fsync_calls) >= 4

    chunks_path = paths.shards_dir / "00000.chunks.jsonl"
    parents_path = paths.shards_dir / "00000.parents.jsonl"
    vectors_path = paths.shards_dir / "00000.vectors.f32"
    assert chunks_path.exists() and parents_path.exists() and vectors_path.exists()
    assert list(paths.shards_dir.glob("*.tmp")) == []

    chunk_lines = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(chunk_lines) == 2
    first = chunk_lines[0]
    assert first["parent_id"] == "p1"
    assert first["chunk_index"] == 0
    assert first["content"] == "alpha bravo"
    assert first["token_count"] == 2
    assert first["title"] == "Title p1"
    assert first["source_id"] == "alpha"
    assert first["kind"] == "qa"
    assert first["authority"] == pytest.approx(0.65)
    assert first["synthetic"] is False
    assert first["embed_model"] == EMBED_MODEL
    assert first["embed_tokens"] == 2
    assert chunk_lines[1]["embed_tokens"] == 3

    parent_lines = [
        json.loads(line)
        for line in parents_path.read_text(encoding="utf-8").splitlines()
    ]
    assert parent_lines == parents

    raw = vectors_path.read_bytes()
    assert len(raw) == 2 * DIM * 4
    decoded = np.frombuffer(raw, dtype="<f4").reshape(2, DIM)
    assert np.allclose(decoded, vectors)

    assert new_state.next_shard == 1
    assert new_state.counts.chunks == 2
    assert new_state.counts.parents == 2
    assert new_state.counts.tokens == 5
    assert new_state.position == Position(source_index=0, record_index=1, chunk_index=2)
    # Input state was not mutated.
    assert state.next_shard == 0
    assert state.counts.chunks == 0

    on_disk = json.loads(paths.checkpoint_json.read_text(encoding="utf-8"))
    assert on_disk == new_state.model_dump(mode="json")


def test_commit_shard_failure_preserves_checkpoint_and_resume_discards_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = run_paths(tmp_path, "run-fail")
    state = fresh_state(paths)
    before = paths.checkpoint_json.read_bytes()
    chunks = [make_chunk("p1", 0, "alpha bravo")]
    parents = [make_parent("p1", "alpha bravo")]
    vectors = make_vectors(1)

    real_replace = os.replace

    def fail_parents(src, dst):
        if Path(dst).name == "00000.parents.jsonl":
            raise OSError("injected rename failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_parents)
    with pytest.raises(OSError):
        commit_shard(paths, state, chunks, parents, vectors, embed_model=EMBED_MODEL)

    assert paths.checkpoint_json.read_bytes() == before
    # The chunks file was renamed before the failure; it is an uncommitted orphan.
    assert (paths.shards_dir / "00000.chunks.jsonl").exists()

    # Resume only trusts shards below next_shard (0), so the orphan is removed.
    resumed = load_or_init_state(paths, SNAP_SHA, FINGERPRINT)
    assert resumed.next_shard == 0
    assert not (paths.shards_dir / "00000.chunks.jsonl").exists()
    assert not (paths.shards_dir / "00000.parents.jsonl").exists()
    assert not (paths.shards_dir / "00000.vectors.f32").exists()
    index = load_committed_index(paths, resumed.next_shard)
    assert index.seen_hashes == set()
    assert index.parent_fingerprints == {}


def test_commit_shard_checkpoint_failure_leaves_shards_as_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = run_paths(tmp_path, "run-cp-fail")
    state = fresh_state(paths)
    before = paths.checkpoint_json.read_bytes()
    chunks = [make_chunk("p1", 0, "alpha bravo")]
    parents = [make_parent("p1", "alpha bravo")]
    vectors = make_vectors(1)

    real_replace = os.replace

    def fail_checkpoint(src, dst):
        if Path(dst).name == "checkpoint.json":
            raise OSError("injected checkpoint failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_checkpoint)
    with pytest.raises(OSError):
        commit_shard(paths, state, chunks, parents, vectors, embed_model=EMBED_MODEL)

    assert paths.checkpoint_json.read_bytes() == before
    # All three shard files exist at seq 0 == next_shard, so resume removes them.
    assert (paths.shards_dir / "00000.chunks.jsonl").exists()
    resumed = load_or_init_state(paths, SNAP_SHA, FINGERPRINT)
    assert resumed.next_shard == 0
    assert list(paths.shards_dir.iterdir()) == []


def test_commit_shard_rejects_bad_vectors_and_keeps_checkpoint(
    tmp_path: Path,
) -> None:
    paths = run_paths(tmp_path, "run-bad-vec")
    state = fresh_state(paths)
    before = paths.checkpoint_json.read_bytes()
    chunks = [make_chunk("p1", 0, "alpha bravo")]
    parents = [make_parent("p1", "alpha bravo")]

    with pytest.raises(ValueError):
        commit_shard(
            paths,
            state,
            chunks,
            parents,
            make_vectors(2),
            embed_model=EMBED_MODEL,
        )
    wrong_dim = np.ones((1, 512), dtype=np.float32)
    with pytest.raises(ValueError):
        commit_shard(
            paths, state, chunks, parents, wrong_dim, embed_model=EMBED_MODEL
        )
    non_finite = np.full((1, DIM), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        commit_shard(
            paths, state, chunks, parents, non_finite, embed_model=EMBED_MODEL
        )

    assert paths.checkpoint_json.read_bytes() == before
    assert list(paths.shards_dir.iterdir()) == []


def test_load_rebuilds_index_and_removes_orphan_files(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-rebuild")
    state = fresh_state(paths)
    chunks = [
        make_chunk("p1", 0, "Alpha  bravo"),
        make_chunk("p1", 1, "Charlie delta"),
    ]
    parents = [make_parent("p1", "Full parent body text")]
    vectors = make_vectors(2)
    state.position = Position(source_index=0, record_index=0, chunk_index=2)
    committed = commit_shard(
        paths, state, chunks, parents, vectors, embed_model=EMBED_MODEL
    )
    assert committed.next_shard == 1

    # Forge orphan files at and beyond next_shard, plus temp files.
    for seq in (1, 5):
        for suffix in ("chunks.jsonl", "parents.jsonl", "vectors.f32"):
            (paths.shards_dir / f"{seq:05d}.{suffix}").write_text(
                "garbage\n", encoding="utf-8"
            )
    (paths.shards_dir / "00001.chunks.jsonl.tmp").write_text(
        "partial", encoding="utf-8"
    )

    resumed = load_or_init_state(paths, SNAP_SHA, FINGERPRINT)
    assert resumed.next_shard == 1
    assert resumed.counts == committed.counts
    assert resumed.position == committed.position

    remaining = sorted(path.name for path in paths.shards_dir.iterdir())
    assert remaining == [
        "00000.chunks.jsonl",
        "00000.parents.jsonl",
        "00000.vectors.f32",
    ]

    index = load_committed_index(paths, resumed.next_shard)
    assert isinstance(index, CommittedIndex)
    assert index.seen_hashes == {
        normalized_fingerprint("Alpha  bravo"),
        normalized_fingerprint("Charlie delta"),
    }
    assert index.parent_fingerprints == {
        "p1": normalized_fingerprint("Full parent body text")
    }
    assert index.chunk_count == 2
    assert index.parent_count == 1
    assert index.vector_bytes == 2 * DIM * 4


def test_load_missing_committed_shard_raises(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-missing")
    state = fresh_state(paths)
    state.position = Position(source_index=0, record_index=0, chunk_index=1)
    commit_shard(
        paths,
        state,
        [make_chunk("p1", 0, "alpha bravo")],
        [make_parent("p1", "alpha bravo")],
        make_vectors(1),
        embed_model=EMBED_MODEL,
    )
    (paths.shards_dir / "00000.vectors.f32").unlink()
    with pytest.raises(CheckpointError):
        load_or_init_state(paths, SNAP_SHA, FINGERPRINT)


def test_load_detects_count_mismatch(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-count-mismatch")
    state = fresh_state(paths)
    state.position = Position(source_index=0, record_index=0, chunk_index=1)
    commit_shard(
        paths,
        state,
        [make_chunk("p1", 0, "alpha bravo")],
        [make_parent("p1", "alpha bravo")],
        make_vectors(1),
        embed_model=EMBED_MODEL,
    )
    payload = json.loads(paths.checkpoint_json.read_text(encoding="utf-8"))
    payload["counts"]["chunks"] = 7
    write_checkpoint(paths, IngestState.model_validate(payload))
    with pytest.raises(CheckpointError):
        load_or_init_state(paths, SNAP_SHA, FINGERPRINT)


def test_config_fingerprint_changes_with_each_component(tmp_path: Path) -> None:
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
    reg_digest = registry_digest(registry)
    assert len(reg_digest) == 64

    base = config_fingerprint(
        SNAP_SHA,
        ChunkingConfig(),
        commit_chunks=500,
        commit_tokens=200_000,
        registry_sha256=reg_digest,
    )
    assert len(base) == 64
    assert base == config_fingerprint(
        SNAP_SHA,
        ChunkingConfig(),
        commit_chunks=500,
        commit_tokens=200_000,
        registry_sha256=reg_digest,
    )

    variants = [
        config_fingerprint(
            "9" * 64,
            ChunkingConfig(),
            commit_chunks=500,
            commit_tokens=200_000,
            registry_sha256=reg_digest,
        ),
        config_fingerprint(
            SNAP_SHA,
            ChunkingConfig(target_tokens=380),
            commit_chunks=500,
            commit_tokens=200_000,
            registry_sha256=reg_digest,
        ),
        config_fingerprint(
            SNAP_SHA,
            ChunkingConfig(),
            commit_chunks=250,
            commit_tokens=200_000,
            registry_sha256=reg_digest,
        ),
        config_fingerprint(
            SNAP_SHA,
            ChunkingConfig(),
            commit_chunks=500,
            commit_tokens=100_000,
            registry_sha256=reg_digest,
        ),
        config_fingerprint(
            SNAP_SHA,
            ChunkingConfig(),
            commit_chunks=500,
            commit_tokens=200_000,
            registry_sha256="8" * 64,
        ),
    ]
    assert len(set([base, *variants])) == len(variants) + 1

    other_registry = Registry(
        [
            SourceSpec(
                source_id="alpha",
                match="alpha/*.jsonl",
                scope="file",
                format="jsonl-instruction",
                kind="qa",
                route="authoritative",
            )
        ]
    )
    assert registry_digest(other_registry) != reg_digest


def test_write_checkpoint_round_trips_and_cleans_tmp(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-write")
    state = fresh_state(paths)
    state.completed = True
    state.sources_completed = ["alpha"]
    state.sources["alpha"] = SourceProgress(
        source_id="alpha", sha256="a" * 64, records=3, chunks=4, tokens=99, quarantine=1
    )
    state.quarantine_counts = {"secret_like": 1}
    state.tokens_by_model = {EMBED_MODEL: 120}
    state.models_used = ModelsUsed(embed=[EMBED_MODEL], rerank=[])
    state.cost_cny = 0.0
    state.counts = Counts(
        chunks=4, parents=2, tokens=99, tail_dropped_tokens=5, duplicates_dropped=1
    )

    write_checkpoint(paths, state)
    assert not (paths.root / "checkpoint.json.tmp").exists()
    loaded = json.loads(paths.checkpoint_json.read_text(encoding="utf-8"))
    restored = IngestState.model_validate(loaded)
    assert restored == state


def test_commit_shard_accepts_per_chunk_embed_models(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "run-mixed-models")
    state = fresh_state(paths)
    chunks = [
        make_chunk("p1", 0, "alpha bravo"),
        make_chunk("p1", 1, "charlie delta"),
        make_chunk("p1", 2, "echo foxtrot"),
    ]
    parents = [make_parent("p1", "alpha bravo")]
    vectors = make_vectors(3)

    new_state = commit_shard(
        paths,
        state,
        chunks,
        parents,
        vectors,
        embed_models=[EMBED_MODEL, "Pro/BAAI/bge-m3", "Pro/BAAI/bge-m3"],
    )
    assert new_state.next_shard == 1
    chunk_lines = [
        json.loads(line)
        for line in (paths.shards_dir / "00000.chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [line["embed_model"] for line in chunk_lines] == [
        EMBED_MODEL,
        "Pro/BAAI/bge-m3",
        "Pro/BAAI/bge-m3",
    ]

    # Mismatched model count is rejected before any shard file is written.
    before = paths.checkpoint_json.read_bytes()
    with pytest.raises(ValueError):
        commit_shard(
            paths,
            new_state,
            chunks,
            parents,
            vectors,
            embed_models=[EMBED_MODEL],
        )
    assert paths.checkpoint_json.read_bytes() == before
    assert not (paths.shards_dir / "00001.chunks.jsonl").exists()
