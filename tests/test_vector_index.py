"""Tests for the read-only mmap vector index."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from cyberkb.vector_index import VectorIndex

DIM = 1024


def random_vectors(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, DIM)).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / norms).astype(np.float32)


def write_vectors(path: Path, vectors: np.ndarray) -> Path:
    path.write_bytes(np.asarray(vectors, dtype="<f4").tobytes())
    return path


def brute_force(
    vectors: np.ndarray,
    query: np.ndarray,
    k: int,
    allowed: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    scores = vectors.astype(np.float64) @ query.astype(np.float64)
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    order = sorted(
        (int(i) for i in range(len(scores)) if np.isfinite(scores[i])),
        key=lambda i: (-float(scores[i]), i),
    )
    return [(i, float(scores[i])) for i in order[:k]]


def test_vector_search_matches_bruteforce_with_mask_and_blocks(
    tmp_path: Path,
) -> None:
    vectors = random_vectors(2000, seed=7)
    path = write_vectors(tmp_path / "vectors.f32", vectors)
    rng = np.random.default_rng(11)
    query = random_vectors(1, seed=99)[0]
    allowed = rng.random(2000) < 0.7
    # Guarantee a healthy number of allowed rows on both sides of block edges.
    allowed[0] = True
    allowed[1999] = True

    expected = brute_force(vectors, query, 25, allowed)
    assert len(expected) == 25

    for block_rows in (37, 32768):
        index = VectorIndex(path, n=2000, dim=DIM, block_rows=block_rows)
        try:
            got = index.search(query, 25, allowed)
        finally:
            index.close()

        assert [cid for cid, _ in got] == [cid for cid, _ in expected]
        for (_, got_score), (_, want_score) in zip(got, expected):
            assert got_score == pytest.approx(want_score, abs=1e-5)
        assert all(allowed[cid] for cid, _ in got)
        scores = [score for _, score in got]
        assert scores == sorted(scores, reverse=True)


def test_vector_search_returns_topk_sorted_and_handles_empty_mask(
    tmp_path: Path,
) -> None:
    vectors = random_vectors(50, seed=3)
    path = write_vectors(tmp_path / "vectors.f32", vectors)
    query = random_vectors(1, seed=5)[0]

    index = VectorIndex(path, n=50, dim=DIM, block_rows=17)
    try:
        got = index.search(query, 5)
        assert len(got) == 5
        scores = [score for _, score in got]
        assert scores == sorted(scores, reverse=True)
        assert len({cid for cid, _ in got}) == 5
        assert [cid for cid, _ in got] == [
            cid for cid, _ in brute_force(vectors, query, 5)
        ]

        # k larger than the number of rows returns everything available.
        assert len(index.search(query, 100)) == 50
        # k <= 0 and empty masks return no hits.
        assert index.search(query, 0) == []
        assert index.search(query, -1) == []
        empty = np.zeros(50, dtype=bool)
        assert index.search(query, 5, empty) == []
        # A single allowed row is still found even if it is the least similar.
        one = np.zeros(50, dtype=bool)
        one[49] = True
        got_one = index.search(query, 5, one)
        assert [cid for cid, _ in got_one] == [49]
    finally:
        index.close()

    # An empty index (zero rows) returns no hits.
    empty_path = tmp_path / "empty.f32"
    empty_path.write_bytes(b"")
    empty_index = VectorIndex(empty_path, n=0, dim=DIM)
    try:
        assert empty_index.search(query, 5) == []
        assert empty_index.search(query, 5, np.zeros(0, dtype=bool)) == []
    finally:
        empty_index.close()


def test_vector_search_validates_query(tmp_path: Path) -> None:
    vectors = random_vectors(10, seed=1)
    path = write_vectors(tmp_path / "vectors.f32", vectors)
    index = VectorIndex(path, n=10, dim=DIM)
    try:
        valid = random_vectors(1, seed=2)[0]
        with pytest.raises(ValueError):
            index.search(np.zeros(DIM - 1, dtype=np.float32), 3)
        with pytest.raises(ValueError):
            index.search(valid.reshape(1, DIM), 3)
        non_finite = valid.copy()
        non_finite[0] = np.nan
        with pytest.raises(ValueError):
            index.search(non_finite, 3)
        with pytest.raises(ValueError):
            index.search(valid * 2.0, 3)
        with pytest.raises(ValueError):
            index.search(valid * 0.5, 3)
        with pytest.raises(ValueError):
            index.search(valid, 3, np.ones(9, dtype=bool))
    finally:
        index.close()


def test_vector_search_is_thread_safe(tmp_path: Path) -> None:
    vectors = random_vectors(300, seed=4)
    path = write_vectors(tmp_path / "vectors.f32", vectors)
    query = random_vectors(1, seed=8)[0]
    index = VectorIndex(path, n=300, dim=DIM, block_rows=31)
    try:
        expected = index.search(query, 10)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: index.search(query, 10), range(32)))
    finally:
        index.close()
    assert all(result == expected for result in results)
