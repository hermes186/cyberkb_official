"""Read-only memory-mapped float32 vector index."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_VECTOR_DTYPE = "<f4"
_BYTES_PER_FLOAT = 4
_NORM_TOLERANCE = 1e-3


class VectorIndex:
    """Read-only mmap over concatenated ``<f4`` unit vectors.

    Row ``i`` holds the vector for global chunk id ``i``. Search performs
    blocked dot products against the query, keeps a per-block top-k with
    ``argpartition`` and merges the candidates into a global top-k.
    """

    def __init__(
        self,
        path: Path,
        n: int,
        dim: int = 1024,
        block_rows: int = 32768,
    ) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if (
            isinstance(block_rows, bool)
            or not isinstance(block_rows, int)
            or block_rows <= 0
        ):
            raise ValueError("block_rows must be a positive integer")

        self._path = Path(path)
        self._n = n
        self._dim = dim
        self._block_rows = block_rows

        expected_bytes = n * dim * _BYTES_PER_FLOAT
        actual_bytes = self._path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"vector file size {actual_bytes} does not match "
                f"{n}x{dim} float32 ({expected_bytes} bytes)"
            )
        if n > 0:
            self._mmap: np.memmap | None = np.memmap(
                self._path,
                dtype=_VECTOR_DTYPE,
                mode="r",
                shape=(n, dim),
            )
        else:
            self._mmap = None
        self._closed = False

    @property
    def n(self) -> int:
        return self._n

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def block_rows(self) -> int:
        return self._block_rows

    def close(self) -> None:
        mmap = self._mmap
        self._mmap = None
        self._closed = True
        if mmap is not None:
            base = getattr(mmap, "_mmap", None)
            if base is not None:
                try:
                    base.close()
                except (BufferError, ValueError):
                    pass
            del mmap

    def search(
        self,
        query: np.ndarray,
        k: int,
        allowed: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Return up to ``k`` ``(chunk_id, score)`` pairs sorted descending."""

        if self._closed:
            raise ValueError("vector index is closed")
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self._dim:
            raise ValueError(f"query must have shape ({self._dim},)")
        if not np.isfinite(q).all():
            raise ValueError("query must contain only finite values")
        norm = float(np.linalg.norm(q.astype(np.float64)))
        if not abs(norm - 1.0) <= _NORM_TOLERANCE:
            raise ValueError("query must have unit L2 norm within 1e-3")

        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise ValueError("k must be an integer")
        k = int(k)
        if k <= 0 or self._n == 0 or self._mmap is None:
            return []

        mask: np.ndarray | None
        if allowed is None:
            mask = None
        else:
            mask = np.asarray(allowed, dtype=bool)
            if mask.shape != (self._n,):
                raise ValueError(f"allowed mask must have shape ({self._n},)")
            if not mask.any():
                return []

        limit = min(k, self._n)
        candidates: list[tuple[float, int]] = []
        mmap = self._mmap
        for start in range(0, self._n, self._block_rows):
            end = min(start + self._block_rows, self._n)
            block = np.asarray(mmap[start:end], dtype=np.float32)
            scores = block @ q
            if mask is not None:
                block_mask = mask[start:end]
                if not block_mask.any():
                    continue
                scores = np.where(block_mask, scores, np.float32(-np.inf))
            finite_count = int(np.isfinite(scores).sum())
            if finite_count == 0:
                continue
            local_k = min(limit, finite_count)
            if local_k < len(scores):
                partitioned = np.argpartition(-scores, local_k - 1)
                threshold = scores[partitioned[local_k - 1]]
                above = np.nonzero(scores > threshold)[0]
                equal = np.nonzero(scores == threshold)[0]
                need = local_k - len(above)
                if len(equal) > need:
                    # Deterministic tie-break by global chunk id.
                    equal = equal[np.argsort(start + equal)[:need]]
                idx = np.concatenate([above, equal])
            else:
                idx = np.nonzero(np.isfinite(scores))[0]
            for local in idx:
                score = float(scores[int(local)])
                if np.isfinite(score):
                    candidates.append((score, start + int(local)))

        if not candidates:
            return []
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [(cid, score) for score, cid in candidates[:limit]]
