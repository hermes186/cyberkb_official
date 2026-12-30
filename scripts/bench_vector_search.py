#!/usr/bin/env python3
"""Benchmark single-threaded dense vector search over a temporary mmap index.

Generates random unit float32 vectors block-by-block into a temporary
``.f32`` file inside a ``tempfile.TemporaryDirectory()`` (nothing is kept
outside the temp dir), opens it with :class:`cyberkb.vector_index.VectorIndex`
and times ``search(query, top_k)`` for a batch of random unit queries.

BLAS/OpenMP thread-count environment variables are pinned to ``"1"`` before
numpy or cyberkb is imported so ``block @ q`` in ``VectorIndex.search`` runs
single-threaded; the effective values are reported in ``thread_env``.

Run from the repository root:

    uv run --directory kb python scripts/bench_vector_search.py --rows 900000
"""

from __future__ import annotations

import os

# Pin threaded math backends BEFORE importing numpy/cyberkb: numpy/OpenBLAS
# read these at import time. Overwrite inherited values (not setdefault) so
# the benchmark stays single-threaded regardless of the caller's environment.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
for _thread_var in THREAD_ENV_VARS:
    os.environ[_thread_var] = "1"

import argparse
import ctypes
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from cyberkb.eval import _percentile_nearest_rank
    from cyberkb.vector_index import VectorIndex
except ImportError:  # pragma: no cover - allows running from a raw checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cyberkb.eval import _percentile_nearest_rank
    from cyberkb.vector_index import VectorIndex


def _peak_rss_mb() -> tuple[float | None, str]:
    """Return (peak RSS in MiB, measurement method) for this process."""

    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                return (
                    round(counters.PeakWorkingSetSize / (1024 * 1024), 1),
                    "psapi.GetProcessMemoryInfo",
                )
        except Exception:  # noqa: BLE001 - best-effort metric
            pass
        return None, "unavailable"

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        return round(usage / divisor, 1), "resource.getrusage"
    except Exception:  # noqa: BLE001 - best-effort metric
        return None, "unavailable"


def _fill_vectors(
    path: Path,
    *,
    rows: int,
    dim: int,
    block_rows: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    mmap = np.memmap(path, dtype="<f4", mode="w+", shape=(rows, dim))
    try:
        for start in range(0, rows, block_rows):
            end = min(start + block_rows, rows)
            block = rng.standard_normal((end - start, dim), dtype=np.float32)
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            block /= norms
            mmap[start:end] = block
        mmap.flush()
    finally:
        del mmap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark single-threaded blocked mmap vector search on "
            "temporary random unit vectors."
        )
    )
    parser.add_argument("--rows", type=int, default=900_000)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--block-rows", type=int, default=32_768)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    for name in ("rows", "dim", "block_rows", "queries", "top_k"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be a positive integer")

    rows = args.rows
    dim = args.dim
    block_rows = args.block_rows
    queries = args.queries
    top_k = args.top_k

    with tempfile.TemporaryDirectory(prefix="cyberkb-bench-") as tmp:
        vector_path = Path(tmp) / "vectors.f32"
        fill_started = time.perf_counter()
        _fill_vectors(
            vector_path,
            rows=rows,
            dim=dim,
            block_rows=block_rows,
            seed=args.seed,
        )
        fill_s = time.perf_counter() - fill_started

        rng = np.random.default_rng(args.seed + 1)
        query_matrix = rng.standard_normal((queries, dim), dtype=np.float32)
        norms = np.linalg.norm(query_matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        query_matrix /= norms

        index = VectorIndex(
            vector_path, n=rows, dim=dim, block_rows=block_rows
        )
        latencies_ms: list[float] = []
        try:
            # Warm-up query so the first timed query does not pay page-cache
            # or BLAS initialization costs.
            index.search(query_matrix[0], min(top_k, rows))
            for row in query_matrix:
                started = time.perf_counter()
                results = index.search(row, min(top_k, rows))
                latencies_ms.append((time.perf_counter() - started) * 1000.0)
                expected = min(top_k, rows)
                if len(results) != expected:
                    raise RuntimeError(
                        f"expected {expected} results, got {len(results)}"
                    )
        finally:
            index.close()

    peak_rss_mb, rss_method = _peak_rss_mb()
    summary = {
        "rows": rows,
        "dim": dim,
        "block_rows": block_rows,
        "queries": queries,
        "top_k": top_k,
        "fill_s": round(fill_s, 3),
        "min_ms": round(min(latencies_ms), 3),
        "p50_ms": round(_percentile_nearest_rank(latencies_ms, 50), 3),
        "p95_ms": round(_percentile_nearest_rank(latencies_ms, 95), 3),
        "max_ms": round(max(latencies_ms), 3),
        "peak_rss_mb": peak_rss_mb,
        "rss_method": rss_method,
        "platform": sys.platform,
        "thread_env": {
            name: os.environ.get(name, "") for name in THREAD_ENV_VARS
        },
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
