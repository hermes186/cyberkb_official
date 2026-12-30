# CyberKB — Cybersecurity Dataset RAG MCP Server

CyberKB is a standalone Python 3.12 repository (managed with `uv`) that converts the text layers listed in `sources.toml` from the read-only Hugging Face bucket [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data) into read-only, immutable, versioned retrieval index packages. It serves the index via a single persistent `linux/amd64` Docker App on Altare using **MCP Streamable HTTP + Bearer Authentication** for ARTEX (or any compatible MCP client). No new Go business logic is required on the ARTEX side: integration uses the existing remote MCP configuration together with the `cyber-kb` skill declaring `mcps: cyberkb`.

> **Security Notice:** Credentials must only be supplied through environment variables, Colab Secrets, or a password manager. Throughout this README and all examples, API keys, tokens, image owners, storage paths, and URLs are represented as `<...>` placeholders. Never commit real values into the repository, logs, reports, or screenshots.

---

## Dataset Source & Attribution

**Upstream Dataset Source:** [`https://huggingface.co/buckets/Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data)

To avoid intellectual property and licensing disputes, please note the following:

- **Third-Party Ownership:** CyberKB does **not** own, create, host, or redistribute the underlying cybersecurity datasets. All raw dataset files are sourced externally from the read-only Hugging Face bucket [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data).
- **Attribution & Rights:** All copyrights, trademarks, and database rights in the original data remain with their respective upstream authors, maintainers, and publishers.
- **No Bundled Data:** This repository contains code, schemas, and registry metadata (`sources.toml`) only. No raw dataset files or pre-built index packages are stored in this repository.
- **User Responsibility:** Before ingesting, deploying, publishing, or commercially using any derived index package, users are responsible for reviewing and complying with the applicable license terms, usage restrictions, and attribution requirements of [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data) and each individual upstream dataset listed in `sources.toml`.
- **Takedown / Corrections:** If you are a rights holder and have concerns about any source reference listed in `sources.toml`, please contact the repository maintainers so it can be reviewed or removed promptly.

---

## Table of Contents

- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Step-by-Step Usage Tutorial](#step-by-step-usage-tutorial)
  - [1. Snapshot the Upstream Bucket](#1-snapshot-the-upstream-bucket)
  - [2. Ingest, Clean, Chunk, and Embed](#2-ingest-clean-chunk-and-embed)
  - [3. Pack, Validate, and Archive](#3-pack-validate-and-archive)
  - [4. Install or Activate a Package](#4-install-or-activate-a-package)
  - [5. Run the MCP Server](#5-run-the-mcp-server)
  - [6. Windows PowerShell End-to-End Example](#6-windows-powershell-end-to-end-example)
- [Utility Scripts](#utility-scripts)
  - [Live Smoke Test (`scripts/live_smoke.sh`)](#live-smoke-test-scriptslive_smokesh)
  - [Vector Search Benchmark (`scripts/bench_vector_search.py`)](#vector-search-benchmark-scriptsbench_vector_searchpy)
- [CLI Command Reference](#cli-command-reference)
- [Evaluation (`cyberkb eval`)](#evaluation-cyberkb-eval)
- [Fixed Contracts](#fixed-contracts)
- [Index Package Format](#index-package-format)
- [ARTEX Integration & Rollback](#artex-integration--rollback)
- [Cost, Time, and Storage Estimates](#cost-time-and-storage-estimates)
- [Verified Facts & Unverified Items](#verified-facts--unverified-items)
- [Related Documentation](#related-documentation)

---

## Architecture

```text
                    [Build Time · Colab / Local (Resumable)]
  HF bucket read-only snapshot ──► Adapt / Clean / Quarantine ──► Real tokenizer chunking
  (list_tree pagination,            (sources.toml routing,         (BAAI/bge-m3, 400/300/450,
   xet_hash pinned)                  authority weights)             overlap 12%)
        │                                                              │
        │                                                 SiliconFlow Embedding
        │                                                 Pro/BAAI/bge-m3 preferred
        │                                                 ──429/error/quota──► Free BAAI/bge-m3
        │                                                              │
        ▼                                                              ▼
  <work-dir>/runs/<run>/shards/*.sqlite + vectors/*.f32 + checkpoint + report.json
        │
        └─ pack ──► packages/kb-<kb_version>/  (chunks.sqlite + vectors.f32 + manifest.json + manifest.sha256)
                       │  validate --full
                       │  create_archive ──► kb-<kb_version>.tar.zst (+ .sha256)
                       ▼
  [Transfer] Drive ──(S3/rclone or U3 console multipart upload)──► U3 staging/<kb_version>/
                       │  target-side sha256sum -c
                       ▼
  [Runtime · Altare linux/amd64 Single-Replica Docker App]
  U3 runtime/ (mounted read-only at /data/kb): current.json ──► packages/<version>/
        │
        ▼
  cyberkb serve ──► /healthz (anonymous, status/version/ready only)
                └─► /mcp (Bearer auth, stateless Streamable HTTP JSON)
                      kb_search · kb_get · kb_bug · kb_list_sources · kb_stats
        ▲
        │ Authorization: Bearer <KB_AUTH_TOKEN>
  ARTEX remote MCP "cyberkb" ──► Agent ──► skill (cyber-kb) declaring mcps: cyberkb
```

### Retrieval Pipeline (`retrieve.py`)

1. Retrieve dense top-50 via chunked mmap dot product on `vectors.f32`.
2. Retrieve sparse top-50 via SQLite FTS5 BM25.
3. Fuse candidates using `authority`-weighted Reciprocal Rank Fusion (RRF, `k=60`) and keep top-50.
4. Rerank with SiliconFlow Rerank (`top_n=min(50, len)`).
5. Score each result as `relevance_score * authority`.
6. Deduplicate by `parent_id` and return `top_k` (default `8`, server-enforced range `1-20`).

If embedding is unavailable, retrieval degrades to BM25 + Rerank. If reranking is unavailable, it degrades to weighted RRF. Every degradation is reported in the response `degraded` list using codes: `embedding_unavailable`, `embedding_fallback_free`, `bm25_unavailable`, `rerank_unavailable`, and `rerank_fallback_free`.

---

## Prerequisites

- **Python:** `3.12` (`>=3.12,<3.13`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **API Key:** A valid [SiliconFlow](https://siliconflow.cn/) API key (`SILICONFLOW_API_KEY`) for `ingest`, `serve`, and `eval`. (Not required for `snapshot`, `pack`, `validate`, `install-package`, or `activate`.)
- **Disk Space:**
  - Small smoke test: `< 1 GB`
  - Full dataset build: at least `25 GB` free on build storage (e.g., Google Drive in Colab) and `35-45 GB` free on the runtime volume if keeping a previous version for rollback.
- **Optional:**
  - Docker (`linux/amd64` support) for building and deploying the runtime image.
  - WSL / Linux / macOS `bash` if running `scripts/live_smoke.sh`.

---

## Installation

### 1. Install `uv` (if not already installed)

On **Linux / macOS**:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On **Windows (PowerShell)**:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone the Repository and Sync Dependencies

```bash
git clone <repo-url> cyberkb
cd cyberkb
uv sync --frozen
```

### 3. Verify the Installation (Offline Test Suite)

```bash
uv run pytest -q
```

All default unit tests run fully offline without accessing external networks.

> **Windows Tip:** In Windows PowerShell 5.1, set `$env:PYTHONUTF8 = '1'` before running Python scripts that handle UTF-8 text.

### 4. Verify the CLI Entry Point

You can invoke the CLI either via the installed console script or as a Python module:

```bash
uv run cyberkb --help
# Or:
uv run python -m cyberkb --help
```

**Exit Code Convention:**
- `0`: Success
- `1`: Runtime, hash verification, input, I/O error, or evaluation gate failure
- `2`: Environment variable, configuration, or argument usage error

---

## Environment Variables

| Variable | Used By | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `SILICONFLOW_API_KEY` | `ingest`, `serve`, `eval` | Yes (non-empty) | — | SiliconFlow API key. Not required for `snapshot`, `pack`, `validate`, `install-package`, or `activate`. Logs and exceptions print only masked summaries. |
| `KB_AUTH_TOKEN` | `serve` | Yes (length >= 32) | — | MCP Bearer token compared via `hmac.compare_digest`. Accepted only in the `Authorization: Bearer <token>` header (never in query parameters). |
| `KB_PORT` | `serve` (parsed by `eval`) | No | `8080` | Integer `1-65535`. `eval` parses this via `Settings.from_env("pack")` (invalid values exit `2`) but does not use it. |
| `KB_DATA_DIR` | `serve` (parsed by `eval`) | No | `/data/kb` | Runtime directory containing `current.json` and `packages/<version>/`. Mounted read-only at runtime. `install-package` and `activate` do **not** read this variable; pass `--data-dir <dir>` explicitly. |
| `KB_PACKAGE_DIR` | `serve` (parsed by `eval`) | No | Unset | Explicit path to an unpacked package directory (for debugging/testing). When set, `serve` prioritizes it over `current.json`. `eval` always uses `--package`. |

Optional test/script variables (not part of the runtime contract):
- `KB_LIVE_HF=1`, `SILICONFLOW_LIVE=1`, `KB_LIVE_TOKENIZER=1`: Enable networked live tests in `pytest` (skipped by default).
- `KB_SMOKE_KEEP=1`: Retain temporary directories when running `scripts/live_smoke.sh`.
- `ARTEX_KB_URL`, `ARTEX_KB_TOKEN`: Used by the external Go contract test `TestKBCyberKBRemoteMCP` (both must be set, otherwise the test skips; tokens are never printed on failure).

---

## Step-by-Step Usage Tutorial

First, inject your SiliconFlow API key into your current shell session without printing or committing it:

**Linux / macOS:**

```bash
export SILICONFLOW_API_KEY="<your-siliconflow-api-key>"
```

**Windows PowerShell:**

```powershell
$env:SILICONFLOW_API_KEY = "<your-siliconflow-api-key>"
```

### 1. Snapshot the Upstream Bucket

Paginates the read-only Hugging Face bucket tree (`Vyber07/Cybersecurity-data`), resolves the files registered in `sources.toml`, and writes `<work-dir>/runs/<run-id>/snapshot.json` and `run.json` without downloading file contents. Automatically falls back to `https://hf-mirror.com` if direct access fails.

```bash
uv run cyberkb snapshot --work-dir <work-dir> --run-id <run-id>
```

### 2. Ingest, Clean, Chunk, and Embed

Streams source files, adapts and cleans records, quarantines invalid rows, chunks text using the `BAAI/bge-m3` tokenizer, generates embeddings via SiliconFlow, and writes `shards/`, `report.json`, `manifest_input.json`, and an atomic checkpoint.

```bash
uv run cyberkb ingest --work-dir <work-dir> --run-id <run-id>
```

To resume after an interruption, re-run the same command (or pass `--resume <work-dir>/runs/<run-id>`). Already-committed shards are skipped automatically.

For a quick observation run (limited chunks/sources):

```bash
uv run cyberkb ingest --work-dir <work-dir> --run-id <run-id> \
  --max-chunks 1000 --max-sources 3
```

> **Important:** Using `--max-chunks` or `--max-sources` against the full default `sources.toml` stops early and marks the run as `partial_run=true`. `pack` refuses partial runs. To produce a packable run, remove the limits (so the run completes naturally) or use a smaller registry file.

### 3. Pack, Validate, and Archive

Only runs with `completed=true` and `partial_run=false` can be packed.

```bash
# Assemble <out-dir>/kb-<kb_version>/
uv run cyberkb pack \
  --run-dir <work-dir>/runs/<run-id> \
  --out-dir <out-dir> \
  --version <kb_version>

# Full integrity check including SHA-256 checksums
uv run cyberkb validate --package <out-dir>/kb-<kb_version> --full

# Create deterministic .tar.zst archive and accompanying .sha256 file
uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('<out-dir>/kb-<kb_version>'), Path('<out-dir>/kb-<kb_version>.tar.zst'), level=3)"
```

Verify the generated archive checksum:

```bash
sha256sum -c <out-dir>/kb-<kb_version>.tar.zst.sha256
```

### 4. Install or Activate a Package

Install a verified archive into a runtime data directory (verifies tarball SHA-256, safely extracts into `packages/.incoming-*`, runs `validate_package(full=True)`, moves to `packages/<version>`, and atomically updates `current.json`):

```bash
uv run cyberkb install-package \
  <out-dir>/kb-<kb_version>.tar.zst \
  --sha256 <out-dir>/kb-<kb_version>.tar.zst.sha256 \
  --data-dir <data-dir>
```

If any step fails, the incoming directory is cleaned up and `current.json` remains unchanged.

To roll back or switch to an already-installed version without copying files:

```bash
uv run cyberkb activate --data-dir <data-dir> --version <previous-version>
```

### 5. Run the MCP Server

Generate a random Bearer token of at least 32 characters (do not print or commit it) and start the server:

```bash
export KB_DATA_DIR="<data-dir>"
# Or point directly to a single unpacked package directory:
# export KB_PACKAGE_DIR="<out-dir>/kb-<kb_version>"
export KB_PORT="8080"
export KB_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"

uv run cyberkb serve
```

Verify health in another terminal (anonymous endpoint):

```bash
curl -s http://127.0.0.1:8080/healthz
# Expected: {"status":"ok","kb_version":"<kb_version>","ready":true}
```

All other endpoints (including `/mcp`) require `Authorization: Bearer <KB_AUTH_TOKEN>`.

### 6. Windows PowerShell End-to-End Example

```powershell
$env:PYTHONUTF8 = "1"
# Ensure $env:SILICONFLOW_API_KEY is already set in this session

$tmp = Join-Path $env:TEMP ("cyberkb-smoke-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$work = Join-Path $tmp "work"
$out = Join-Path $tmp "packages"
$version = "smoke-" + (Get-Date -Format "yyyyMMddHHmmss")

uv run cyberkb snapshot --work-dir $work --run-id smoke
uv run cyberkb ingest   --work-dir $work --run-id smoke --max-chunks 1000 --max-sources 3

# Only pack when the run has completed=true and partial_run=false:
uv run cyberkb pack --run-dir "$work/runs/smoke" --out-dir $out --version $version
uv run cyberkb validate --package "$out/kb-$version" --full
uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path(r'$out/kb-$version'), Path(r'$out/kb-$version.tar.zst'), level=3)"

$env:KB_DATA_DIR = $tmp
$env:KB_PACKAGE_DIR = "$out/kb-$version"
$env:KB_PORT = "18080"
$env:KB_AUTH_TOKEN = -join (1..32 | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })

uv run cyberkb serve
# In a second terminal: curl.exe -s http://127.0.0.1:18080/healthz
```

---

## Utility Scripts

### Live Smoke Test (`scripts/live_smoke.sh`)

Run on Linux, macOS, or WSL (requires `pkill`/`pgrep` for process-tree cleanup; Windows Git Bash/MSYS/Cygwin exits with code `2` intentionally):

```bash
export SILICONFLOW_API_KEY="<operator-injected>"
bash scripts/live_smoke.sh
```

What it does inside a temporary `mktemp -d` directory (`set -euo pipefail`):
1. Builds a small temporary registry containing 3 authoritative MITRE sources from `sources.toml`.
2. Runs `snapshot` → `ingest --max-chunks 1000 --max-sources 3`.
3. Checks `report.json`; if `partial_run=true`, resumes `ingest` without limits until `completed=true` and `partial_run=false`.
4. Runs `pack` → `validate --full`.
5. Starts `uv run python -m cyberkb serve` in the background with a random 48-hex-char `KB_AUTH_TOKEN` on an ephemeral free port.
6. Polls `/healthz` (up to 90s) until `ready=true` and `kb_version` matches.
7. Runs a Python MCP client verifying `initialize`, `tools/list` (asserts all 5 tools), `kb_stats`, and `kb_search`.
8. Cleans up the server process tree and removes the temp directory (set `KB_SMOKE_KEEP=1` to keep it for debugging).

Secrets are never printed or written to the repository. Syntax check on Windows/Linux: `bash -n scripts/live_smoke.sh`.

### Vector Search Benchmark (`scripts/bench_vector_search.py`)

```bash
uv run python scripts/bench_vector_search.py --rows 900000 --dim 1024

# Quick self-check:
uv run python scripts/bench_vector_search.py --rows 20000 --dim 1024 --queries 20
```

Options:
- `--rows` (default `900000`)
- `--dim` (default `1024`)
- `--block-rows` (default `32768`)
- `--queries` (default `100`)
- `--top-k` (default `50`)
- `--seed` (default `0`)

Before importing `numpy` or `cyberkb`, the script forces `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `BLIS_NUM_THREADS` to `"1"` to guarantee single-threaded `block @ q` execution (reported in `thread_env`). It creates a temporary memory-mapped matrix of random L2-normalized `float32` vectors, runs 1 warmup plus `--queries` searches, and prints JSON metrics (`rows`, `dim`, `block_rows`, `queries`, `top_k`, `fill_s`, `min_ms`, `p50_ms`, `p95_ms`, `max_ms`, `peak_rss_mb`, `rss_method`, `platform`, `thread_env`).

At `--rows 900000 --dim 1024`, approximately `3.7 GB` (`3.43 GiB`) of temporary disk space is required and released on exit. Run this on your target deployment environment before go-live to confirm acceptable p95 latency and peak RSS.

---

## CLI Command Reference

| Subcommand | Arguments | Description |
| --- | --- | --- |
| `snapshot` | `--work-dir` (req), `--run-id` (req), `[--sources sources.toml]`, `[--repo-id Vyber07/Cybersecurity-data]`, `[--base-url URL ...]` | Paginates the bucket tree, resolves registered files, and writes `snapshot.json` and `run.json` without downloading bodies. Falls back to `https://hf-mirror.com` on direct failure. |
| `ingest` | `--work-dir` `--run-id` or `--resume <run-dir>`; `[--sources sources.toml]`, `[--free-tpm N]`, `[--pro-tpm N]`, `[--max-chunks N]`, `[--max-sources N]`, `[--base-url URL ...]` | Streams, adapts, cleans, chunks, and embeds data; writes `shards/`, `report.json`, `manifest_input.json`, and atomic checkpoints. Re-running resumes automatically. |
| `pack` | `--run-dir`, `--out-dir`, `--version`, `[--sources sources.toml]` | Accepts only `completed=true` and `partial_run=false` runs; builds `<out-dir>/kb-<version>/` and validates it. |
| `validate` | `--package` (req), `[--full]` | Always validates package layout, manifest, row counts, FTS consistency, referential integrity, and sampled vectors/norms. `--full` also verifies SHA-256 digests of `chunks.sqlite` and `vectors.f32`. |
| `install-package` | `TAR` (positional), `--sha256 FILE`, `--data-dir DIR` | Verifies tarball SHA-256 → extracts to `packages/.incoming-*` → runs `validate_package(full=True)` → moves to `packages/<version>` → atomically updates `current.json`. |
| `activate` | `--data-dir DIR`, `--version VERSION` | Atomically rewrites `current.json` to point to `packages/<version>` for rollback without copying files. |
| `serve` | None (uses environment variables) | Loads the active package and listens on `0.0.0.0:${KB_PORT:-8080}`. `/healthz` is anonymous; all other paths require Bearer auth. |
| `eval` | `--package P`, `--queries Q`, `--report R`, `[--require-healthy]` | Runs retrieval evaluation against a JSONL query file and writes an atomic JSON report. |

---

## Evaluation (`cyberkb eval`)

`run_eval(kb, queries_path, report_path)` runs `kb.search(query, top_k=8)` for each query in a UTF-8 JSONL file and atomically writes a JSON report. Reports never contain document bodies, raw query text, raw titles, or credentials.

### Input JSONL Format

One JSON object per line (blank lines are skipped):

```json
{"qid": 0, "query": "<query text>", "targets": ["<parent_id>", "..."], "qtype": "qa"}
```

- `qid`: unique, non-empty string or non-bool integer.
- `query`: non-empty string.
- `targets`: list of strings (may be `[]`, counted as a miss).
- `qtype`: optional; defaults/`null` normalize to `"unspecified"`.

Malformed JSON, missing fields, wrong types, duplicate `qid`, or empty files raise `EvalInputError` (exit code `1`, no report written). Unknown target IDs do not fail evaluation; they are counted in `unknown_targets` and excluded from hit calculations.

### Metrics

| Metric | Definition |
| --- | --- |
| strict `hit@1` / `hit@8` | Any of the top 1 / top 8 returned hits has `parent_id` in `targets`. |
| `title_hit@1` / `title_hit@8` | Normalized hit title matches any normalized known target title (lowercase, `_` → space, collapsed whitespace, trimmed; exact match, or substring match when **both** lengths are `>= 12`). |
| `degraded_rate` | Fraction of queries containing at least one `degraded` code. |
| `p50_ms` / `p95_ms` | Latency in ms around `kb.search(query, top_k=8)` using nearest-rank percentile (`ceil(p/100 * n)`, 1-based, no interpolation). |
| `unknown_targets` | Total unique unknown `parent_id` entries across query targets. |

### Report Schema (`schema_version=1`)

Top-level fields: `schema_version`, `kb_version`, `queries_file`, `top_k`, `metric_definitions`, `title_substring_min_len`, `overall`, `by_qtype`, `gate`, and `queries`.

- `overall` and each `by_qtype` entry include: `n`, `hit@1`, `hit@8`, `title_hit@1`, `title_hit@8`, `degraded_rate`, `p50_ms`, `p95_ms`, `unknown_targets`.
- `gate` includes: `min_hit_at_8` (`0.70`), `hit_at_8`, `hit_at_8_pass`, `degraded_queries`, `degraded_pass`, `healthy`.
- Each `queries[i]` includes: `qid`, `qtype`, `strict_rank`, `title_rank`, `hit@1`, `hit@8`, `title_hit@1`, `title_hit@8`, `degraded`, `degraded_flag`, `latency_ms`, `n_targets`, `unknown_targets`, and `hits` (`rank`, `chunk_id`, `parent_id`, `source_id`, `kind`, `score`, `rerank_score`, `authority`, `synthetic`).

### Healthy Gate (`--require-healthy`)

The report is **always written first**. With `--require-healthy`, the CLI exits `1` if `healthy` is `false`, where:

```text
healthy = (degraded_queries == 0) AND (raw strict hit@8 >= 0.70)
```

Without `--require-healthy`, evaluation exits `0` even if degraded or below threshold.

```bash
uv run cyberkb eval \
  --package <out-dir>/kb-<kb_version> \
  --queries <queries.jsonl> \
  --report <report.json> \
  --require-healthy
```

---

## Fixed Contracts

| Item | Fixed Value |
| --- | --- |
| Index Embedding | SiliconFlow only; free `BAAI/bge-m3`, Pro `Pro/BAAI/bge-m3`; dimension `1024`; requests omit `dimensions`, use `encoding_format="base64"`, client L2 normalization; free/Pro switching requires no index rebuild |
| Rerank | SiliconFlow only; free `BAAI/bge-reranker-v2-m3`, Pro `Pro/BAAI/bge-reranker-v2-m3`; query time only |
| Pricing Constants (`PRICE_CNY_PER_M`) | Free `0.0`; Pro embedding and Pro rerank `0.07` CNY / 1M tokens each (verify actual charges in the SiliconFlow console) |
| Ingest TPM | Free default `600_000` (`--free-tpm`), Pro `1_000_000` (`--pro-tpm`); token bucket rate limiting |
| Batch Size & Timeouts | Embedding batch `<= 64` texts and `<= 22,000` estimated tokens; ingest timeout `60s`; query free embed timeout `3s`, rerank timeout `4s` |
| Ingest Retry & Fallback | Pro preferred; Pro 429 cools down `65s` (or `Retry-After` if larger) and falls back to free immediately; Pro 5xx/timeout/network cools down `15s` before fallback; quota/balance exhaustion (402/403, error codes 30001/30002, or insufficient balance message) skips Pro globally for 1 hour; 400/401/404 do not retry or switch; free fallback failure bubbles up to ingest retry |
| Query Retry & Fallback | Pro preferred; on Pro failure, try free once (same timeout), then degrade; Pro 429 skips Pro for that capability for `60s`; quota exhaustion skips Pro globally for `1h`; free 429 skips free for `60s` without long backoff |
| Chunking Tokenizer | `BAAI/bge-m3`; target `400`, min `300`, max `450` (final chunk may be `30-449`), overlap `12%` of previous chunk (`10%-15%`); boundary priority: paragraph > diff hunk > line > sentence > hard cut |
| Routing & Authority Weights | `authoritative=1.0`, `curated=0.85`, `community=0.65`, `synthetic=0.5`; `synthetic=true` corresponds only to `route=synthetic` |
| Retrieval | Dense top-50 + BM25 top-50 → RRF (`k=60`, weighted by authority) top-50 → Rerank (`top_n=min(50, len)`) → `relevance * authority` → deduplicate by parent → top `k` (default `8`, server `1-20`) |
| Evaluation Gate | `REQUIRE_HEALTHY_MIN_HIT_AT_8 = 0.70` in `src/cyberkb/eval.py` |
| Runtime Package | Read-only, immutable, versioned; atomic `current.json` updates; failed installs never move the pointer; runtime mounts `/data/kb:ro` only |

---

## Index Package Format

Packages generated by `pack` use directory names matching `kb-<version>` (`[A-Za-z0-9][A-Za-z0-9._-]{0,63}`):

| File | Contents |
| --- | --- |
| `chunks.sqlite` | Tables: `meta` (`schema_version`, `kb_version`, embedding/chunking config), `sources`, `parents` (`parent_id`, `source_id`, `kind`, `title`, `metadata`, `content`, `n_chunks`), `chunks` (`id`, `parent_id`, `source_id`, `kind`, `title`, `content`, `token_count`, `chunk_index`, `authority`, `synthetic`), and FTS5 virtual table `chunks_fts` (`unicode61 remove_diacritics 2`, external content). |
| `vectors.f32` | Little-endian `float32` matrix of shape `(chunks, 1024)`, L2-normalized; row order matches `chunks.id` 1:1. |
| `manifest.json` | `schema_version=1`, `kb_version`, `created_at`, `bucket{repo_id, listed_at}`, `embedding{...}`, `rerank{...}`, `chunking{...}`, `files[]`, `counts`, `checksums{chunks.sqlite, vectors.f32}`. |
| `manifest.sha256` | `<sha256 of manifest.json>  manifest.json` |

Archives created by `cyberkb.package.create_archive(package_dir, out_tar, level=3)` produce deterministic USTAR `zstd`-compressed tarballs (`kb-<version>.tar.zst`) rooted at `kb-<version>`, plus a companion `kb-<version>.tar.zst.sha256`. Repeated archival of the same package yields the exact same digest.

---

## ARTEX Integration & Rollback

ARTEX integrates using its existing remote MCP support with no Go code changes. Save the `cyberkb` MCP record via the UI or `POST /api/mcp` (`env` maps to HTTP headers sent to `/mcp`):

```json
{
  "name": "cyberkb",
  "transport": "http",
  "url": "https://<altare-host>/mcp",
  "env": {"Authorization": "Bearer <KB_AUTH_TOKEN>"},
  "enabled": true
}
```

Enable `cyberkb` in the Agent visibility settings so the `cyber-kb` skill (`docs/cyber-kb/SKILL.md`) unlocks all 5 MCP tools: `kb_search`, `kb_get`, `kb_bug`, `kb_list_sources`, and `kb_stats`.

> **Transport Security:** Access across the public internet must terminate TLS/HTTPS via the Altare platform or a reverse proxy. Never send Bearer tokens over plain HTTP in production.

To roll back, run `cyberkb activate --data-dir /data/kb --version <previous>` inside the maintenance container and restart the App. No changes to ARTEX's MCP URL or token configuration are required.

---

## Cost, Time, and Storage Estimates

| Item | Estimate |
| --- | --- |
| Full embedded tokens | ~430–500M (measured ~1.8 tokens/word) |
| Full chunks | ~800k–900k |
| Free tier (`600k` tokens/min) | ~12–14 hours (resumable) |
| Pro tier (`1M` tokens/min) | ~7–8 hours |
| Default Pro-first (Pro `1M` TPM, falls back to free on 429/error/quota) | ~7–8 hours; ~30–35 CNY at `0.07` CNY/1M tokens if fully on Pro |
| `vectors.f32` (900k x 1024 x 4 B) | ~3.5 GB |
| `chunks.sqlite` | ~5–8 GB |
| Compressed archive `kb-<version>.tar.zst` | ~5–8 GB |
| Runtime active version | ~10–12 GB |
| Upgrade peak (retaining previous version) | ~35–45 GB (initial install ~15–20 GB; Colab Drive >= 25 GB recommended) |

Cost and duration figures are estimates derived from local tests and constants, not billing guarantees. Check `report.json` (`tokens_by_model`, `models_used`, `cost_cny`) and the SiliconFlow console for actual usage, and verify available disk space with `df -h` before deployment.

---

## Verified Facts & Unverified Items

### Verified

- **Free embedding steady state:** ~600,254 tokens/min over 5 minutes (`--free-tpm 600k`), 0 errors, 0 HTTP 429s. Raising to ~1.1M tokens/min triggered periodic 429s (2 in 5 minutes; ~742,065 effective tokens/min including 65s cooldowns).
- **Pro embedding steady state:** ~1,002,138 tokens/min over 5 minutes, 0 errors, 0 HTTP 429s.
- **Free vs. Pro vector parity:** Cosine similarity ~0.99994–0.99996 (same magnitude as repeated calls to the same model), confirming no rebuild is needed when switching tiers.
- **40-query retrieval test (7,600 chunks / 7,484 parents):** Rerank mode achieved strict `hit@1 = 0.625`, strict `hit@8 = 0.70`, `title_hit@1 = 0.85`, `title_hit@8 = 1.0`. (`0.70` is the baseline for `REQUIRE_HEALTHY_MIN_HIT_AT_8`.)
- **Query latency breakdown (40-query test, seconds):** `query_embed` p50 `0.174` / p95 `0.251`; `dense_search_ft_dot` p50 `0.001` / p95 `0.001`; `bm25_sqlite` p50 `0.002` / p95 `0.004`; `rerank_api` p50 `0.804` / p95 `1.261` (mean `0.865`).
- **900k-vector benchmark (2026-12-25, Windows single-threaded, `--rows 900000 --dim 1024 --queries 100 --top-k 50`):** fill `11.255 s`; min `138.25 ms`, p50 `149.812 ms`, p95 `157.079 ms`, max `165.415 ms`; peak RSS `3692.1 MB` (`psapi`). Workstation figure; does not substitute for target container benchmarking.
- **Small-scale end-to-end acceptance (2026-12-25, Windows native):** 3 MITRE sources (297 chunks, 31,708 tokens, free `BAAI/bge-m3`) passed `snapshot` → `ingest` → `pack` → `validate --full` → `create_archive` → `serve` + `/healthz` → Python MCP client (5 tools, 0 degradations) → Go `TestKBCyberKBRemoteMCP` PASS → `eval --require-healthy` (10 queries, strict `hit@1`/`hit@8 = 1.0`, `degraded_rate = 0.0`, p50 `689.07 ms` / p95 `842.93 ms`, `healthy = true`).
- **Offline test suite:** Covers evaluation metrics/gates/leak prevention, packaging/validation, fallback paths, MCP authentication, and all 5 MCP tools.

### Unverified / Follow-Up Monitoring

- Exact Pro model TPM ceiling (verified stable up to `1.0M` tokens/min).
- Actual dense latency and RSS for 800k–900k chunks inside the target Altare container (re-run `bench_vector_search.py --rows 900000 --dim 1024` in the deployment environment).
- Multi-hour continuous `ingest` stability (longest stress test so far is 5 minutes; monitor Colab disconnects and resumes).
- Live SiliconFlow outage/timeout fallback drills (currently covered with fake routers / local stubs).
- Actual account balance and rate-limit tier (`/v1/user/info` returns HTTP 410; check manually in the SiliconFlow console).
- Full 900k-chunk final package size, build duration, and billing cost.
- Actual U3 persistent volume capacity and UID `10001` write permissions (verify via `df -h` before first install).

---

## Related Documentation

- [`colab/README.md`](colab/README.md): Step-by-step Colab build checklist (mounting Drive, secrets injection, snapshot/ingest/resume, packing, archival, and Drive → U3 transfer).
- [`deploy/README.md`](deploy/README.md): Container image publishing, Drive → U3 staging transfer, maintenance container installation/rollback, and Altare App configuration.
- [`docs/cyber-kb/SKILL.md`](docs/cyber-kb/SKILL.md): ARTEX `cyber-kb` skill contract (tool usage rules and untrusted-content handling).
