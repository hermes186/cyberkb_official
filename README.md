# CyberKB — Cybersecurity Knowledge Base RAG & MCP Server

CyberKB is a standalone Python 3.12 tool (managed with `uv`) that turns cybersecurity datasets registered in `sources.toml` into immutable, versioned retrieval index packages and serves them over **MCP Streamable HTTP with Bearer authentication**. Any MCP-compatible client or AI agent can connect to it to search and inspect structured security knowledge.

> **Security Note:** Always supply API keys and auth tokens through environment variables or a secret manager. Never commit real credentials into the repository, logs, or configs.

---

## Dataset Source & Attribution

**Upstream Dataset Source:** [`https://huggingface.co/buckets/Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data)

To avoid intellectual property and licensing disputes, please note the following:

- **Third-Party Ownership:** CyberKB does **not** own, create, host, or redistribute the underlying cybersecurity datasets. All raw dataset files are fetched externally from the read-only Hugging Face bucket [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data).
- **Attribution & Rights:** All copyrights, trademarks, and database rights in the original data remain with their respective upstream authors, maintainers, and publishers.
- **No Bundled Data:** This repository contains source code, schemas, and registry metadata (`sources.toml`) only. No raw dataset files or pre-built index packages are stored here.
- **User Responsibility:** Before ingesting, deploying, publishing, or commercially using any derived index package, users are responsible for verifying and complying with the applicable license terms, usage restrictions, and attribution requirements of [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data) and each individual upstream dataset listed in `sources.toml`.
- **Takedown / Corrections:** If you are a rights holder with concerns about any source reference in `sources.toml`, please contact the repository maintainers for prompt review or removal.

---

## Features

- **Resumable Build Pipeline:** Snapshots upstream file metadata (`xet_hash` + size), streams and cleans records, quarantines malformed rows, chunks text with the `BAAI/bge-m3` tokenizer, and persists atomic checkpoints for safe resume.
- **Hybrid Retrieval + Reranking:** Combines memory-mapped dense vector search (`float32` dot product) with SQLite FTS5 BM25 via authority-weighted Reciprocal Rank Fusion (RRF, `k=60`), followed by cross-encoder reranking and parent-level deduplication.
- **Graceful Degradation:** Automatically falls back if embedding or reranking is temporarily unavailable and reports degradation codes alongside search results.
- **Immutable Versioned Packages:** Packs `chunks.sqlite`, `vectors.f32`, `manifest.json`, and `manifest.sha256` into deterministic `.tar.zst` archives with atomic `current.json` pointer switching and one-command rollback.
- **Standard MCP Interface:** Exposes 5 tools over stateless Streamable HTTP (`/mcp`) with Bearer token auth, plus an anonymous `/healthz` endpoint:
  - `kb_search` — Hybrid search across chunks
  - `kb_get` — Fetch full parent document context
  - `kb_bug` — Direct lookup for defect records (e.g., ARVO / OSS-Fuzz IDs)
  - `kb_list_sources` — List indexed sources in the active package
  - `kb_stats` — Report active version, counts, and runtime stats

---

## Architecture

```text
  Upstream HF Bucket (read-only)
  (sources.toml + xet_hash pin)
        │
        ▼
  [Build Pipeline]
  snapshot ──► ingest (adapt / clean / chunk / embed, resumable checkpoint)
        │
        ▼
  pack ──► kb-<version>/  (chunks.sqlite + vectors.f32 + manifest.json + manifest.sha256)
        │
        ├── validate --full
        └── create_archive ──► kb-<version>.tar.zst (+ .sha256)
                                     │
                                     ▼
  [Runtime]
  install-package ──► <data-dir>/packages/<version>/ + atomic current.json
        │
        ▼
  cyberkb serve ──► /healthz (anonymous)
                └─► /mcp (Bearer auth, Streamable HTTP JSON)
                      kb_search · kb_get · kb_bug · kb_list_sources · kb_stats
        ▲
        │ Authorization: Bearer <KB_AUTH_TOKEN>
  Any MCP-Compatible Client / Agent
```

---

## Prerequisites

- **Python:** `3.12` (`>=3.12,<3.13`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Embedding & Rerank API Key:** The current default implementation uses an API key supplied via `SILICONFLOW_API_KEY` for `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3` reranking. It is required for `ingest`, `serve`, and `eval`, and not needed for `snapshot`, `pack`, `validate`, `install-package`, or `activate`. To use a different provider or self-hosted endpoint, adapt the router module under `src/cyberkb/`.
- **Optional:** Docker (`linux/amd64`) for containerized deployment, and WSL / Linux / macOS `bash` if running `scripts/live_smoke.sh`.

---

## Installation

### 1. Install `uv`

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and Install Dependencies

```bash
git clone <repo-url> cyberkb
cd cyberkb
uv sync --frozen
```

### 3. Verify Installation

Run the offline unit test suite:

```bash
uv run pytest -q
```

Confirm the CLI entry point works:

```bash
uv run cyberkb --help
# Or:
uv run python -m cyberkb --help
```

> **Windows Tip:** In Windows PowerShell 5.1, set `$env:PYTHONUTF8 = '1'` before running Python commands that handle UTF-8 text.

---

## Environment Variables

| Variable | Used By | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `SILICONFLOW_API_KEY` | `ingest`, `serve`, `eval` | Yes (non-empty) | — | API key for the default embedding/rerank backend (`src/cyberkb/siliconflow.py`). Logs only print masked summaries. |
| `KB_AUTH_TOKEN` | `serve` | Yes (length ≥ 32) | — | Bearer token for `/mcp`, compared using `hmac.compare_digest`. Must be sent in the `Authorization: Bearer <token>` header. |
| `KB_PORT` | `serve` | No | `8080` | Listening port (`1-65535`). |
| `KB_DATA_DIR` | `serve` | No | `/data/kb` | Runtime directory holding `current.json` and `packages/<version>/`. (`install-package` and `activate` take `--data-dir` explicitly.) |
| `KB_PACKAGE_DIR` | `serve` | No | Unset | Explicit path to an unpacked package directory. Overrides `current.json` when set (useful for local debugging). |

**Exit Codes:** `0` success · `1` runtime, checksum, input, I/O, or evaluation gate failure · `2` environment, configuration, or argument error.

---

## Step-by-Step Usage Tutorial

Export your API key in the current shell session (do not hardcode it in scripts or commit it):

**Linux / macOS:**

```bash
export SILICONFLOW_API_KEY="<your-api-key>"
```

**Windows PowerShell:**

```powershell
$env:SILICONFLOW_API_KEY = "<your-api-key>"
```

### 1. Snapshot Upstream Metadata

Lists the bucket tree, resolves files defined in `sources.toml`, and writes `<work-dir>/runs/<run-id>/snapshot.json` and `run.json` without downloading raw bodies. Falls back to `https://hf-mirror.com` automatically if direct access fails.

```bash
uv run cyberkb snapshot --work-dir <work-dir> --run-id <run-id>
```

### 2. Ingest, Clean, Chunk, and Embed

Streams source files, adapts and cleans records, chunks text with `BAAI/bge-m3` tokenizer, computes 1024-d L2-normalized embeddings, and writes shards, `report.json`, `manifest_input.json`, and an atomic checkpoint:

```bash
uv run cyberkb ingest --work-dir <work-dir> --run-id <run-id>
```

To resume after an interruption, re-run the same command (or pass `--resume <work-dir>/runs/<run-id>`). Already-committed shards are skipped.

For a quick bounded test run:

```bash
uv run cyberkb ingest --work-dir <work-dir> --run-id <run-id> \
  --max-chunks 1000 --max-sources 3
```

> **Note:** Stopping early with `--max-chunks` or `--max-sources` against the full `sources.toml` marks the run as `partial_run=true`. `pack` only accepts complete runs (`completed=true` and `partial_run=false`).

### 3. Pack, Validate, and Archive

```bash
# Build <out-dir>/kb-<kb_version>/
uv run cyberkb pack \
  --run-dir <work-dir>/runs/<run-id> \
  --out-dir <out-dir> \
  --version <kb_version>

# Verify schema, counts, FTS consistency, vectors, and SHA-256 checksums
uv run cyberkb validate --package <out-dir>/kb-<kb_version> --full

# Create deterministic .tar.zst archive and companion .sha256 file
uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('<out-dir>/kb-<kb_version>'), Path('<out-dir>/kb-<kb_version>.tar.zst'), level=3)"
sha256sum -c <out-dir>/kb-<kb_version>.tar.zst.sha256
```

### 4. Install or Roll Back a Package

Install a verified archive into a runtime data directory. This checks the tarball SHA-256, safely extracts into `packages/.incoming-*`, runs full validation, moves into `packages/<version>`, and atomically updates `current.json`:

```bash
uv run cyberkb install-package \
  <out-dir>/kb-<kb_version>.tar.zst \
  --sha256 <out-dir>/kb-<kb_version>.tar.zst.sha256 \
  --data-dir <data-dir>
```

If any step fails, the incoming directory is removed and `current.json` stays untouched.

To switch or roll back to another installed version without copying files:

```bash
uv run cyberkb activate --data-dir <data-dir> --version <previous-version>
```

### 5. Start the MCP Server

Generate a random Bearer token of at least 32 characters and start the server:

```bash
export KB_DATA_DIR="<data-dir>"
# Or point directly to a single unpacked package:
# export KB_PACKAGE_DIR="<out-dir>/kb-<kb_version>"
export KB_PORT="8080"
export KB_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"

uv run cyberkb serve
```

Verify health from another terminal:

```bash
curl -s http://127.0.0.1:8080/healthz
# Expected: {"status":"ok","kb_version":"<kb_version>","ready":true}
```

### 6. Connect an MCP Client

Configure any MCP client that supports Streamable HTTP with Bearer authentication:

```json
{
  "name": "cyberkb",
  "transport": "http",
  "url": "https://<your-host>/mcp",
  "headers": {
    "Authorization": "Bearer <KB_AUTH_TOKEN>"
  }
}
```

> Always terminate TLS/HTTPS in front of the server when exposing it over a network. Never transmit Bearer tokens over plain HTTP in production.

### 7. Windows PowerShell Quick Example

```powershell
$env:PYTHONUTF8 = "1"
# Ensure $env:SILICONFLOW_API_KEY is already set

$tmp = Join-Path $env:TEMP ("cyberkb-smoke-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$work = Join-Path $tmp "work"
$out = Join-Path $tmp "packages"
$version = "smoke-" + (Get-Date -Format "yyyyMMddHHmmss")

uv run cyberkb snapshot --work-dir $work --run-id smoke
uv run cyberkb ingest   --work-dir $work --run-id smoke --max-chunks 1000 --max-sources 3
uv run cyberkb pack     --run-dir "$work/runs/smoke" --out-dir $out --version $version
uv run cyberkb validate --package "$out/kb-$version" --full

$env:KB_DATA_DIR = $tmp
$env:KB_PACKAGE_DIR = "$out/kb-$version"
$env:KB_PORT = "18080"
$env:KB_AUTH_TOKEN = -join (1..32 | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })

uv run cyberkb serve
# In another terminal: curl.exe -s http://127.0.0.1:18080/healthz
```

---

## Docker Deployment

Build the `linux/amd64` container image from the repository root:

```bash
docker build --platform linux/amd64 -t cyberkb:latest .
```

Run the server with the runtime data directory mounted **read-only**:

```bash
docker run -d --name cyberkb \
  -p 8080:8080 \
  -e KB_DATA_DIR=/data/kb \
  -e KB_PORT=8080 \
  -e KB_AUTH_TOKEN="<32+ char token>" \
  -e SILICONFLOW_API_KEY="<your-api-key>" \
  -v /path/to/runtime:/data/kb:ro \
  cyberkb:latest
```

The container runs as non-root UID `10001`, exposes port `8080`, and defines a `HEALTHCHECK` against `/healthz`. When installing or rolling back packages with the same image, override `--entrypoint cyberkb` and mount `/data/kb` read-write for the duration of the maintenance command, then restart the server container.

For full production deployment instructions—registry publishing and digest pinning, persistent volume layout, staging transfers, SHA-256 verification, HTTPS reverse proxying (Caddy/Nginx), Docker Compose, upgrades, rollback, and troubleshooting—see the **[Cloud Container Deployment Guide (`deploy/README.md`)](deploy/README.md)**.

---

## CLI Command Reference

| Subcommand | Arguments | Description |
| --- | --- | --- |
| `snapshot` | `--work-dir`, `--run-id`, `[--sources sources.toml]`, `[--repo-id Vyber07/Cybersecurity-data]`, `[--base-url URL ...]` | Paginates bucket tree and writes `snapshot.json` and `run.json` without downloading bodies. |
| `ingest` | `--work-dir` `--run-id` or `--resume <run-dir>`; `[--sources]`, `[--max-chunks N]`, `[--max-sources N]`, `[--base-url URL ...]` | Streams, adapts, cleans, chunks, and embeds data with resumable checkpoints. |
| `pack` | `--run-dir`, `--out-dir`, `--version`, `[--sources]` | Assembles and validates `<out-dir>/kb-<version>/` from a completed, non-partial run. |
| `validate` | `--package`, `[--full]` | Validates structure, manifest, row counts, FTS consistency, and vectors. `--full` also checks SHA-256 digests. |
| `install-package` | `TAR`, `--sha256 FILE`, `--data-dir DIR` | Verifies checksum, safely extracts, validates, installs, and atomically updates `current.json`. |
| `activate` | `--data-dir DIR`, `--version VERSION` | Atomically repoints `current.json` to an existing installed version for rollback. |
| `serve` | None (uses environment variables) | Serves `/healthz` (anonymous) and `/mcp` (Bearer auth). |
| `eval` | `--package P`, `--queries Q`, `--report R`, `[--require-healthy]` | Evaluates retrieval quality against a JSONL query set and writes a redacted JSON report. |

---

## Evaluation (`cyberkb eval`)

Prepare a UTF-8 JSONL file (one object per line):

```json
{"qid": 0, "query": "<query text>", "targets": ["<parent_id>", "..."], "qtype": "qa"}
```

Run evaluation:

```bash
uv run cyberkb eval \
  --package <out-dir>/kb-<kb_version> \
  --queries <queries.jsonl> \
  --report <report.json> \
  --require-healthy
```

Reports record `hit@1`, `hit@8`, `title_hit@1`, `title_hit@8`, `degraded_rate`, `p50_ms`, `p95_ms`, and `unknown_targets` without leaking raw document bodies, query text, titles, or credentials. With `--require-healthy`, the command exits `1` if any query degraded or if strict `hit@8 < 0.70` (the report is always written first).

---

## Utility Scripts

### Live Smoke Test (`scripts/live_smoke.sh`)

Runs an end-to-end check against 3 small authoritative MITRE sources in a temporary directory (Linux, macOS, or WSL only; Windows Git Bash exits `2`):

```bash
export SILICONFLOW_API_KEY="<your-api-key>"
bash scripts/live_smoke.sh
```

Set `KB_SMOKE_KEEP=1` to inspect the temporary directory afterward.

### Vector Search Benchmark (`scripts/bench_vector_search.py`)

Benchmarks single-threaded memory-mapped dot-product search latency and peak RSS:

```bash
uv run python scripts/bench_vector_search.py --rows 900000 --dim 1024
# Quick self-check:
uv run python scripts/bench_vector_search.py --rows 20000 --dim 1024 --queries 20
```

`--rows 900000 --dim 1024` requires ~3.7 GB of temporary disk space (automatically cleaned up on exit).

---

## Index Package Format

| File | Contents |
| --- | --- |
| `chunks.sqlite` | Tables `meta`, `sources`, `parents`, `chunks`, and FTS5 virtual table `chunks_fts` (`unicode61 remove_diacritics 2`). |
| `vectors.f32` | Little-endian `float32` matrix of shape `(chunks, 1024)`, L2-normalized, aligned 1:1 with `chunks.id`. |
| `manifest.json` | Package metadata (`schema_version`, `kb_version`, `created_at`, `bucket`, `embedding`, `rerank`, `chunking`, `files[]`, `counts`, `checksums`). |
| `manifest.sha256` | SHA-256 digest of `manifest.json`. |

### Default Chunking & Routing Parameters

- **Tokenizer:** `BAAI/bge-m3` (`target=400`, `min=300`, `max=450`, overlap `12%`, boundary priority: paragraph > diff hunk > line > sentence > hard cut)
- **Authority Weights:** `authoritative=1.0`, `curated=0.85`, `community=0.65`, `synthetic=0.5`
- **Retrieval:** Dense top-50 + BM25 top-50 → authority-weighted RRF (`k=60`) top-50 → Rerank → `relevance * authority` → deduplicate by parent → top `k` (default `8`, range `1-20`)

---

## Additional Documentation

- [`docs/cyber-kb/SKILL.md`](docs/cyber-kb/SKILL.md): Agent skill guide for using the 5 MCP tools and handling untrusted retrieved content.
- [`colab/README.md`](colab/README.md): Optional Google Colab build checklist.
- [`deploy/README.md`](deploy/README.md): Optional containerized deployment and operations guide.
