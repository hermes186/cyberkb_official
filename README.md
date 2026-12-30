# CyberKB — Cybersecurity Knowledge Base RAG & MCP Server

CyberKB is a standalone Python 3.12 tool (managed with `uv`) that turns cybersecurity datasets into immutable, versioned retrieval index packages and serves them over **MCP Streamable HTTP with Bearer authentication**. Any MCP-compatible client or AI agent can connect to it to search and inspect structured security knowledge.

> **Security Note:** Always supply API keys and auth tokens through environment variables or a secret manager. Never commit real credentials into the repository, logs, or container images.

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

## Cloud Container Deployment (Step-by-Step)

Deploying CyberKB as a single-replica `linux/amd64` container behind HTTPS is the recommended production path. Follow Steps 1–7 in order to go from source code to a live, authenticated MCP endpoint.

> **If you do not have an index package (`kb-<version>.tar.zst`) yet:** build one first in [Building an Index Package](#building-an-index-package-optional) (or using the [Google Colab Build Guide](colab/README.md)), then come back to Step 2.

### Deployment Architecture

```text
  [Cloud Host / Managed Container Platform]
  <storage-root>/
  ├── staging/<version>/     # Uploaded kb-<version>.tar.zst + .sha256
  └── runtime/               # Active packages + atomic current.json pointer
        ├── current.json
        └── packages/<version>/

  1. Maintenance container (--entrypoint cyberkb, runtime mounted rw)
       └── install-package / activate (validates SHA-256 + full index integrity)

  2. Service container (cyberkb serve, runtime mounted ro)
       ├── GET  /healthz  (anonymous health check)
       └── POST /mcp      (Bearer auth, behind HTTPS reverse proxy)
```

### Step 1 — Prepare Your Cloud Host & Directories

Confirm your cloud server or container platform provides:
- **`linux/amd64`** container support.
- A **persistent POSIX filesystem volume** for `runtime/` (supports atomic rename `os.replace`, `fsync`, and read-only mounts). Do **not** mount raw S3 object storage directly as `runtime/`.
- Sufficient disk space (at least **3–4×** the compressed archive size if keeping a previous version for rollback; check with `df -h`).
- Write access for **UID `10001`** on `runtime/` (the image runs as non-root UID `10001`).
- A domain or managed TLS endpoint to terminate **HTTPS** in front of port `8080`.

Create the two persistent directories on the host:

```bash
mkdir -p /srv/cyberkb/runtime /srv/cyberkb/staging
```

### Step 2 — Build & Push the Container Image (Pin by Digest)

Build from a clean commit and push to your container registry (GitHub Container Registry, Docker Hub, ECR, etc.). Never deploy `:latest` in production.

```bash
git clone <repo-url> cyberkb
cd cyberkb

# Verify the working tree is clean
git status --porcelain

# Create a commit-pinned tag
COMMIT12=$(git rev-parse --short=12 HEAD)
IMAGE="ghcr.io/<owner>/cyberkb:sha-${COMMIT12}"

# Authenticate via stdin so tokens are not saved in shell history
printf '%s' "$REGISTRY_TOKEN" | docker login ghcr.io -u <owner> --password-stdin

# Build and push linux/amd64 image
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .

# Record the immutable SHA-256 digest
docker buildx imagetools inspect "$IMAGE"
```

Save the pinned reference as `IMAGE_DIGEST="ghcr.io/<owner>/cyberkb@sha256:<digest>"` and use it for both installation and runtime.

### Step 3 — Upload & Verify Your Index Package in `staging/`

Upload **both** `kb-<version>.tar.zst` and `kb-<version>.tar.zst.sha256` to `/srv/cyberkb/staging/<version>/`:

- **Via `rsync` / SSH (VPS):**
  ```bash
  rsync -avP kb-<version>.tar.zst kb-<version>.tar.zst.sha256 \
    <user>@<host>:/srv/cyberkb/staging/<version>/
  ```
- **Via S3-compatible storage (`rclone`):**
  ```bash
  rclone copyto kb-<version>.tar.zst \
    <remote>:<bucket>/cyberkb/staging/<version>/kb-<version>.tar.zst
  rclone copyto kb-<version>.tar.zst.sha256 \
    <remote>:<bucket>/cyberkb/staging/<version>/kb-<version>.tar.zst.sha256
  ```

Always verify the archive checksum on the **target host** before installing:

```bash
docker run --rm --platform linux/amd64 --entrypoint sh \
  --workdir /staging/<version> \
  -v /srv/cyberkb/staging:/staging:ro \
  "$IMAGE_DIGEST" -c 'sha256sum -c kb-<version>.tar.zst.sha256'
```

### Step 4 — Install the Package via a Maintenance Container

Run a one-shot maintenance container using the **exact same image**, with `runtime/` mounted **read-write** and `staging/` mounted **read-only**. Only run one maintenance container at a time:

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v /srv/cyberkb/runtime:/data/kb \
  -v /srv/cyberkb/staging:/staging:ro \
  "$IMAGE_DIGEST" \
  install-package /staging/<version>/kb-<version>.tar.zst \
  --sha256 /staging/<version>/kb-<version>.tar.zst.sha256 \
  --data-dir /data/kb
```

This command verifies the tarball SHA-256, safely extracts into `runtime/packages/.incoming-*`, runs full package validation (schema, counts, FTS consistency, vector norms, and file checksums), moves the package into `runtime/packages/<version>`, and atomically updates `runtime/current.json`. If anything fails, `current.json` is never modified.

### Step 5 — Generate Secrets & Start the Service Container

Generate a strong Bearer token (at least 32 characters):

```bash
export KB_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
export SILICONFLOW_API_KEY="<your-api-key>"
```

Start the service container with `runtime/` mounted **read-only** (`:ro`) and **no** `staging/` mount. Bind to `127.0.0.1:8080:8080` so only your HTTPS reverse proxy can reach it:

**Option A — Docker CLI:**

```bash
docker run -d --name cyberkb \
  --restart unless-stopped \
  --platform linux/amd64 \
  -p 127.0.0.1:8080:8080 \
  -e KB_DATA_DIR=/data/kb \
  -e KB_PORT=8080 \
  -e KB_AUTH_TOKEN="$KB_AUTH_TOKEN" \
  -e SILICONFLOW_API_KEY="$SILICONFLOW_API_KEY" \
  -v /srv/cyberkb/runtime:/data/kb:ro \
  "$IMAGE_DIGEST"
```

**Option B — Docker Compose (`compose.yaml`):**

```yaml
services:
  cyberkb:
    image: ghcr.io/<owner>/cyberkb@sha256:<digest>
    platform: linux/amd64
    restart: unless-stopped
    ports:
      - "127.0.0.1:8080:8080"
    environment:
      KB_DATA_DIR: /data/kb
      KB_PORT: "8080"
      KB_AUTH_TOKEN: ${KB_AUTH_TOKEN}
      SILICONFLOW_API_KEY: ${SILICONFLOW_API_KEY}
    volumes:
      - /srv/cyberkb/runtime:/data/kb:ro
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]
      interval: 30s
      timeout: 5s
      retries: 3
```

Run with `docker compose up -d`.

### Step 6 — Expose `/mcp` Over HTTPS

Terminate TLS/HTTPS in front of `127.0.0.1:8080`. **Never send Bearer tokens over plain HTTP on a public network.**

**Caddy example (automatic Let's Encrypt TLS):**

```caddyfile
kb.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

**Nginx example:**

```nginx
server {
    listen 443 ssl http2;
    server_name kb.example.com;

    ssl_certificate     /etc/ssl/certs/fullchain.pem;
    ssl_certificate_key /etc/ssl/private/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
    }
}
```

### Step 7 — Verify & Connect Your MCP Client

```bash
# 1. Anonymous health check (returns version & readiness only, no secrets)
curl -s https://kb.example.com/healthz
# Expected: {"status":"ok","kb_version":"<version>","ready":true}

# 2. Confirm unauthenticated /mcp requests are rejected
curl -s -o /dev/null -w "%{http_code}\n" https://kb.example.com/mcp
# Expected: 401
```

Connect any MCP client that supports Streamable HTTP with Bearer authentication:

```json
{
  "name": "cyberkb",
  "transport": "http",
  "url": "https://kb.example.com/mcp",
  "headers": {
    "Authorization": "Bearer <KB_AUTH_TOKEN>"
  }
}
```

Verify that `tools/list` exposes `kb_search`, `kb_get`, `kb_bug`, `kb_list_sources`, and `kb_stats`, then run a test `kb_stats` and `kb_search` call.

### Upgrading & Rollback

- **Upgrade:** Upload the new archive to `/srv/cyberkb/staging/<new_version>/`, repeat Steps 3–4 (the running container keeps serving the old version during extraction), then run `docker restart cyberkb` and verify `/healthz`.
- **Rollback (zero config changes on clients):**
  ```bash
  docker run --rm --platform linux/amd64 \
    --entrypoint cyberkb \
    -v /srv/cyberkb/runtime:/data/kb \
    "$IMAGE_DIGEST" \
    activate --data-dir /data/kb --version <previous_version>
  docker restart cyberkb
  ```

For managed cloud YAML specs, permission fixes, and troubleshooting, see [`deploy/README.md`](deploy/README.md).

---

## Features

- **Resumable Build Pipeline:** Snapshots upstream file metadata (`xet_hash` + size), streams and cleans records, quarantines malformed rows, chunks text with the `BAAI/bge-m3` tokenizer, and persists atomic checkpoints for safe resume.
- **Hybrid Retrieval + Reranking:** Combines memory-mapped dense vector search (`float32` dot product) with SQLite FTS5 BM25 via authority-weighted Reciprocal Rank Fusion (RRF, `k=60`), followed by cross-encoder reranking and parent-level deduplication.
- **Graceful Degradation:** Automatically falls back if embedding or reranking is temporarily unavailable and reports degradation codes alongside search results.
- **Immutable Versioned Packages:** Deterministic `.tar.zst` archives containing `chunks.sqlite`, `vectors.f32`, `manifest.json`, and `manifest.sha256` with atomic pointer switching.
- **Standard MCP Interface:** Stateless Streamable HTTP (`/mcp`) with Bearer auth exposing `kb_search`, `kb_get`, `kb_bug`, `kb_list_sources`, and `kb_stats`.

---

## Local Installation (For Building Packages or Development)

### Prerequisites

- **Python:** `3.12` (`>=3.12,<3.13`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Embedding & Rerank API Key:** The current default backend (`src/cyberkb/siliconflow.py`) uses `SILICONFLOW_API_KEY` for `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3` reranking. It is required for `ingest`, `serve`, and `eval`, and not needed for `snapshot`, `pack`, `validate`, `install-package`, or `activate`. To use another provider or self-hosted endpoint, adapt the router module under `src/cyberkb/`.

### Install `uv` & Sync Dependencies

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Clone and verify offline tests:

```bash
git clone <repo-url> cyberkb
cd cyberkb
uv sync --frozen
uv run pytest -q
uv run cyberkb --help
```

> **Windows Tip:** In Windows PowerShell 5.1, set `$env:PYTHONUTF8 = '1'` before running Python commands that handle UTF-8 text.

---

## Building an Index Package (Optional)

Export your API key in the current shell session first (`export SILICONFLOW_API_KEY="<your-api-key>"` on Linux/macOS or `$env:SILICONFLOW_API_KEY = "<your-api-key>"` in PowerShell).

```bash
# 1. Snapshot upstream file metadata (no raw downloads; falls back to hf-mirror.com if needed)
uv run cyberkb snapshot --work-dir <work-dir> --run-id <run-id>

# 2. Stream, clean, chunk, and embed (re-run the same command to resume)
uv run cyberkb ingest --work-dir <work-dir> --run-id <run-id>

# 3. Pack, validate, and create a deterministic .tar.zst archive (+ .sha256)
uv run cyberkb pack \
  --run-dir <work-dir>/runs/<run-id> \
  --out-dir <out-dir> \
  --version <version>

uv run cyberkb validate --package <out-dir>/kb-<version> --full

uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('<out-dir>/kb-<version>'), Path('<out-dir>/kb-<version>.tar.zst'), level=3)"
sha256sum -c <out-dir>/kb-<version>.tar.zst.sha256
```

> **Note:** Using `--max-chunks` or `--max-sources` against the full `sources.toml` marks the run as `partial_run=true`. `pack` only accepts completed runs (`completed=true` and `partial_run=false`). For large builds using persistent Google Drive checkpoints, see [`colab/README.md`](colab/README.md).

---

## Environment Variables

| Variable | Used By | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `SILICONFLOW_API_KEY` | `ingest`, `serve`, `eval` | Yes (non-empty) | — | API key for the default embedding/rerank backend (`src/cyberkb/siliconflow.py`). Logs print masked summaries only. |
| `KB_AUTH_TOKEN` | `serve` | Yes (length ≥ 32) | — | Bearer token for `/mcp`, checked via `hmac.compare_digest` from the `Authorization: Bearer <token>` header. |
| `KB_PORT` | `serve` | No | `8080` | Listening port (`1-65535`). |
| `KB_DATA_DIR` | `serve` | No | `/data/kb` | Runtime directory holding `current.json` and `packages/<version>/`. (`install-package` and `activate` take `--data-dir` explicitly.) |
| `KB_PACKAGE_DIR` | `serve` | No | Unset | Explicit path to an unpacked package directory. Overrides `current.json` when set (useful for local debugging). |

**Exit Codes:** `0` success · `1` runtime, checksum, input, I/O, or evaluation gate failure · `2` environment, configuration, or argument error.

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

## Evaluation & Utility Scripts

### Evaluate Retrieval (`cyberkb eval`)

Prepare a UTF-8 JSONL file (one object per line):

```json
{"qid": 0, "query": "<query text>", "targets": ["<parent_id>", "..."], "qtype": "qa"}
```

```bash
uv run cyberkb eval \
  --package <out-dir>/kb-<version> \
  --queries <queries.jsonl> \
  --report <report.json> \
  --require-healthy
```

Reports record `hit@1`, `hit@8`, `title_hit@1`, `title_hit@8`, `degraded_rate`, `p50_ms`, `p95_ms`, and `unknown_targets` without leaking raw content, query text, titles, or credentials. With `--require-healthy`, the command exits `1` if any query degraded or strict `hit@8 < 0.70` (the report is always written first).

### Live Smoke Test & Vector Benchmark

```bash
# End-to-end smoke test (Linux / macOS / WSL only; Windows Git Bash exits 2)
export SILICONFLOW_API_KEY="<your-api-key>"
bash scripts/live_smoke.sh

# Single-threaded memory-mapped dense search benchmark
uv run python scripts/bench_vector_search.py --rows 900000 --dim 1024
# Quick self-check:
uv run python scripts/bench_vector_search.py --rows 20000 --dim 1024 --queries 20
```

`--rows 900000 --dim 1024` requires ~3.7 GB of temporary disk space (released automatically on exit).

---

## Index Package Format

| File | Contents |
| --- | --- |
| `chunks.sqlite` | Tables `meta`, `sources`, `parents`, `chunks`, and FTS5 virtual table `chunks_fts` (`unicode61 remove_diacritics 2`). |
| `vectors.f32` | Little-endian `float32` matrix of shape `(chunks, 1024)`, L2-normalized, aligned 1:1 with `chunks.id`. |
| `manifest.json` | Package metadata (`schema_version`, `kb_version`, `created_at`, `bucket`, `embedding`, `rerank`, `chunking`, `files[]`, `counts`, `checksums`). |
| `manifest.sha256` | SHA-256 digest of `manifest.json`. |

### Additional Documentation

- [`deploy/README.md`](deploy/README.md): Detailed cloud container deployment, managed platform YAML, permissions, and troubleshooting.
- [`colab/README.md`](colab/README.md): Optional Google Colab build checklist.
- [`docs/cyber-kb/SKILL.md`](docs/cyber-kb/SKILL.md): Agent skill guide for using the 5 MCP tools and handling untrusted retrieved content.
