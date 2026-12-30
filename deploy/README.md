# CyberKB — Release, Installation & Operations Manual

This document covers manual release, installation, rollback, and acceptance verification steps. It **introduces no new server behavior** and is not executed automatically by tests or CI. Replace placeholders (`<owner>`, `<image>`, `<u3-cyberkb>`, `<kb_version>`, `<previous>`, `<commit12>`, `<digest>`, `<bucket>`, `<altare-host>`) with your actual values. Always read credentials from environment variables or a password manager; never embed secrets in CLI arguments, READMEs, scripts, or shell history.

> **Execution Mode:** All console actions (Altare App management, U3 multipart uploads, registry authentication) and CLI commands are performed manually by the deployment operator. Confirm and back up before irreversible actions such as pushing images or deleting old packages/staging archives.

## Pre-Deployment Checklist (Verify Manually)

1. **Altare Node & App:** Supports a single-replica, persistent `linux/amd64` Docker App; supports injecting `KB_AUTH_TOKEN`, `SILICONFLOW_API_KEY`, `KB_DATA_DIR=/data/kb`, and optional `KB_PORT=8080`; can mount a persistent volume at `/data/kb`; reachable by ARTEX. Traffic across the public internet must use HTTPS via Altare or a reverse proxy — never send Bearer tokens over plain HTTP.
2. **Runtime Volume Semantics:** `<u3-cyberkb>/runtime` must be a persistent volume supporting POSIX atomic rename (`os.replace`), `fsync`, and read-only mounting. If U3 only exposes an S3 object API, use it only for `staging/`, not for runtime `/data/kb`.
3. **Container Image Reference Strategy (pick one before first deploy):**
   - **Option A (Default):** Private GHCR package `ghcr.io/<owner>/cyberkb`, pushed manually by the operator and pulled by Altare via digest (requires one-time registry pull credentials in Altare).
   - **Option B (If Altare cannot pull external registries):** Platform Git/source build using repo URL, commit, `Dockerfile`, build context `.`, and platform `linux/amd64`. Record the platform's immutable build version as the image reference.
4. **U3 Directory Layout:** Pre-create `runtime/` and `staging/` under `<u3-cyberkb>`. Organize staging by `<kb_version>/`.

### Altare App Configuration Example

Environment variables (inject secrets from a password manager / platform secret store):

```text
KB_DATA_DIR=/data/kb
KB_PORT=8080
KB_AUTH_TOKEN=<32+ character random token>
SILICONFLOW_API_KEY=<SiliconFlow API key>
```

Read-only mount and port example (adjust field names to match the Altare UI):

```yaml
image: ghcr.io/<owner>/cyberkb@sha256:<digest>   # or immutable build ID for Option B
platform: linux/amd64
replicas: 1
port: 8080
env:
  KB_DATA_DIR: /data/kb
  KB_PORT: "8080"
  KB_AUTH_TOKEN: <KB_AUTH_TOKEN>
  SILICONFLOW_API_KEY: <SILICONFLOW_API_KEY>
volumes:
  - source: <u3-cyberkb>/runtime
    target: /data/kb
    read_only: true
```

Mount **only** `<u3-cyberkb>/runtime` → `/data/kb:ro` on the service container. Never mount `staging/`, Google Drive, or Drive credentials. The image entrypoint is fixed to `cyberkb serve`, runs as UID `10001`, exposes port `8080`, and defines a `HEALTHCHECK` against `/healthz`.

## 1. Publishing the Image (`Dockerfile` → Altare)

1. Build only from a clean commit: `git status --porcelain` must be empty. Compute `<commit12>` with `git rev-parse --short=12 HEAD` and tag the image as `sha-<commit12>`. Never overwrite a published tag or deploy `:latest`.
2. Authenticate manually with the token passed via `--password-stdin`:
   `printf '%s' "$GHCR_TOKEN" | docker login ghcr.io -u <owner> --password-stdin`.
3. Build and push:

   ```bash
   docker buildx build --platform linux/amd64 \
     -t ghcr.io/<owner>/cyberkb:sha-<commit12> --push .
   ```

   Local `docker build` only verifies the build and does not replace this step. Confirm the target repo and tag before pushing.
4. Inspect and pin the digest: `docker buildx imagetools inspect ghcr.io/<owner>/cyberkb:sha-<commit12>`. Configure Altare with `ghcr.io/<owner>/cyberkb@sha256:<digest>` and log the commit, tag, digest, and timestamp. (For Option B, log the immutable build ID and commit.) Use this exact pinned `<image>` reference for maintenance containers as well.
5. Verify `/healthz`, the Go contract test, and a live search after starting on Altare. Pushing an image alone does not complete deployment.

## 2. Drive → U3 Index Package Transfer

Transfer only writes `<u3-cyberkb>/staging/<kb_version>/kb-<kb_version>.tar.zst` and its `.sha256` file. It never modifies `runtime/current.json` or `runtime/packages/`.

1. Verify on Drive before leaving Colab (if verification fails, re-run `pack`):

   ```bash
   cd /content/drive/MyDrive/cyberkb/packages
   sha256sum -c kb-<kb_version>.tar.zst.sha256
   ls -lh kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256
   ```

   Record both SHA-256 digests and sizes in the release log.

2. **Channel A (S3-compatible U3 endpoint, recommended):** Configure an `rclone` remote named `u3` on Colab from Colab Secrets or a password manager (`chmod 600` on temporary config), then run:

   ```bash
   rclone copyto /content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst \
     u3:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst
   rclone copyto /content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst.sha256 \
     u3:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst.sha256
   rclone ls u3:<bucket>/cyberkb/staging/<kb_version>/
   ```

   Confirm filenames and sizes. Retry failed transfers into the same staging directory without touching `runtime/`.

3. **Channel B (Console/browser upload only):** Download both files to a workstation with free space >= 2x the archive size (~16 GB+), verify SHA-256 locally, and perform a resumable/multipart upload via the Altare U3 console into `staging/<kb_version>/`. Never mount Drive into the running service container or stage files inside `/data/kb`.

4. Always verify SHA-256 on the target host before installing (`install-package` also re-verifies internally):

   ```bash
   docker run --rm --platform linux/amd64 --entrypoint sh \
     --workdir /staging/<kb_version> \
     -v <u3-cyberkb>/staging:/staging:ro \
     <image> -c 'sha256sum -c kb-<kb_version>.tar.zst.sha256'
   ```

   If verification fails, re-upload and do not install. Do not substitute object storage ETags for SHA-256 verification.

## 3. U3 Directories, Maintenance Container, and Install / Rollback

**Mount Mapping:**

- **Service container:** `<u3-cyberkb>/runtime` → `/data/kb:ro`; never mount `staging/`, Drive, or Drive credentials. Environment: `KB_DATA_DIR=/data/kb`, `KB_AUTH_TOKEN`, `SILICONFLOW_API_KEY`; port `8080`.
- **Maintenance container:** Same published image with `--entrypoint cyberkb`; `<u3-cyberkb>/runtime` → `/data/kb` (read-write) and `<u3-cyberkb>/staging` → `/staging:ro`. Run only one maintenance container at a time. The service container can stay running during staging/install because it reads `current.json` at startup, but you **must restart the App** after install or rollback to load the new pointer.
- **Permissions:** The image runs as UID `10001`. Ensure `runtime/` is writable by UID `10001` (or pass an explicit UID that owns the volume when running the maintenance container). Keep write permissions strictly on the maintenance container; the service container always mounts read-only.
- **Capacity:** Active version ~10–12 GB, incoming unpacked version ~10–12 GB, staging tar ~5–8 GB. Peak disk usage when retaining the previous version for rollback is ~35–45 GB (~15–20 GB for initial install). Verify with `df -h` before installing. If free space is below 45 GB, manually clean up older `packages/<version>` and installed staging tarballs only after confirming rollback is not needed.

**Install (operator-executed):**

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <u3-cyberkb>/runtime:/data/kb \
  -v <u3-cyberkb>/staging:/staging:ro \
  <image> \
  install-package /staging/<kb_version>/kb-<kb_version>.tar.zst \
  --sha256 /staging/<kb_version>/kb-<kb_version>.tar.zst.sha256 \
  --data-dir /data/kb
```

`install-package` verifies the tarball SHA-256, safely extracts into `runtime/packages/.incoming-*`, runs `validate_package(full=True)`, moves to `runtime/packages/<kb_version>`, and atomically updates `runtime/current.json`. On failure, it exits non-zero, removes `.incoming-*`, and leaves `current.json` untouched. Never copy files manually or hand-edit `current.json`.

Restart the single Altare Docker App, confirm `<base-url>/healthz` reports the new `kb_version` and `ready=true`, run `TestKBCyberKBRemoteMCP`, and execute a real `kb_search`/`kb_get` in ARTEX. No ARTEX MCP URL/token changes are needed.

**Rollback (operator-executed):**

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <u3-cyberkb>/runtime:/data/kb \
  <image> \
  activate --data-dir /data/kb --version <previous>
```

Restart the App, confirm `/healthz` reports `<previous>`, and re-run the Go contract test. `<previous>` must remain in `runtime/packages/`. Do not remove the active or previous version until the new release is stable. Only clean up older packages, staging archives, and leftover `.incoming-*` directories once rollback is no longer required.

## Go-Live Sequence & Acceptance Gates

1. **Code Complete & Image Pinned:** `uv run pytest -q` passes; in ARTEX, `go test ./server -run '^(TestCyberKBSkillDeclaresGate|TestShippedSkillsParse)$' -count=1` passes; local `docker build --platform linux/amd64 -t cyberkb:dev .` succeeds; production image is pinned by digest (or Option B immutable build ID).
2. **Real Small-Scale Acceptance:** At least 1,000 real chunks complete `snapshot → ingest → pack → validate → serve → mcphttp contract test → eval`, recording tokens, latency, and degradation/429 counts (no secrets).
3. **Pre-Launch Capacity & Checks:** Confirm `linux/amd64` single-replica node, env var injection, read-only runtime mount, and maintenance write permissions. Run `uv run python scripts/bench_vector_search.py --rows 900000 --dim 1024` on target/workstation hardware to verify dense p95 and RSS. Confirm `df -h` shows sufficient space (~35–45 GB recommended for rollback-safe upgrades).
4. **Full Build:** `cyberkb ingest` runs Pro-first (`Pro/BAAI/bge-m3`, 1M TPM) with automatic fallback to free `BAAI/bge-m3` on 429/5xx/network/quota exhaustion (~7–8 hours; ~30–35 CNY estimated if fully on Pro at 0.07 CNY/1M tokens). Inspect `report.json` (`models_used`, `tokens_by_model`, `cost_cny`).
5. **Transfer & Target Checksum:** Upload `kb-<kb_version>.tar.zst` and `.sha256` to `staging/<kb_version>/` via Channel A or B and run `sha256sum -c` via the maintenance image. `runtime/current.json` remains unchanged.
6. **Install, Restart & Verify:** Run `install-package` → restart App → verify `/healthz` → run `TestKBCyberKBRemoteMCP` → verify live `kb_search`/`kb_get` in ARTEX. Roll back via `activate --version <previous>` if needed.
7. **Post-Launch Monitoring (non-blocking):** Exact Pro TPM ceiling, multi-hour ingest stability, dense latency at 800k–900k chunks on Altare, live provider outage fallback drill, and manual account balance checks in the SiliconFlow console (`/v1/user/info` returns HTTP 410).

## Quick Verification Commands

```bash
# Anonymous health check (returns no secrets)
curl -s http://<altare-host>:8080/healthz

# Go MCP contract test (skips if either variable is unset; never prints token on failure)
ARTEX_KB_URL=http://<altare-host>:8080/mcp \
ARTEX_KB_TOKEN="<KB_AUTH_TOKEN>" \
  go test ./mcphttp -run '^TestKBCyberKBRemoteMCP$' -count=1

# Local offline gates
uv run pytest -q
go test ./server -run '^(TestCyberKBSkillDeclaresGate|TestShippedSkillsParse)$' -count=1
```

See [`../README.md`](../README.md#artex-integration--rollback) for ARTEX MCP registration (`POST /api/mcp` or UI), Agent visibility setup, and rollback details.
