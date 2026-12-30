# CyberKB — Cloud Container Deployment Guide

This guide describes how to build, publish, deploy, upgrade, and roll back **CyberKB** as a single-replica, persistent `linux/amd64` container on any cloud container platform or VPS (Docker, Docker Compose, Fly.io, Railway, Render, ECS/Cloud Run-compatible persistent-volume platforms, Kubernetes, etc.).

Replace all `<...>` placeholders with your own values. Never commit secrets, tokens, or private URLs to the repository or container images.

---

## Architecture Overview

```text
  [Build Environment / CI / Colab]
  kb-<version>.tar.zst + .sha256
        │
        ▼ (upload to staging directory)
  [Persistent Volume on Cloud Host]
  <storage-root>/
  ├── staging/<version>/     # Incoming verified archives (read-only for maintenance)
  └── runtime/               # Active packages + current.json pointer (read-only for server)
        ├── current.json
        └── packages/<version>/
        │
        ├── Maintenance container (--entrypoint cyberkb, runtime mounted rw)
        │     install-package / activate
        │
        └── Service container (cyberkb serve, runtime mounted ro)
              ├── GET /healthz   (anonymous health check)
              └── POST /mcp      (Bearer auth, behind HTTPS reverse proxy)
```

---

## 1. Platform Prerequisites

Before deploying, confirm your cloud host or container platform supports:

1. **Architecture:** `linux/amd64` container runtime.
2. **Persistent Volume Semantics:** The `runtime/` volume must support POSIX atomic rename (`os.replace`), `fsync`, and read-only mounting.
   - *Note:* Pure object storage (S3-compatible buckets) is great for `staging/` archive transfers, but should **not** be mounted directly as `runtime/` unless backed by a proper POSIX filesystem.
3. **Storage Capacity:** Plan enough space for the unpacked active package, an incoming upgrade package, and the compressed staging archive if you keep a previous version for rollback (roughly 3–4× the compressed archive size is a safe rule of thumb). Check with `df -h`.
4. **Permissions:** The container runs as non-root **UID `10001`**. Ensure the `runtime/` directory is writable by UID `10001` for maintenance commands (or run the maintenance container with an explicit `--user` that owns the volume). Keep the **service container strictly read-only**.
5. **TLS / HTTPS:** Terminate HTTPS in front of port `8080` via your cloud platform's managed ingress or a reverse proxy (Caddy, Nginx, Traefik, Cloudflare Tunnel, etc.). **Never send Bearer tokens over plain HTTP on a public network.**

---

## 2. Build and Publish the Container Image

### Option A — Push to a Container Registry (Recommended)

Always build from a clean commit and pin deployments by **immutable digest** rather than `:latest`:

```bash
# Confirm working tree is clean
git status --porcelain

# Derive a short commit tag
COMMIT12=$(git rev-parse --short=12 HEAD)
IMAGE="ghcr.io/<owner>/cyberkb:sha-${COMMIT12}"   # or Docker Hub / ECR / ACR / GCR

# Authenticate without leaking your token into shell history
printf '%s' "$REGISTRY_TOKEN" | docker login ghcr.io -u <owner> --password-stdin

# Build and push linux/amd64 image
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .

# Inspect and record the immutable digest
docker buildx imagetools inspect "$IMAGE"
```

Use `ghcr.io/<owner>/cyberkb@sha256:<digest>` in your cloud platform config and in all maintenance commands.

### Option B — Platform Source Build

If your cloud provider builds directly from Git, point it to:
- **Dockerfile path:** `Dockerfile`
- **Build context:** `.`
- **Platform:** `linux/amd64`

Record the platform's immutable build ID or commit SHA for repeatable maintenance and rollbacks.

---

## 3. Prepare Storage & Transfer the Index Package

Create the directory layout on your persistent volume:

```bash
mkdir -p <storage-root>/runtime <storage-root>/staging
```

### Verify Locally Before Upload

```bash
cd <packages-dir>
sha256sum -c kb-<kb_version>.tar.zst.sha256
ls -lh kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256
```

### Upload to Staging

Upload **both** `kb-<kb_version>.tar.zst` and `kb-<kb_version>.tar.zst.sha256` into `<storage-root>/staging/<kb_version>/` using any resumable transfer method:

- **S3-compatible object storage (`rclone`):**
  ```bash
  rclone copyto kb-<kb_version>.tar.zst \
    <remote>:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst
  rclone copyto kb-<kb_version>.tar.zst.sha256 \
    <remote>:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst.sha256
  rclone ls <remote>:<bucket>/cyberkb/staging/<kb_version>/
  ```
- **SSH / SCP / `rsync` to a VPS:**
  ```bash
  rsync -avP kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256 \
    <user>@<host>:<storage-root>/staging/<kb_version>/
  ```

### Verify on the Target Host

Always re-check SHA-256 on the target host before installing (never rely solely on object-storage ETags):

```bash
docker run --rm --platform linux/amd64 --entrypoint sh \
  --workdir /staging/<kb_version> \
  -v <storage-root>/staging:/staging:ro \
  <image-digest> -c 'sha256sum -c kb-<kb_version>.tar.zst.sha256'
```

---

## 4. Install the Package (Maintenance Container)

Run the **same pinned image** with `--entrypoint cyberkb` and `runtime/` mounted read-write. Run only **one** maintenance container at a time:

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <storage-root>/runtime:/data/kb \
  -v <storage-root>/staging:/staging:ro \
  <image-digest> \
  install-package /staging/<kb_version>/kb-<kb_version>.tar.zst \
  --sha256 /staging/<kb_version>/kb-<kb_version>.tar.zst.sha256 \
  --data-dir /data/kb
```

What `install-package` guarantees:
1. Verifies the tarball SHA-256 digest.
2. Safely extracts into `runtime/packages/.incoming-*`.
3. Runs `validate_package(full=True)` (schema, counts, FTS consistency, vector norms, and file SHA-256).
4. Moves the validated directory to `runtime/packages/<kb_version>`.
5. Atomically updates `runtime/current.json`.

If any step fails, it exits non-zero, cleans up `.incoming-*`, and leaves `current.json` untouched. Never copy package files directly into `runtime/packages/` or hand-edit `current.json`.

---

## 5. Run the Service Container

### Environment Variables

| Variable | Required | Value |
| --- | --- | --- |
| `KB_DATA_DIR` | No (default `/data/kb`) | `/data/kb` |
| `KB_PORT` | No (default `8080`) | `8080` |
| `KB_AUTH_TOKEN` | **Yes** | Random secret, length ≥ 32 chars (e.g., `python3 -c 'import secrets; print(secrets.token_hex(24))'`) |
| `SILICONFLOW_API_KEY` | **Yes** | API key for the default embedding/rerank backend |

### Docker CLI

```bash
docker run -d --name cyberkb \
  --restart unless-stopped \
  --platform linux/amd64 \
  -p 127.0.0.1:8080:8080 \
  -e KB_DATA_DIR=/data/kb \
  -e KB_PORT=8080 \
  -e KB_AUTH_TOKEN="<KB_AUTH_TOKEN>" \
  -e SILICONFLOW_API_KEY="<SILICONFLOW_API_KEY>" \
  -v <storage-root>/runtime:/data/kb:ro \
  <image-digest>
```

> Bind to `127.0.0.1:8080:8080` when placing a reverse proxy on the same host so plain HTTP is not exposed publicly.

### Docker Compose Example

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
      - <storage-root>/runtime:/data/kb:ro
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]
      interval: 30s
      timeout: 5s
      retries: 3
```

### Generic Platform Spec (Managed Cloud Container)

```yaml
image: ghcr.io/<owner>/cyberkb@sha256:<digest>
platform: linux/amd64
replicas: 1
port: 8080
env:
  KB_DATA_DIR: /data/kb
  KB_PORT: "8080"
  KB_AUTH_TOKEN: <from-secret-store>
  SILICONFLOW_API_KEY: <from-secret-store>
volumes:
  - source: <storage-root>/runtime
    target: /data/kb
    read_only: true
health_check_path: /healthz
```

Never mount `staging/` into the running service container.

---

## 6. Put HTTPS in Front of `/mcp`

Example using **Caddy** (automatic Let's Encrypt TLS):

```caddyfile
kb.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

Or **Nginx** (TLS terminated with your certificate):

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

---

## 7. Verify the Deployment

1. **Health check (anonymous, returns no secrets):**
   ```bash
   curl -s https://kb.example.com/healthz
   # Expected: {"status":"ok","kb_version":"<kb_version>","ready":true}
   ```

2. **Confirm `/mcp` rejects unauthenticated requests:**
   ```bash
   curl -i -s -o /dev/null -w "%{http_code}\n" https://kb.example.com/mcp
   # Expected: 401
   ```

3. **Connect your MCP client** to `https://kb.example.com/mcp` with header `Authorization: Bearer <KB_AUTH_TOKEN>`, then verify `tools/list` returns `kb_search`, `kb_get`, `kb_bug`, `kb_list_sources`, and `kb_stats`, and run a sample `kb_stats` and `kb_search` call.

---

## 8. Upgrading & Rollback

### Upgrade to a New Package Version

1. Upload the new `kb-<new_version>.tar.zst` and `.sha256` to `<storage-root>/staging/<new_version>/`.
2. Run the SHA-256 check and `install-package` via the maintenance container (Sections 3–4). The running service container continues serving the previous version during extraction and validation.
3. Restart the service container to load the updated `current.json` pointer.
4. Verify `/healthz` reports `<new_version>` and `ready=true`.

### Roll Back to a Previous Version

Keep the previous version directory under `runtime/packages/` until the new release is verified stable. To roll back without copying files or modifying client configs:

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <storage-root>/runtime:/data/kb \
  <image-digest> \
  activate --data-dir /data/kb --version <previous-version>
```

Restart the service container and confirm `/healthz` reports `<previous-version>` and `ready=true`.

### Cleanup

Once a new version is confirmed stable and older versions are no longer needed for rollback, remove obsolete `runtime/packages/<old_version>`, corresponding `staging/<old_version>` archives, and any leftover `.incoming-*` directories.

---

## 9. Troubleshooting Checklist

- **Container fails to start with exit code `2`:** Check that `KB_AUTH_TOKEN` is at least 32 characters, `SILICONFLOW_API_KEY` is non-empty, and `KB_PORT` is an integer between `1` and `65535`.
- **`install-package` fails with permission denied:** Confirm `<storage-root>/runtime` is writable by UID `10001`, or pass `--user <uid>:<gid>` to the maintenance container.
- **`/healthz` still reports the old version:** `current.json` is read at startup — restart the service container after `install-package` or `activate`.
- **High search latency or memory usage:** Run `uv run python scripts/bench_vector_search.py --rows <chunk_count> --dim 1024` on the target host to profile dense search latency and peak RSS.
