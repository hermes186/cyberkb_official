# CyberKB — Colab Build Checklist

This checklist runs on Google Colab (Python 3.12 environment) to build the read-only Hugging Face bucket [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data) into a versioned index package, and then transfer it via Drive → U3 staging for installation by the maintenance container. All credentials must be read from Colab Secrets or environment variables only. **Never `print` credentials, write them into notebook outputs, commit them to the repository, or store them on shared Drive.** Replace placeholders such as `<repo>`, `<run>`, `<kb_version>`, `<packages>`, `<u3-cyberkb>`, `<image>`, `<altare-host>`, and `<previous>` with your actual values.

## 1. Mount Drive and Check Available Space

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
df -h
```

Confirm that Google Drive has **at least 25 GB** free (estimate: active package ~10–12 GB + incoming new version ~10–12 GB + compressed archive ~5–8 GB; for ~900k chunks, `vectors.f32` is ~3.5 GB, `chunks.sqlite` is ~5–8 GB, and the archive is ~5–8 GB). Do not start a full ingest if disk space is insufficient.

## 2. Clone the Repository and Install Dependencies

```bash
git clone <repo> /content/cyberkb
cd /content/cyberkb
uv sync --frozen
```

If `uv` is not pre-installed in the Colab image, install it first (e.g., `pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`), then run `uv sync --frozen`. Keep the build working directory at `/content/cyberkb` (use `%cd /content/cyberkb` in notebooks to persist across cells).

## 3. Inject `SILICONFLOW_API_KEY` via Colab Secrets

Add a Secret named `SILICONFLOW_API_KEY` in Colab's left-side Secrets (key) panel with access granted to this notebook only. Read it into the process environment without printing or writing it to any output or file:

```python
import os
from google.colab import userdata

os.environ["SILICONFLOW_API_KEY"] = userdata.get("SILICONFLOW_API_KEY").strip()
assert os.environ["SILICONFLOW_API_KEY"], "SILICONFLOW_API_KEY secret is empty"
```

(Alternatively, use `getpass.getpass("SILICONFLOW_API_KEY: ")` for manual entry without echo.)
`snapshot`, `pack`, and `validate` do not require this key; `ingest` does. Do not use `!export ...=<value>` as it leaks the key into command history and notebook outputs.

## 4. Snapshot and Build (Resumable)

Keep the working directory and run ID fixed so you can resume by re-running the exact same command if Colab disconnects. Execute the following `bash` block in a single `%%bash` cell:

```bash
cd /content/cyberkb
uv run cyberkb snapshot --work-dir /content/drive/MyDrive/cyberkb --run-id <run>
uv run cyberkb ingest   --work-dir /content/drive/MyDrive/cyberkb --run-id <run>
```

- **Default Pro-first behavior:** Uses `Pro/BAAI/bge-m3` (`pro_tpm=1_000_000`). On HTTP 429, it cools down for 65 seconds (or `Retry-After` if larger) and immediately processes the current request with free `BAAI/bge-m3`. On Pro 5xx, timeout, or network errors, it cools down for 15 seconds before switching to free. On Pro quota/balance exhaustion, it skips Pro globally for 1 hour before probing again. The free token bucket defaults to `free_tpm=600_000` (Colab driver passes `--free-tpm 1100000`). A full 430–500M token run takes ~7–8 hours; if fully on Pro, estimated cost is ~30–35 CNY at `0.07` CNY/1M tokens (bounded by actual account balance).
- Model switches and cost estimates are recorded in `report.json` (`models_used`, `tokens_by_model`, `cost_cny`); no need to scrape notebook logs.
- `snapshot` automatically falls back to `https://hf-mirror.com` if direct access fails. Snapshots pin `xet_hash + size`, and download immediately fails if the response ETag mismatches the pinned value.

## 5. Pack, Validate, and Archive

Only run `pack` when `ingest` reports `completed=True partial_run=False` (`stop_reason=completed`). Default directory is `/content/drive/MyDrive/cyberkb`:

```bash
cd /content/cyberkb
uv run cyberkb pack \
  --run-dir /content/drive/MyDrive/cyberkb/runs/<run> \
  --out-dir /content/drive/MyDrive/cyberkb/packages \
  --version <kb_version>
uv run cyberkb validate \
  --package /content/drive/MyDrive/cyberkb/packages/kb-<kb_version> --full
uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('/content/drive/MyDrive/cyberkb/packages/kb-<kb_version>'), Path('/content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst'), level=3)"
cd /content/drive/MyDrive/cyberkb/packages
sha256sum -c kb-<kb_version>.tar.zst.sha256
ls -lh kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256
```

`create_archive` writes `kb-<kb_version>.tar.zst` and `kb-<kb_version>.tar.zst.sha256` (`<sha256>  kb-<kb_version>.tar.zst`). Record both SHA-256 digests and sizes in the release log (these are not secrets). `<kb_version>` must match `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`.

## 6. Transfer to U3 Staging (Do Not Modify `current.json`)

Follow "Drive → U3 Index Package Transfer" in [`../deploy/README.md`](../deploy/README.md):

- **Channel A (S3-compatible U3 endpoint):** Configure an `rclone` remote named `u3` on Colab using credentials from Colab Secrets (`chmod 600` on temporary config; never store on shared Drive, commit, or print). Copy both `kb-<kb_version>.tar.zst` and `.sha256` to `<bucket>/cyberkb/staging/<kb_version>/` and verify names and sizes with `rclone ls`.
- **Channel B (Console upload only):** Download both files to a workstation with enough free space (>= 2x archive size, ~16 GB+), verify SHA-256 locally, and upload/resume via the U3 console into `staging/<kb_version>/`.

Transfer only writes those two files under `staging/<kb_version>/` and never touches `runtime/current.json` or `runtime/packages/`. Only proceed to installation after target-side `sha256sum -c` succeeds inside the maintenance container.

## 7. Install via Maintenance Container and Restart the Single Docker App

Follow "U3 Directories, Maintenance Container, and Install/Rollback" in [`../deploy/README.md`](../deploy/README.md) using the same published image `<image>`:

- Maintenance container mounts: `<u3-cyberkb>/runtime` → `/data/kb` (**read-write**), `<u3-cyberkb>/staging` → `/staging:ro`; override entrypoint with `--entrypoint cyberkb`.
- `install-package /staging/<kb_version>/kb-<kb_version>.tar.zst --sha256 /staging/<kb_version>/kb-<kb_version>.tar.zst.sha256 --data-dir /data/kb` verifies the tarball SHA-256, safely extracts into `runtime/packages/.incoming-*`, runs `validate_package(full=True)`, moves to `runtime/packages/<kb_version>`, and atomically updates `runtime/current.json`. On failure, the pointer remains unchanged.
- After installation succeeds, restart the single `linux/amd64` Docker App on Altare (service container mounts `<u3-cyberkb>/runtime:/data/kb:ro` read-only).
- Verify after restart:

  ```bash
  curl -s http://<altare-host>:8080/healthz
  # Expect ready=true and kb_version matching the new version, with no secrets returned

  ARTEX_KB_URL=http://<altare-host>:8080/mcp \
  ARTEX_KB_TOKEN="<KB_AUTH_TOKEN>" \
    go test ./mcphttp -run '^TestKBCyberKBRemoteMCP$' -count=1
  ```

  Then run a live `kb_search` / `kb_get` test in ARTEX using the `cyberkb` MCP and `cyber-kb` skill.

## 8. Rollback

If the new version has issues, roll back the pointer via the maintenance container and restart the App (no ARTEX MCP config changes required):

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <u3-cyberkb>/runtime:/data/kb \
  <image> \
  activate --data-dir /data/kb --version <previous>
```

After restart, verify `/healthz` reports `<previous>` and `ready=true`, then re-run the Go contract test. `<previous>` must still exist under `runtime/packages/`. Do not delete the current or previous package until the new release is verified stable. Confirm rollback is no longer needed before deleting older packages, staging tarballs, or leftover `.incoming-*` directories.

## 9. Release Operations Boundary

Local acceptance testing only runs `serve` in a temporary local directory (`scripts/live_smoke.sh` or manual commands). Pushing container images, uploading packages to U3, modifying Altare App settings (env vars, read-only mounts, restarts), and deleting old packages are **manual release operations** that must not be executed automatically by tests or CI. Always inject credentials via environment variables or a password manager.

## 10. Failure Handling During Long Runs

- **Colab disconnect / runtime recycled:** Remount Drive and re-run the exact same `ingest` command (`uv run cyberkb ingest --work-dir /content/drive/MyDrive/cyberkb --run-id <run>`). It resumes from the atomic checkpoint without re-embedding committed shards; uncommitted orphan shards are overwritten.
- **HTTP 429 rate limiting:** No manual action required. Pro 429 cools down 65s (or `Retry-After` if larger) and falls back to free for the current request, then probes Pro again. Pro 5xx/timeout/network errors cool down 15s before fallback. Pro quota/balance exhaustion (402/403, error codes 30001/30002, or insufficient balance message) skips Pro globally for 1 hour. If the free fallback also fails, inspect the error and re-run to resume.
- **`ResumeMismatch`** (snapshot, config fingerprint, or registry changed): Inspect `snapshot.json`, `run.json`, and `sources.toml`. If intentional, start a fresh `snapshot` + `ingest` with a new `--run-id`. **Do not manually edit checkpoints or shards.**
- **`pack` rejects a partial run:** `--max-chunks` / `--max-sources` marks `partial_run=true`. Remove the limits and re-run the same `ingest` command until `completed=True partial_run=False`.
- **Snapshot drift (`SnapshotDriftError`):** Stop the run and do not continue ingesting. Re-run `snapshot` under a new run ID and rebuild.
