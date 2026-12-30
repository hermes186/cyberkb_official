# CyberKB — Google Colab Build Guide

This optional guide explains how to build a versioned CyberKB index package in **Google Colab** (Python 3.12) using persistent Google Drive storage for resumable checkpoints, then export the verified `.tar.zst` archive for deployment via [`deploy/README.md`](../deploy/README.md).

All credentials must be stored in **Colab Secrets** or environment variables only. Never print API keys, write them into notebook outputs, commit them to Git, or save them on shared Drive.

---

## 1. Mount Google Drive and Check Disk Space

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
df -h
```

Ensure you have ample free space on Google Drive for intermediate shards, the assembled package (`chunks.sqlite` + `vectors.f32`), and the compressed `.tar.zst` archive. For large builds of the full upstream bucket [`Vyber07/Cybersecurity-data`](https://huggingface.co/buckets/Vyber07/Cybersecurity-data), reserve **at least 25 GB** free.

---

## 2. Clone the Repository and Install Dependencies

```bash
git clone <repo-url> /content/cyberkb
cd /content/cyberkb
# Install uv if not already available:
# pip install uv
uv sync --frozen
```

---

## 3. Inject Your API Key via Colab Secrets

Open Colab's **Secrets** panel (key icon on the left), add `SILICONFLOW_API_KEY`, enable notebook access, and load it without printing:

```python
import os
from google.colab import userdata

os.environ["SILICONFLOW_API_KEY"] = userdata.get("SILICONFLOW_API_KEY").strip()
assert os.environ["SILICONFLOW_API_KEY"], "SILICONFLOW_API_KEY secret is empty"
```

(Alternatively, use `getpass.getpass("SILICONFLOW_API_KEY: ")` for manual non-echo input.)
`snapshot`, `pack`, and `validate` do not require this key; `ingest` does.

---

## 4. Snapshot and Build (Resumable)

Keep `--work-dir` and `--run-id` fixed so you can resume cleanly if Colab disconnects. Run the block in a `%%bash` cell:

```bash
cd /content/cyberkb
uv run cyberkb snapshot --work-dir /content/drive/MyDrive/cyberkb --run-id <run-id>
uv run cyberkb ingest   --work-dir /content/drive/MyDrive/cyberkb --run-id <run-id>
```

- `snapshot` pins file metadata (`xet_hash` + size) and falls back to `https://hf-mirror.com` automatically if direct access fails.
- If Colab disconnects or the runtime is recycled, remount Drive and re-run the exact same `ingest` command — committed shards are skipped automatically using the atomic checkpoint.

---

## 5. Pack, Validate, and Archive

Only run `pack` once `ingest` finishes with `completed=True partial_run=False`:

```bash
cd /content/cyberkb
uv run cyberkb pack \
  --run-dir /content/drive/MyDrive/cyberkb/runs/<run-id> \
  --out-dir /content/drive/MyDrive/cyberkb/packages \
  --version <kb_version>

uv run cyberkb validate \
  --package /content/drive/MyDrive/cyberkb/packages/kb-<kb_version> --full

uv run python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('/content/drive/MyDrive/cyberkb/packages/kb-<kb_version>'), Path('/content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst'), level=3)"

cd /content/drive/MyDrive/cyberkb/packages
sha256sum -c kb-<kb_version>.tar.zst.sha256
ls -lh kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256
```

Record the SHA-256 digest and archive size for verification during deployment. `<kb_version>` must match `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`.

---

## 6. Transfer to Your Cloud Host

Follow Section 3 of [`../deploy/README.md`](../deploy/README.md) to upload both `kb-<kb_version>.tar.zst` and `kb-<kb_version>.tar.zst.sha256` to your server's `staging/<kb_version>/` directory, verify the checksum on the target host, install via the maintenance container, and restart your server container.

---

## 7. Common Recovery Cases

- **Colab disconnect:** Remount Drive and re-run the same `ingest` command to resume from the atomic checkpoint.
- **Transient rate limits / 5xx errors:** Handled automatically with retry/backoff; re-run `ingest` if retries are exhausted.
- **`ResumeMismatch`:** Check whether `snapshot.json`, `run.json`, or `sources.toml` changed. If intentional, start a fresh `snapshot` + `ingest` with a new `--run-id`. Do not hand-edit checkpoints or shards.
- **`pack` rejects a partial run:** Remove `--max-chunks` / `--max-sources` limits and resume `ingest` until `completed=True partial_run=False`.
- **`SnapshotDriftError`:** Upstream file contents changed after snapshotting. Start a new run ID with a fresh `snapshot`.
