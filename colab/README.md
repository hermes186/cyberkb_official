# CyberKB — Colab 构建清单

本清单在 Google Colab（Python 3.12 环境，仓库内 `kb/` 子项目）执行，把只读 HF bucket
`Vyber07/Cybersecurity-data` 构建为版本化索引包，再经 Drive → U3 staging 交给维护容器
安装。所有凭据只从 Colab Secrets / 环境变量读取，**不 `print`、不写进 notebook 输出、
不提交仓库、不放进共享 Drive**。命令中的 `<repo>`、`<run>`、`<kb_version>`、
`<packages>`、`<u3-cyberkb>`、`<image>`、`<altare-host>`、`<previous>` 等由操作者替换。

## 1. 挂载 Drive 并检查空间

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
df -h
```

确认 Drive 可用空间 **≥25 GB**（估算：当前包 10–12 GB + 新版本 incoming 10–12 GB +
压缩包 5–8 GB；全量约 90 万 chunks 时 `vectors.f32` 约 3.5 GB、`chunks.sqlite` 约
5–8 GB、归档约 5–8 GB）。空间不足时不要开始全量 ingest。

## 2. 拉代码并安装依赖

```bash
git clone <repo> /content/artex
cd /content/artex
uv sync --directory kb --frozen
```

若 Colab 镜像里没有 `uv`，先按 uv 官方方式安装（例如 `pip install uv` 或
`curl -LsSf https://astral.sh/uv/install.sh | sh`）再执行 `uv sync`。后续构建工作目录
固定为 `/content/artex/kb`（notebook 中用 `%cd /content/artex/kb` 保持跨单元格目录）。

## 3. 用 Colab Secrets 注入 `SILICONFLOW_API_KEY`

在 Colab 左侧“钥匙”面板添加名为 `SILICONFLOW_API_KEY` 的 Secret（只对本 notebook
开放），然后在单元格中读取到进程环境变量，**不要打印值，也不要把它写进输出/文件**：

```python
import os
from google.colab import userdata

os.environ["SILICONFLOW_API_KEY"] = userdata.get("SILICONFLOW_API_KEY").strip()
assert os.environ["SILICONFLOW_API_KEY"], "SILICONFLOW_API_KEY secret is empty"
```

（也可用 `getpass.getpass("SILICONFLOW_API_KEY: ")` 手动输入，同样不打印、不回显值。）
`snapshot`/`pack`/`validate` 不需要该密钥；`ingest` 需要。不要用 `!export ...=<值>` 把密钥
写进命令历史或 notebook 输出。

## 4. 快照与构建（可断点续跑）

工作目录与 run id 固定，便于 Colab 断线后重跑同一命令续跑。以下 `bash` 块在 Colab 中用
`%%bash` 单元整体执行（`cd` 在单元内生效，不使用 IPython 的 `%cd` 魔法）：

```bash
cd /content/artex/kb
uv run cyberkb snapshot --work-dir /content/drive/MyDrive/cyberkb --run-id <run>
uv run cyberkb ingest   --work-dir /content/drive/MyDrive/cyberkb --run-id <run>
```

- 默认 **Pro 优先**：使用 `Pro/BAAI/bge-m3` Embedding（`pro_tpm=1_000_000`），遇到 429
  冷却 65 秒（有 `Retry-After` 取较大值）并立即切免费 `BAAI/bge-m3` 处理当前请求；
  Pro 5xx/超时/网络错误冷却 15 秒后切免费；Pro 额度/余额耗尽时全局跳过 Pro 1 小时后再
  探测，期间走免费。免费令牌桶 `free_tpm=600_000`（Colab 驱动传 `--free-tpm 1100000`）。
  全量 430–500M tokens 约 7–8 小时；全量走 Pro 约 ¥30–35（按 Pro 0.07 元/1M tokens
  常量估算），实际以账户余额为界。
- 模型切换与费用会记录在 `report.json`（`models_used`、`tokens_by_model`、`cost_cny`），
  不需要从 notebook 输出里抓取。
- `snapshot` 直连失败会自动回退 `https://hf-mirror.com`；快照按 `xet_hash + size` 钉住，
  下载响应 ETag 与钉住值不一致立即失败（不把变化后的文件灌进同一索引包）。

## 5. 打包、校验并生成归档

仅当 `ingest` 打印 `completed=True partial_run=False`（`stop_reason=completed`）时可以
`pack`；默认目录是 `/content/drive/MyDrive/cyberkb`：

```bash
cd /content/artex/kb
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

`create_archive` 写出 `kb-<kb_version>.tar.zst` 与同名 `.tar.zst.sha256`（内容
`<sha256>  kb-<kb_version>.tar.zst`）。把两个文件的 sha256 与大小登记到发布记录（不是
密钥）。`<kb_version>` 仅允许 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`。

## 6. 传输到 U3 staging（不改 `current.json`）

按 [`../deploy/README.md`](../deploy/README.md) 的“Drive → U3 索引包传输”执行：

- 通道 A（U3 提供 S3 兼容接口）：在 Colab 用 rclone 配置 `u3` remote（endpoint、bucket、
  access key、secret key 从 Colab Secrets 读取；临时配置文件 `chmod 600`，不放共享
  Drive、不进仓库、不打印），把 `kb-<kb_version>.tar.zst` 与 `.sha256` 复制到
  `<bucket>/cyberkb/staging/<kb_version>/` 并用 `rclone ls` 核对文件名与大小。
- 通道 B（仅控制台上传）：先把两个文件下载到空间足够的工作站（可用空间 ≥压缩包 2 倍，
  约 16 GB 以上），本地复核 sha256 后由执行 agent 用浏览器工具在 U3 控制台上传/续传到
  `staging/<kb_version>/`；只有浏览器不可用时才停下报告 Kestrel。

传输只写 `staging/<kb_version>/` 下的两个文件，不直接改 `runtime/current.json` 或
`runtime/packages/`；在维护容器里按目标端 sha256 复核（`sha256sum -c`）通过后才进入安装。

## 7. 用维护容器安装并重启唯一 Docker App

按 [`../deploy/README.md`](../deploy/README.md) 的“U3 目录、维护容器与安装/回滚”用同一
发布镜像 `<image>` 执行 `install-package`：

- 维护容器挂载：`<u3-cyberkb>/runtime` → `/data/kb`（**可写**）、
  `<u3-cyberkb>/staging` → `/staging:ro`；`--entrypoint cyberkb` 覆盖服务入口。
- `install-package /staging/<kb_version>/kb-<kb_version>.tar.zst --sha256
  /staging/<kb_version>/kb-<kb_version>.tar.zst.sha256 --data-dir /data/kb` 负责校验 tarball
  sha256、安全解压到 `runtime/packages/.incoming-*`、`validate_package(full=True)`、移动
  到 `runtime/packages/<kb_version>`、原子写 `runtime/current.json`；失败时指针不变。
- 安装成功后重启 Altare 上唯一的 `linux/amd64` Docker App（服务容器只读挂载
  `<u3-cyberkb>/runtime:/data/kb:ro`）。浏览器里的 Altare 控制台操作由执行 agent 直接用
  browser 工具完成；仅浏览器不可用或动作有真实世界副作用（发布/推送/删除等）时才报告或
  确认。
- 重启后验证：

  ```bash
  curl -s http://<altare-host>:8080/healthz
  # 期望 ready=true 且 kb_version 为新版本，响应不含任何密钥

  ARTEX_KB_URL=http://<altare-host>:8080/mcp \
  ARTEX_KB_TOKEN="<KB_AUTH_TOKEN>" \
    go test ./mcphttp -run '^TestKBCyberKBRemoteMCP$' -count=1
  ```

  再在 ARTEX 里用 `cyberkb` MCP + `cyber-kb` skill 做一次真实 `kb_search`/`kb_get`。

## 8. 回滚

新版本异常或质量问题：用维护容器回滚指针，再重启 App（不改 ARTEX MCP 配置）：

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <u3-cyberkb>/runtime:/data/kb \
  <image> \
  activate --data-dir /data/kb --version <previous>
```

重启后确认 `/healthz` 显示 `<previous>` 且 `ready=true`，再跑一次 Go 契约测试。
`<previous>` 包必须仍在 `runtime/packages/` 中；新版本稳定前不要删除当前版本和上一版本。
清理更旧的包、staging tar 或异常残留 `.incoming-*` 属于删除类真实世界副作用，执行前先向
Kestrel 确认。

## 9. 发布操作边界

Task 11 的本地验收只在本机临时目录启动 `serve`（`kb/scripts/live_smoke.sh` 或手动命令）；
真正推镜像、向 U3 传包、操作 Altare App（环境变量/只读挂载/重启）和删除旧包都属于发布
步骤，**不能由测试或 CI 自动执行**。执行这些步骤时，凡需要浏览器的操作由执行 agent 直接
调用 `@browser` / browser 工具完成，不交给 Kestrel 手动操作；仅在浏览器不可用，或动作有
真实世界副作用（发布/推送、删除等）时，才向 Kestrel 报告或确认。命令中的凭据一律从环境
变量或密码管理器读取，不进入命令行参数、README、脚本或 shell 历史。

## 10. 持续运行失败处置

- **Colab 断线/运行时被回收**：重新挂载 Drive，重跑同一 `ingest` 命令
  （`uv run cyberkb ingest --work-dir /content/drive/MyDrive/cyberkb --run-id <run>`），
  从原子 checkpoint 续跑；已提交分片不会重复嵌入，未提交的孤儿分片会被覆盖。
- **429 限流**：无需人工干预。Pro 429 冷却 65 秒（有 `Retry-After` 取较大值）并切免费
  处理当前请求，冷却后重新探测 Pro；Pro 5xx/超时/网络错误冷却 15 秒后切免费；Pro
  额度/余额耗尽（402/403、错误码 30001/30002 或余额不足文案）全局跳过 Pro 1 小时后
  再探测。仍失败则按错误信息处理后重跑同一命令续跑。
- **`ResumeMismatch`**（快照/配置指纹/registry 变化或不一致）：检查 `snapshot.json`、
  `run.json` 与 `sources.toml` 是否按预期变更，确认后换新的 `--run-id` 重新
  `snapshot` + `ingest`；**不要手工编辑 checkpoint 或分片**。
- **`pack` 拒绝 partial run**：`--max-chunks`/`--max-sources` 主动停止会标记
  `partial_run=true`，不能 `pack`；去掉限制重跑同一 `ingest` 命令直到
  `completed=True partial_run=False`。
- **快照漂移（`SnapshotDriftError`）**：停止该 run，不要继续灌入；重新 `snapshot` 到新
  run id 后重新构建。
