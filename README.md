# CyberKB — Cybersecurity 数据集 RAG MCP 服务

`kb/` 是仓库内的独立 Python 3.12 子项目（uv 管理）。它把只读 Hugging Face bucket
`Vyber07/Cybersecurity-data` 中登记在 `sources.toml` 的文本层，构建成只读、不可变、
带版本号的检索索引包，并通过 Altare 上单个常驻 Docker App 以 **MCP Streamable HTTP +
Bearer 鉴权** 暴露给 ARTEX。ARTEX 侧不新增 Go 业务逻辑：通过现有远程 MCP 配置 + 声明
`mcps: cyberkb` 的 `cyber-kb` skill 接入。

> 凭据只从环境变量、Colab Secrets 或密码管理器读取。本文件与所有示例中，密钥、token、
> 镜像 owner、U3 路径、URL 一律用 `<...>` 占位；禁止把真实值写进仓库、日志、报告或提交。

## 架构（文字图）

```text
                    [构建期 · Colab（可断点续跑）]
  HF bucket 只读快照 ──► 适配/清洗/quarantine ──► 真实 tokenizer 分块
  (list_tree 翻页,        (sources.toml 路由,       (BAAI/bge-m3, 400/300/450,
   xet_hash 钉住)          authority 权重)            overlap 12%)
        │                                                    │
        │                                       SiliconFlow Embedding
        │                                       Pro/BAAI/bge-m3 优先 ──429/失败/额度耗尽──► 免费 BAAI/bge-m3
        │                                                    │
        ▼                                                    ▼
  /content/drive/MyDrive/cyberkb/  runs/<run>/shards/*.sqlite + vectors/*.f32 + checkpoint + report.json
        │
        └─ pack ──► packages/kb-<kb_version>/  (chunks.sqlite + vectors.f32 + manifest.json + manifest.sha256)
                       │  validate --full
                       │  create_archive ──► kb-<kb_version>.tar.zst(+.sha256)
                       ▼
  [传输期] Drive ──(S3/rclone 或 U3 控制台分片上传)──► U3 staging/<kb_version>/
                       │  目标端 sha256sum -c
                       ▼
  [运行期 · Altare linux/amd64 单副本 Docker App]
  U3 runtime/ (只读挂 /data/kb): current.json ──► packages/<version>/
        │
        ▼
  cyberkb serve ──► /healthz (匿名, 仅状态/版本/ready)
                └─► /mcp (Bearer 鉴权, stateless Streamable HTTP JSON)
                      kb_search · kb_get · kb_bug · kb_list_sources · kb_stats
        ▲
        │ Authorization: Bearer <KB_AUTH_TOKEN>
  ARTEX 远程 MCP "cyberkb" ──► Agent ──► 声明 mcps: cyberkb 的 skill (cyber-kb) 解锁工具
```

查询路径（`retrieve.py`）：dense top-50（`vectors.f32` mmap 分块点积）与 FTS5 BM25 top-50 →
按 `authority` 加权 RRF（`k=60`）取 top-50 → SiliconFlow Rerank（`top_n=min(50, len)`）→
最终分 `relevance_score × authority` → 按 `parent_id` 去重取 `top_k`（默认 8，服务端限制 1–20）。
Embedding 不可用降级 BM25 + Rerank；Rerank 不可用降级加权 RRF；每个降级以 `degraded` 代码
（`embedding_unavailable` / `embedding_fallback_free` / `bm25_unavailable` /
`rerank_unavailable` / `rerank_fallback_free`）随响应返回。

## 固定契约

| 项 | 固定值 |
| --- | --- |
| 索引 Embedding | 仅 SiliconFlow；免费 `BAAI/bge-m3`，Pro `Pro/BAAI/bge-m3`；维度 1024；请求不携带 `dimensions`、`encoding_format="base64"`、客户端 L2 归一化；切换免费/Pro 不重建索引 |
| Rerank | 仅 SiliconFlow；免费 `BAAI/bge-reranker-v2-m3`，Pro `Pro/BAAI/bge-reranker-v2-m3`；仅查询阶段 |
| 计费常量（`PRICE_CNY_PER_M`） | 免费模型 `0.0`；Pro embedding 与 Pro rerank 各 `0.07` 元 / 1M tokens（以 SiliconFlow 控制台实际账单为准） |
| Ingest TPM | 免费默认 `600_000`（`--free-tpm` 可调），Pro `1_000_000`（`--pro-tpm`）；令牌桶 |
| 批大小/超时 | Embedding 每批 ≤64 条文本且估算 token 合计 ≤22,000；ingest 请求超时 60s；查询免费 embed 超时 3s、rerank 超时 4s |
| Ingest 重试/回退 | Pro 优先；Pro 429 → 冷却 65s（有 `Retry-After` 取较大值）并立即用免费处理当前请求，冷却后重新探测 Pro；Pro 5xx/超时/网络错误冷却 15s 后切免费；Pro 额度/余额耗尽（402/403、错误码 30001/30002 或余额不足文案）全局跳过 Pro 1 小时后重新探测；400/401/404 不重试、不换模型；免费兜底失败则报错交由 ingest 重试 |
| 查询重试/回退 | Pro 优先；Pro 失败立即试一次免费（同超时），再失败降级；Pro 429 后对该能力跳过 Pro 60s，额度/余额耗尽全局跳过 Pro 1 小时；免费 429 后跳过免费 60s，不睡长退避 |
| 分块 tokenizer | `BAAI/bge-m3`；目标 400、最小 300、最大 450（最后一块允许 30–449）、overlap 为上一块实际 token 的 12%（10%–15%）；边界优先级 段落 > diff hunk > 行 > 句 > 硬切 |
| 路由与权威度权重 | `authoritative=1.0`、`curated=0.85`、`community=0.65`、`synthetic=0.5`；`synthetic=true` 仅对应 `route=synthetic` |
| 检索 | dense top-50 + BM25 top-50 → RRF(`k=60`，每项乘权威度) top-50 → Rerank（`top_n=min(50, len)`）→ `relevance × authority` → 按 parent 去重取 `top_k`（默认 8，服务端 1–20） |
| 校验门禁 | `kb/src/cyberkb/eval.py` 的 `REQUIRE_HEALTHY_MIN_HIT_AT_8 = 0.70`（见下文“评估”） |
| 运行期包 | 只读、不可变、带版本；`current.json` 原子写入；失败不移动指针；运行时只挂 `/data/kb:ro`，不挂 Drive/staging |

## 环境变量

| 变量 | 使用命令 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| `SILICONFLOW_API_KEY` | `ingest`、`serve`、`eval` | 上述命令必填非空 | — | SiliconFlow API key；`snapshot`/`pack`/`validate`/`install-package`/`activate` 不需要；日志/异常只输出脱敏摘要 |
| `KB_AUTH_TOKEN` | `serve` | 必填，长度 ≥32 | — | MCP Bearer token；`hmac.compare_digest` 比较；仅在 `Authorization: Bearer <token>` 中接受，不接受 query 参数 |
| `KB_PORT` | `serve`；`eval` 也会解析 | 否 | `8080` | 整数 1–65535；`eval` 经 `Settings.from_env("pack")` 解析该变量，非法值会以退出码 2 报错，但 `eval` 不使用其值 |
| `KB_DATA_DIR` | `serve`；`eval` 也会解析 | 否 | `/data/kb` | 含 `current.json` 与 `packages/<version>/`；运行期只读挂载。`install-package`/`activate` 不读取该变量，必须显式传 `--data-dir <dir>`；`eval` 会解析该变量但不使用其值 |
| `KB_PACKAGE_DIR` | `serve`；`eval` 也会解析 | 否 | 未设置 | 显式指定已解压包目录（排障/测试用）；设置时 `serve` 优先于 `current.json`；`eval` 直接使用 `--package`，仅经 `Settings.from_env("pack")` 解析该变量而不使用其值 |

测试/脚本可选变量（不属于运行时契约）：`KB_LIVE_HF=1`、`SILICONFLOW_LIVE=1`、
`KB_LIVE_TOKENIZER=1`（默认测试不联网，设置后才跑 live 测试）；`KB_SMOKE_KEEP=1`
（`live_smoke.sh` 保留临时目录）；`ARTEX_KB_URL`、`ARTEX_KB_TOKEN`（Go 契约测试
`TestKBCyberKBRemoteMCP`，两者都设置才运行，否则 skip；失败信息不打印 token）。

## 本地开发与命令

在仓库根目录：

```bash
uv sync --directory kb --frozen     # 安装/同步依赖（Python 3.12）
uv run --directory kb pytest -q     # 全量离线测试（不访问外网）
```

Windows PowerShell 5.1 运行含中文/UTF-8 的 Python 脚本前先设置
`$env:PYTHONUTF8='1'`。

CLI 入口为 `uv run --directory kb cyberkb <subcommand>`（也支持 `uv run --directory kb python -m cyberkb`）。
退出码约定：`0` 成功；`1` 运行时/哈希校验/输入/IO 错误或门禁失败；`2` 环境变量/配置或参数错误。

| 子命令 | 参数 | 作用 |
| --- | --- | --- |
| `snapshot` | `--work-dir`（必填）`--run-id`（必填）`[--sources sources.toml]` `[--repo-id Vyber07/Cybersecurity-data]` `[--base-url URL ...]` | 翻页列出 bucket 树，按 registry 解析出登记文件，写 `<work-dir>/runs/<run-id>/snapshot.json` 与 `run.json`；不下载正文；直连失败自动落到 `https://hf-mirror.com` |
| `ingest` | `--work-dir` `--run-id` 或 `--resume <work-dir>/runs/<run-id>`；`[--sources sources.toml]` `[--free-tpm N]` `[--pro-tpm N]` `[--max-chunks N]` `[--max-sources N]` `[--base-url URL ...]` | 流式读取、适配、清洗、分块、嵌入；写 `shards/`、`report.json`、`manifest_input.json` 与原子 checkpoint；同命令重跑即续跑；`--max-chunks`/`--max-sources` 主动停止会把运行标为 `partial_run=true` |
| `pack` | `--run-dir` `--out-dir` `--version` `[--sources sources.toml]` | 仅接受 `completed=true` 且 `partial_run=false` 的 run；组装 `<out-dir>/kb-<version>/`（`chunks.sqlite`、`vectors.f32`、`manifest.json`、`manifest.sha256`）并校验 |
| `validate` | `--package`（必填）`[--full]` | 校验包结构、manifest、行数、FTS 一致性、引用完整性与抽样向量/范数；这些检查始终执行。`--full` 仅额外校验 manifest 中记录校验和的文件（`chunks.sqlite`、`vectors.f32`）的 sha256 |
| `install-package` | `TAR`（位置参数）`--sha256 FILE` `--data-dir DIR` | 校验 tarball sha256 → 安全解压到 `packages/.incoming-*` → `validate_package(full=True)` → 移动到 `packages/<version>` → 原子写 `current.json`；失败时清理 incoming 且指针不变 |
| `activate` | `--data-dir DIR` `--version VERSION` | 仅重写 `current.json` 指向 `packages/<version>`（回滚用）；不复制包文件 |
| `serve` | 无参数 | 读取 env，加载当前包并启动 `0.0.0.0:${KB_PORT:-8080}`；`/healthz` 匿名返回 `{"status":"ok","kb_version":"...","ready":true}`，其余路径要求 Bearer |
| `eval` | `--package P` `--queries Q` `--report R` `[--require-healthy]` | 离线/在线检索评估，写 JSON 报告（见下文） |

本地小规模真实流程（操作者先把 `SILICONFLOW_API_KEY` 注入当前进程，密钥不打印）：

```bash
# 1) 快照 + 构建（示例工作目录）
uv run --directory kb cyberkb snapshot --work-dir <work-dir> --run-id smoke
uv run --directory kb cyberkb ingest   --work-dir <work-dir> --run-id smoke \
  --max-chunks 1000 --max-sources 3
#    注意：以上两个 stop 限制在默认 sources.toml 上会得到 partial run，
#    只能用于观察/续跑；要 pack 必须让 run 自然完成（去掉限制或使用小 registry）。

# 2) 打包、校验、生成归档（.tar.zst + .tar.zst.sha256）
uv run --directory kb cyberkb pack --run-dir <work-dir>/runs/<run> \
  --out-dir <out-dir> --version <kb_version>
uv run --directory kb cyberkb validate --package <out-dir>/kb-<kb_version> --full
uv run --directory kb python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path('<out-dir>/kb-<kb_version>'), Path('<out-dir>/kb-<kb_version>.tar.zst'), level=3)"

# 3) 本地临时 serve（随机 token 只用环境变量注入，勿打印）
uv run --directory kb cyberkb serve
```

Windows PowerShell 等价写法（临时目录、随机 token 不打印；同样先由操作者注入
`SILICONFLOW_API_KEY`）：

```powershell
$tmp = Join-Path $env:TEMP ("cyberkb-smoke-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$work = Join-Path $tmp "work"; $out = Join-Path $tmp "packages"
$version = "smoke-" + (Get-Date -Format "yyyyMMddHHmmss")
uv run --directory kb cyberkb snapshot --work-dir $work --run-id smoke
uv run --directory kb cyberkb ingest   --work-dir $work --run-id smoke --max-chunks 1000 --max-sources 3
# 仅当 run 为 completed 且非 partial 时才可 pack：
uv run --directory kb cyberkb pack --run-dir "$work/runs/smoke" --out-dir $out --version $version
uv run --directory kb cyberkb validate --package "$out/kb-$version" --full
uv run --directory kb python -c "from pathlib import Path; from cyberkb.package import create_archive; create_archive(Path(r'$out/kb-$version'), Path(r'$out/kb-$version.tar.zst'), level=3)"
$env:KB_DATA_DIR = $tmp; $env:KB_PACKAGE_DIR = "$out/kb-$version"
$env:KB_PORT = "18080"
$env:KB_AUTH_TOKEN = -join (1..32 | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
uv run --directory kb cyberkb serve
# 另开终端：curl.exe -s http://127.0.0.1:18080/healthz
```

### 真实小规模冒烟脚本 `kb/scripts/live_smoke.sh`

```bash
# 需用 WSL/Linux/macOS 的 bash 运行（脚本依赖 pkill/pgrep 清理进程树；Windows Git Bash 仅用于 bash -n）
export SILICONFLOW_API_KEY="<operator-injected>"   # 仅示例占位；推荐由外部进程注入
bash kb/scripts/live_smoke.sh
```

脚本（`set -euo pipefail`）在 `mktemp -d` 临时目录内执行完整链路：从 `sources.toml` 取
3 个小体积权威 MITRE 来源生成临时 registry → `snapshot` → `ingest --max-chunks 1000
--max-sources 3` → 解析 `report.json`，若 `partial_run=true` 则对同一 run 去掉限制续跑
`ingest`，要求 `completed=true` 且 `partial_run=false` 后才 `pack` → `validate --full` →
后台 `serve`（`uv run --directory kb python -m cyberkb serve`，`KB_PACKAGE_DIR` 指向新包、
随机 48 位 hex `KB_AUTH_TOKEN`、临时空闲 `KB_PORT`）→ 轮询 `/healthz`（最多 90s，确认
`ready=true` 且 `kb_version` 匹配）→ Python MCP 客户端执行 `initialize`、`tools/list`
（断言 5 个工具）、`kb_stats`、`kb_search` → 清理时按进程树终止服务并删除临时目录
（`KB_SMOKE_KEEP=1` 保留用于排障）。脚本不打印环境变量值，也不写仓库；healthz 失败时
打印的 serve 日志尾部同时脱敏临时 token 与 `SILICONFLOW_API_KEY`。`SILICONFLOW_API_KEY`
为空时立即以退出码 2 终止并提示导出变量（不回显值）。在 Windows Git Bash/MSYS/Cygwin
下脚本直接以退出码 2 拒绝执行（无法可靠清理 `uv`/Python 子进程树），请改用 WSL/Linux。
使用小 registry 的原因：默认 registry 上 `--max-chunks/--max-sources` 主动停止会得到
partial run，`pack` 按契约拒绝 partial run。

语法检查（Windows 上可用 WSL 或 Git Bash 的 GNU bash）：
`bash -n kb/scripts/live_smoke.sh`。

### 向量检索性能脚本 `kb/scripts/bench_vector_search.py`

```bash
uv run --directory kb python scripts/bench_vector_search.py --rows 900000 --dim 1024
# 快速自检：
uv run --directory kb python scripts/bench_vector_search.py --rows 20000 --dim 1024 --queries 20
```

参数：`--rows`（默认 `900000`）、`--dim`（默认 `1024`）、`--block-rows`（默认 `32768`）、
`--queries`（默认 `100`）、`--top-k`（默认 `50`）、`--seed`（默认 `0`）。脚本在导入
numpy/`cyberkb` 之前把 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、
`NUMEXPR_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS`、`BLIS_NUM_THREADS` 强制设为 `"1"`
（覆盖调用方环境），确保 `block @ q` 单线程执行，并在输出 `thread_env` 字段报告生效值。
脚本在 `tempfile.TemporaryDirectory()` 内用 `np.memmap` 分块写入随机 L2 归一化 float32 向量
（不留下持久文件），用 `VectorIndex(path, n=rows, dim=dim, block_rows=block_rows)`
单线程执行 1 次预热 + `--queries` 次查询，输出 JSON：
`{rows, dim, block_rows, queries, top_k, fill_s, min_ms, p50_ms, p95_ms, max_ms,
peak_rss_mb, rss_method, platform, thread_env}`。p50/p95 复用 `cyberkb.eval._percentile_nearest_rank`
（最近秩，无插值）；峰值 RSS 在 Windows 用 `psapi.GetProcessMemoryInfo` 的
`PeakWorkingSetSize`，POSIX 用 `resource.getrusage(RUSAGE_SELF).ru_maxrss`。
`--rows 900000 --dim 1024` 需要临时磁盘约 3.7 GB（3.43 GiB，`rows×dim×4` 字节）并在运行结束时释放；
上线前在目标 Altare/工作站运行 `--rows 900000` 并确认 p95 与 RSS 可接受（非 CI 门禁）。

## 评估 `cyberkb eval`

`run_eval(kb, queries_path, report_path)` 对输入 JSONL 中每条 query 调用
`kb.search(query, top_k=8)`，将 JSON 报告原子写入 `report_path` 并返回同一字典。
报告不含完整文档正文、不含命中/目标标题原文、不含原始 query 文本、不含任何密钥/token。

输入 JSONL（UTF-8，每行一个对象，空行跳过）：

```json
{"qid": 0, "query": "<query text>", "targets": ["<parent_id>", "..."], "qtype": "qa"}
```

- `qid`：字符串或整数（非 bool），非空且全文件唯一；`query`：非空字符串；`targets`：
  字符串数组（可为空数组 `[]`；空数组视为 miss，不报错）；`qtype` 可选，缺省/`null`
  归一化为 `"unspecified"`。
- 非法 JSON、缺字段、类型错误、重复 `qid`、空文件等抛 `EvalInputError`
  （`ValueError` 子类，含文件名与行号），CLI 退出码 1 且不写报告。
- 未知 target（`kb.get(target_id, max_chars=0)` 返回 `found=false`）不报错，计入
  `unknown_targets`，不参与 strict 或 title 命中，也不阻断其它 target。
- 标题解析只通过公开 `KnowledgeBase.get(parent_id, max_chars=0)` 读取 `found` 与 `title`；
  不写入报告。

指标定义：

| 指标 | 定义 |
| --- | --- |
| strict `hit@1` / `hit@8` | 前 1 / 前 8 个返回 hit 中任一 `parent_id ∈ targets`（空 targets 或仅未知 targets 恒为 miss） |
| `title_hit@1` / `title_hit@8` | 命中 hit 的标题归一化后与任一已知 target 标题归一化匹配；归一化：小写、`_` 替换为空格、压缩空白并 strip；匹配：归一化后相等，或**两者长度均 ≥12** 且一方为另一方子串 |
| `degraded_rate` | 该分组中含至少一个 `degraded` 代码的 query 占比 |
| `p50_ms` / `p95_ms` | `time.perf_counter()` 包围 `kb.search(query, top_k=8)` 的毫秒耗时，按最近秩法（升序排序后取 `ceil(p/100 × n)` 位，1-based，无插值） |
| `unknown_targets` | 各 query `targets` 中未知 parent_id 总数（按出现去重） |

报告结构（`schema_version=1`）：`schema_version`、`kb_version`、`queries_file`、
`top_k`、`metric_definitions`、`title_substring_min_len`、`overall`、`by_qtype`、
`gate`、`queries`。每个聚合分组字段：`n`、`hit@1`、`hit@8`、`title_hit@1`、
`title_hit@8`、`degraded_rate`、`p50_ms`、`p95_ms`、`unknown_targets`；`by_qtype`
按 `qtype` 升序分组。每条 `queries[i]` 记录：`qid`、`qtype`、`strict_rank`、
`title_rank`（首次命中 rank 或 `null`）、`hit@1`、`hit@8`、`title_hit@1`、
`title_hit@8`、`degraded`（去重保序的代码列表）、`degraded_flag`、`latency_ms`、
`n_targets`、`unknown_targets`、`hits`（每项：`rank`、`chunk_id`、`parent_id`、
`source_id`、`kind`、`score`、`rerank_score`、`authority`、`synthetic`）。
`gate` 字段：`min_hit_at_8`（=`0.70`）、`hit_at_8`、`hit_at_8_pass`、`degraded_queries`、
`degraded_pass`、`healthy`。

`--require-healthy`：报告**总是先写入**，之后若 `healthy` 为 false 则以退出码 `1` 结束。
`healthy = (degraded_queries == 0) 且 (overall strict hit@8 >= REQUIRE_HEALTHY_MIN_HIT_AT_8)`，
其中 hit@8 使用未四舍五入的原始 `命中数 / n` 与阈值 `0.70` 比较（例如 10 条中 7 条命中
恰好通过，6/10 失败）。默认（不加 `--require-healthy`）即使降级或低 hit@8 也退出 `0`。

退出码：`0` 成功（默认模式；或 `--require-healthy` 且 healthy）；`1` 包/输入/IO/运行时
错误，或 `--require-healthy` 门禁失败；`2` 环境/配置错误（如 `SILICONFLOW_API_KEY`
缺失/为空、`KB_PORT` 非法、参数用法错误）。

`eval` 需要 `SILICONFLOW_API_KEY`（通过 `ModelRouter(api_key, settings, mode="query")`
执行真实查询路径的 embedding/rerank），打开包使用 `KnowledgeBase.open(package_dir,
router=router, settings=settings)`，结束时关闭 KB 与 router。报告不写密钥或内容。

```bash
uv run --directory kb cyberkb eval \
  --package <out-dir>/kb-<kb_version> \
  --queries <queries.jsonl> \
  --report <report.json> \
  --require-healthy
```

## 索引包格式

`pack` 生成的目录名固定为 `kb-<version>`（version 匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`）：

| 文件 | 内容 |
| --- | --- |
| `chunks.sqlite` | 表 `meta`（schema_version、kb_version、embedding/chunking 等）、`sources`、`parents`（parent_id、source_id、kind、title、metadata、content、n_chunks）、`chunks`（id、parent_id、source_id、kind、title、content、token_count、chunk_index、authority、synthetic）及 FTS5 虚表 `chunks_fts`（unicode61 remove_diacritics 2，external content） |
| `vectors.f32` | 小端 float32 向量矩阵，形状 `(chunks, 1024)`，L2 归一化；行顺序与 `chunks.id` 一一对应 |
| `manifest.json` | `schema_version=1`、`kb_version`、`created_at`、`bucket{repo_id, listed_at}`、`embedding{provider="siliconflow", dimensions=1024, normalization="l2", free_model, pro_model}`、`rerank{provider, free_model, pro_model}`、`chunking{tokenizer, target_tokens, min_tokens, max_tokens, overlap_ratio}`、`files[]`（path、size、xet_hash、sha256、records、chunks、tokens、quarantine）、`counts`、`checksums{chunks.sqlite, vectors.f32}` |
| `manifest.sha256` | `<manifest.json 的 sha256>  manifest.json` |

归档由 `cyberkb.package.create_archive(package_dir, out_tar, level=3)` 生成：
`<out_tar>`（`kb-<version>.tar.zst`，USTAR、确定性排序、zstd 压缩、归档根目录 `kb-<version>`）
与同名 `.tar.zst.sha256`（内容 `<sha256>  kb-<version>.tar.zst`）。同一包重复归档得到相同
digest。`install-package` 校验 tarball sha256 后在 `data-dir/packages/.incoming-*` 安全解压、
`validate_package(full=True)`、移动到 `packages/<version>`，最后原子写 `current.json`；
任一步失败退出非零、清理 incoming、`current.json` 不变。

## ARTEX 接入与回滚

ARTEX 侧复用现有远程 MCP 能力，不改 Go 业务代码。`cyberkb` MCP 记录通过 UI 或
`POST /api/mcp` 保存（`env` 字段即发送给 `/mcp` 的 HTTP headers）：

```json
{
  "name": "cyberkb",
  "transport": "http",
  "url": "http://<altare-host>:8080/mcp",
  "env": {"Authorization": "Bearer <KB_AUTH_TOKEN>"},
  "enabled": true
}
```

保存后还需在 Agent 可见性设置中启用该 MCP，使声明 `mcps: cyberkb` 的 skill
（`skills/cyber-kb/SKILL.md`）解锁 5 个工具（`kb_search`、`kb_get`、`kb_bug`、
`kb_list_sources`、`kb_stats`）。跨公网访问必须由 Altare 平台或前置反向代理提供 HTTPS，
不允许裸 HTTP 携带 Bearer token。回滚只通过维护容器执行
`cyberkb activate --data-dir /data/kb --version <previous>` 并重启 App，ARTEX 的 MCP URL
与 Token 配置无需修改。详细发布/传输/安装步骤见 [`deploy/README.md`](deploy/README.md)，
Colab 构建步骤见 [`colab/README.md`](colab/README.md)。

## 成本、时间与容量估算

| 项 | 估算 |
| --- | --- |
| 全量嵌入 tokens | 约 430–500M（语料测得约 1.8 tokens/word） |
| 全量 chunks | 约 80–90 万 |
| 免费 600k tokens/min | 约 12–14 小时（可断点续跑） |
| Pro 1M tokens/min | 约 7–8 小时 |
| 默认 Pro 优先（Pro 1M tokens/min，额度耗尽/429/失败回退免费；Colab 参数 `--free-tpm 1100000`） | 约 7–8 小时；全量走 Pro 按 0.07 元/1M tokens 约 ¥30–35，额度用尽后自动回退免费 |
| `vectors.f32`（90 万 × 1024 × 4 B） | 约 3.5 GB |
| `chunks.sqlite` | 约 5–8 GB |
| 压缩归档 `kb-<version>.tar.zst` | 约 5–8 GB |
| 运行时当前版本 | 约 10–12 GB |
| 保留旧版本升级峰值 | 约 35–45 GB（首次安装约 15–20 GB；Colab Drive 预留 ≥25 GB） |

成本/耗时基于本地试验与常量估算，不是账单承诺；实际以运行报告
（`report.json` 的 `tokens_by_model`、`models_used`、`cost_cny`，其中免费回退会体现为
免费模型用量）和 SiliconFlow 控制台为准。上线前用 `df -h` 实测 U3 卷空间（保留旧版本
建议 ≥45 GB）。

## 已验证事实与未验证项

已验证（来自本轮本地试验、离线/线上测试与本地验收；试验与验收产物只在本地临时目录，不入库；测试见 `kb/tests/`）：

- 免费 Embedding 5 分钟稳态约 600,254 tokens/min（`--free-tpm 600k` 档），0 错误、0 次 429；
  提高到约 1.1M tokens/min 会出现周期性 429（5 分钟样本 2 次 429，含 65s 冷却后有效
  约 742,065 tokens/min）。
- Pro Embedding 5 分钟稳态约 1,002,138 tokens/min，0 错误、0 次 429。
- 免费与 Pro 向量余弦相似度约 0.99994–0.99996，与同模型重复调用的非确定性同量级，
  免费/Pro 切换无需重建索引。
- 40 条 query、7600 chunks（7484 parents、约 1,047,511 words；qa 30 条、structured 10 条）
  的试验：rerank 模式 strict hit@1 0.625、strict hit@8 0.70，title_hit@1 0.85、
  title_hit@8 1.0；qa strict hit@8 0.6/title@8 1.0，structured strict@8 1.0/title@8 1.0。
  该 0.70 的 strict hit@8 是 `REQUIRE_HEALTHY_MIN_HIT_AT_8` 的基线来源。
- 查询延迟分解（40 query 试验，秒）：query_embed p50 0.174 / p95 0.251；
  dense_search_ft_dot p50 0.001 / p95 0.001；bm25_sqlite p50 0.002 / p95 0.004；
  rerank_api p50 0.804 / p95 1.261（均值 0.865）。190 万 tokens 规模嵌入试验中
  embed 共 1,890,692 tokens、有效约 1,097,198 tokens/min、429 重试 0 次。
- 本地 `bench_vector_search.py --rows 20000 --dim 1024 --queries 20` 自检（Windows）：
  p50 1.099 ms、p95 1.458 ms、max 1.754 ms、峰值 RSS 189.4 MB（`psapi.GetProcessMemoryInfo`）。
- 90 万向量基准（2026-12-25，Windows 单线程，`--rows 900000 --dim 1024 --queries 100 --top-k 50`）：
  fill 11.255 s；min 138.25 ms、p50 149.812 ms、p95 157.079 ms、max 165.415 ms；峰值 RSS
  3692.1 MB（`psapi`，包含 mmap 写入页）；六个线程环境变量均为 `"1"`；临时磁盘约 3.43 GiB
  在运行后释放。这是工作站结果，不代表 Altare 容器内数值。
- 真实小规模验收（2026-12-25，Windows 原生等价流程）：从 `sources.toml` 取 3 个 MITRE 来源
  （297 chunks / 297 parents、31,708 tokens、仅免费 `BAAI/bge-m3`）完成 `snapshot` →
  `ingest --max-chunks 1000 --max-sources 3`（一次 `completed=true`、`partial_run=false`）→
  `pack` → `validate --full` → `create_archive` → `serve` + `/healthz` → Python MCP 客户端
  （5 工具、`kb_stats`、`kb_search`，0 降级）→ Go `TestKBCyberKBRemoteMCP` PASS →
  `eval --require-healthy` 10 条查询（strict hit@1/hit@8 = 1.0、`degraded_rate=0.0`、
  p50 689.07 ms / p95 842.93 ms、`healthy=true`）。4 个 live 门控测试（SiliconFlow 免费
  embedding、真实 `BAAI/bge-m3` tokenizer、HF bucket 树/xet_hash、HF 训练/技巧适配）全部
  passed。WSL 内未安装 `uv`，因此 `live_smoke.sh` 本体仅做了 `bash -n` 与 Windows Git Bash
  拒绝守卫验证，完整链路由上述等价原生命令执行。
- 离线测试覆盖评估指标/门禁/无泄漏、包构建与校验、降级路径、MCP 鉴权与 5 个工具。

未验证 / 仍需后续观察（不阻塞上线，但上线前/后需实测或持续观察）：

- Pro 模型的精确 TPM 上限（仅验证到 1.0M tokens/min 档稳定）。
- Altare 容器/目标卷上的 80 万–90 万 chunks 实际延迟与 RSS（本机基准见上；部署环境仍需
  运行 `bench_vector_search.py --rows 900000 --dim 1024` 复测）。
- 数小时连续 ingest 稳定性（当前最长只有 5 分钟压测；Colab 长时间运行需观察断线与续跑）。
- 真实 SiliconFlow 供应商故障/超时下的降级演练（现有测试使用 fake router / 本地服务）。
- 真实账户余额与限流等级：`/v1/user/info` 返回 410，需在 SiliconFlow 控制台人工查看。
- 全量 90 万 chunks 的实际包大小、耗时与费用（上表为估算）。
- U3 持久卷实际可用空间与 UID 10001 写权限（上线前 `df -h` 与首次安装验证）。

## 相关文档

- [`colab/README.md`](colab/README.md)：Colab 上挂载 Drive、拉代码、注入 Secrets、
  构建/续跑、打包与归档、Drive → U3 传输的逐步清单。
- [`deploy/README.md`](deploy/README.md)：镜像构建推送、Drive → U3 staging 传输、
  U3 目录/维护容器/安装/回滚、Altare App 环境变量与只读挂载、浏览器操作边界。
- `../skills/cyber-kb/SKILL.md`：ARTEX skill 契约（工具使用与不可信内容提示）。
