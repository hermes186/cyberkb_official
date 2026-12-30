# CyberKB 免费子集试点（A 方案）构建与上线计划

日期：2026-12-27
状态：历史试点计划（原 ARTEX 仓库迁入，2026-12-30 在独立仓库 `cyberkb_official` 补充说明）。本仓已包含 `sources-pilot.toml` 与对应代码（初始导入提交 `a75f499`）；文中 `985600e` / `0c43c29` 为拆分前原 ARTEX 仓库的历史提交引用，外部环境（Colab、U3、GHCR、Altare）当前状态未在本仓核实。

## 目标

在 Altare 免费套餐（15 GiB 容器磁盘 / 4 GiB RAM / 10 GB U3）内上线一个可用的 CyberKB
MCP 服务：用 43 个源（≈189 MB 原文，≈30M tokens，≈85k chunks）构建索引包
`v2026-12-27-pilot`，上传 U3 `staging/v2026-12-27-pilot/`，以 `985600e`（Pro 优先、
失败/额度耗尽回退免费）代码重建镜像，创建 Altare 免费套餐 Docker App，安装并切换
`serve`，通过 `/healthz`、Go 契约测试与 ARTEX 真实 MCP 工具验收。

不删除、不改动 U3 上已有的全量 staging（`staging/v2026-12-25/`，5.37 GiB）；不 push 代码。

## 固定命名与参数

- `run-id`: `pilot-20261227`；`KB_VERSION`: `v2026-12-27-pilot`
- 子集 registry：`sources-pilot.toml`（独立仓库根目录；原 ARTEX 仓为 `kb/sources-pilot.toml`，52 条规则 → 树解析命中 43 源、4,658 文件、
  189,285,626 bytes）
- Colab 工作目录：`/content/cyberkb`；源码解压目录：`/content/artex/kb`
- U3：endpoint `https://u3.altare.global`，bucket `cyberkb`，prefix `staging/v2026-12-27-pilot/`
- 镜像：`ghcr.io/hermes186/cyberkb:sha-<新配置提交 commit12>`，Altare 固定 digest
- Colab Secrets：`SILICONFLOW_API_KEY`、`U3_ACCESS_KEY_ID`、`U3_SECRET_ACCESS_KEY`
  （只读进环境变量，不打印）

## Task 1: 落地子集配置并本地提交

1. 新建 `kb/sources-pilot.toml`：保留 `exclude` 与 authoritative 8、curated 命中 25、
   synthetic 除 `instruct-train` 外 8、社区 2（`full-train-no-reasoning`、
   `security-code-code-train-no-reasoning`）的全部规则。
2. 验证：`Registry.load(sources-pilot.toml).resolve(tree)` 命中 43 源 / 4,658 文件 /
   189,285,626 bytes；本地 `pytest -q` 全绿。
3. 本地提交（不 push）：`docs: add pilot subset build plan` + `feat(kb): add pilot subset source registry`；
   `git status --porcelain` 为空。记录 `git rev-parse --short=12 HEAD`。
   （代码与 985600e 完全一致，新提交只新增配置/计划。）

## Task 2: Colab 构建子集包

使用 Colab tab `tab_6a4c47fc-8df4-4820-9aa4-73f69cf78572`（同 URL 的另一个 tab 不操作）。

1. 运行既有 cell1（bootstrap：Secrets → env、从 U3 下载 driver 与 `cyberkb-src-0c43c29.zip`）。
2. 运行既有 cell2（setup：解压到 `/content/artex/kb` + `uv sync --frozen`），确认
   `.venv/bin/cyberkb` 存在。
3. 新增临时 cell A：在 `/content/artex` 用内嵌的 `0c43c29→985600e` 的 `kb/src` diff
   （base64）打补丁；按白名单过滤生成 `/content/artex/kb/sources-pilot.toml`；校验
   `cyberkb` 版本/文件存在；运行
   `cyberkb snapshot --work-dir /content/cyberkb --run-id pilot-20261227 --sources sources-pilot.toml`。
4. 新增临时 cell B：用 Python 包装器运行
   `cyberkb ingest --work-dir /content/cyberkb --run-id pilot-20261227 --sources sources-pilot.toml --free-tpm 1100000 --pro-tpm 1000000`，
   每约 20 秒读取 `runs/pilot-20261227/report.json` 打印一行心跳（sources_done、chunks、
   tokens、cost_cny、models_used，`completed` 即结束）。轮询直到退出，
   期望 `completed=True partial_run=False stop_reason=completed`、43 源、成本约 ¥1–2。
5. 新增临时 cell C：`pack --run-dir /content/cyberkb/runs/pilot-20261227 --out-dir
   /content/cyberkb/packages --version v2026-12-27-pilot --sources sources-pilot.toml` →
   `validate --package /content/cyberkb/packages/kb-v2026-12-27-pilot --full` →
   `create_archive(..., level=3)` → `sha256sum -c`，记录归档字节数与 sha256。
   容量低于 15 GiB 的免费套餐预期（包约 0.65 GiB，归档约 0.37 GiB）。
6. 新增临时 cell D：用 Colab 内 boto3（`path` addressing、`when_required` checksum）
   上传 `kb-v2026-12-27-pilot.tar.zst` 与 `.sha256` 到 `s3://cyberkb/staging/v2026-12-27-pilot/`，
   用 `head_object` 核对字节数并打印 `upload ok`；不触碰 `staging/v2026-12-25/` 与 `runtime/`。
7. 清理：删除 notebook 中临时诊断/工作 cell（cell10 起），保留原本 cell1–9 内容不动。

## Task 3: 重建并推送镜像

1. `docker buildx build --platform linux/amd64 -t ghcr.io/hermes186/cyberkb:sha-<commit12> --push .`
   （独立仓库根目录；原 ARTEX 仓为 `kb/`；docker 已登录 ghcr.io；不再查询/打印令牌）。
2. `docker buildx imagetools inspect ghcr.io/hermes186/cyberkb:sha-<commit12>` 记录 digest。

## Task 4: Altare 免费套餐 Docker App 与切换

1. 用 browser 工具在 Altare 控制台（`https://console.altare.gg`）确认免费套餐、节点/App
   创建页字段；沿用已打开的 CLI 连接页（如可用）或控制台 UI 完成操作。
2. 创建单个 `linux/amd64` Docker App：
   - image：`ghcr.io/hermes186/cyberkb@sha256:<digest>`（必要时配置 GHCR 拉取凭据，经
     控制台机密字段输入，不打印）
   - env：`KB_DATA_DIR=/data/kb`、`KB_PORT=8080`、`KB_AUTH_TOKEN=<新随机 token>`、
     `SILICONFLOW_API_KEY=<SiliconFlow key>`（值只填进 UI，不回显）
   - 磁盘：持久卷 Data folder `/data/kb`（可写；由 Altare 持久卷提供，容量 ≥3 GiB）
   - 端口 8080，单副本；记录公网 URL（跨公网如为裸 HTTP 则按控制台能力确认 HTTPS /
     不可用则报告）
3. 安装包：在 Altare 控制台/CLI 找到可执行入口（CLI exec/一次性任务或 Start command
   override）对 `/data/kb` 执行
   `cyberkb install-package /staging/v2026-12-27-pilot/kb-v2026-12-27-pilot.tar.zst --sha256 ... --data-dir /data/kb`；
   若容器内不直接挂载 U3 staging，则改用任务容器/临时上传到 Data folder 的方式并记录。
   安装后默认入口恢复 `cyberkb serve` 并重启/启动 App。
4. 验收：
   - `curl -s <base-url>/healthz` → `ready=true`、`kb_version=v2026-12-27-pilot`，无密钥
   - 本地 `go test ./mcphttp -run '^TestKBCyberKBRemoteMCP$' -count=1`（ARTEX_KB_URL/
     ARTEX_KB_TOKEN 仅用环境变量或临时进程环境传入，不打印）
   - ARTEX 远程 MCP 配置指向新地址（若地址变化）：用现有 ARTEX 管理入口保存
     `cyberkb` MCP URL 与 `Authorization`，启用 agent 可见性；调用真实 `kb_search`、
     `kb_get` 各一次并记录返回摘要（不含密钥）
5. 清理临时 cell/凭据文件；提醒 Kestrel 轮换会话中曾暴露的密钥（不复述密钥值）。

## 验收清单

- [x] `sources-pilot.toml` 已随独立仓库导入（规则数与 43 源命中情况及当前全量 `pytest` 结果待按需复跑确认）
- [ ] Colab：snapshot/ingest/pack/validate --full/create_archive/sha256 全绿（外部状态未在本仓核实）
- [ ] U3 `staging/v2026-12-27-pilot/` 两对象字节数与归档 sha256 一致（外部状态未在本仓核实）
- [ ] GHCR 新 tag 镜像 digest 固定（外部状态未在本仓核实）
- [ ] Altare App 启动、`/healthz` ready 且版本正确（外部状态未在本仓核实）
- [ ] Go 契约测试通过；ARTEX 真实 `kb_search`/`kb_get` 成功（外部状态未在本仓核实）
