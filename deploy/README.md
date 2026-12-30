# CyberKB 发布、安装与人工操作手册

本文件只记录人工发布/安装/回滚操作与验收命令，**不新增任何服务端行为**，也不由测试或
CI 自动执行。命令中的 `<owner>`、`<image>`、`<u3-cyberkb>`、`<kb_version>`、`<previous>`、
`<commit12>`、`<digest>`、`<bucket>`、`<altare-host>` 由操作者替换；所有凭据只从环境变量
或密码管理器读取，不写进命令行参数、README、脚本或 shell 历史。

> **执行方式（浏览器操作）**：需要手动在浏览器中操作的步骤（Altare 控制台/App 管理、
> U3 控制台分片上传、镜像仓库网页认证等），执行 agent 直接调用 `@browser` / browser
> 工具自行完成，不再停下交由 Kestrel 手动操作；命令行步骤由执行 agent 在终端执行。
> 仅当浏览器不可用（如桌面端未连接、需要人工登录而无法自动化），或动作具有真实世界
> 副作用（发布/推送镜像、删除旧包或 staging、发送等）时，才先向 Kestrel 报告或确认。

## 首次部署前置确认（人工逐项确认）

1. **Altare 节点与 App**：能创建 `linux/amd64`、单副本、常驻的 Docker App；能注入
   `KB_AUTH_TOKEN`、`SILICONFLOW_API_KEY`、`KB_DATA_DIR=/data/kb`、可选 `KB_PORT=8080`；
   能把持久卷挂到 `/data/kb`；ARTEX 能访问该 App 地址。跨公网时必须由 Altare 平台或
   前置反向代理提供 HTTPS，裸 HTTP 不允许携带 Bearer token。
2. **运行时卷语义**：U3 下 `<u3-cyberkb>/runtime` 必须是支持 POSIX 原子重命名
   （`os.replace`）、`fsync` 和只读挂载的持久卷。如果 U3 只有 S3 对象接口，它只能用于
   staging，不能直接当运行时 `/data/kb`；此时运行时改用一块满足上述语义的持久卷。
3. **镜像引用方式二选一**，首次部署前定死并记入发布记录：
   - **A（默认）**：私有 GHCR 包 `ghcr.io/<owner>/cyberkb`，操作者手动 push，Altare 用
     digest 拉取；需在 Altare 一次性配置 registry 拉取凭据。
   - **B（Altare 无法拉外部 registry 时）**：使用平台 Git/源码构建，仓库 URL、commit、
     Dockerfile 路径 `kb/Dockerfile`、构建上下文 `kb/`、平台 `linux/amd64`；无 registry
     push 步骤，以平台返回的构建版本作为不可变引用。
4. **U3 目录**：在卷根 `<u3-cyberkb>` 下预先建 `runtime/` 与 `staging/`；staging 按
   `<kb_version>/` 分目录。上传通道在下面“索引包传输”中按 U3 实际能力二选一。

### Altare App 配置示例

环境变量（凭据值只从密码管理器/环境变量注入，本文用占位符）：

```text
KB_DATA_DIR=/data/kb
KB_PORT=8080
KB_AUTH_TOKEN=<32+ character random token>
SILICONFLOW_API_KEY=<SiliconFlow API key>
```

只读挂载与端口（示例，字段名按 Altare 控制台实际 UI 填写）：

```yaml
image: ghcr.io/<owner>/cyberkb@sha256:<digest>   # 或方式 B 的平台不可变构建版本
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

服务容器只挂 `<u3-cyberkb>/runtime` → `/data/kb:ro`；不挂 staging、不挂 Drive、不挂 Google
Drive 凭据。镜像入口固定为 `cyberkb serve`，默认以 UID 10001 运行，暴露 8080，
`HEALTHCHECK` 访问 `/healthz`。

## 1. 镜像发布（`kb/Dockerfile` → Altare）

1. 只在干净 commit 上发布：`git status --porcelain` 必须为空；用
   `git rev-parse --short=12 HEAD` 得到 `<commit12>`，镜像 tag 固定为 `sha-<commit12>`。
   同一 tag 不重复推送不同内容，不使用 `:latest` 作为 Altare 的引用。
2. 由操作者手动登录镜像仓库，令牌从环境变量/密码管理器通过 `--password-stdin` 传入，例如
   `printf '%s' "$GHCR_TOKEN" | docker login ghcr.io -u <owner> --password-stdin`；不要把
   令牌写在命令参数或命令记录里。
3. 操作者手动构建并推送：

   ```bash
   docker buildx build --platform linux/amd64 \
     -t ghcr.io/<owner>/cyberkb:sha-<commit12> --push kb/
   ```

   CI 不在本轮范围；本地 `docker build` 只做验证，不替代这一步。push 属于真实世界副作用，
   执行前先向 Kestrel 确认。
4. 记录 digest 并固定引用：`docker buildx imagetools inspect
   ghcr.io/<owner>/cyberkb:sha-<commit12>`，把 Altare App 的镜像字段填为
   `ghcr.io/<owner>/cyberkb@sha256:<digest>`；发布记录登记 commit、tag、digest、操作时间。
   走方式 B 时改为登记平台构建 ID/不可变版本和 commit，后续维护容器也必须使用同一已确认
   镜像（下文的 `<image>` 即该 digest 引用或平台构建版本）。
5. 首次在 Altare 启动后，按“上线顺序与验收门禁”检查 `/healthz`、Go 契约测试和一次真实
   检索；镜像推送成功本身不算上线完成。

## 2. Drive → U3 索引包传输

固定契约：传输只写 `<u3-cyberkb>/staging/<kb_version>/kb-<kb_version>.tar.zst` 与同名
`.sha256`，不直接改 `runtime/current.json` 或 `runtime/packages/`。

1. 离开 Colab 前先在 Drive 校验，失败就重新 `pack`，不得传输：

   ```bash
   cd /content/drive/MyDrive/cyberkb/packages
   sha256sum -c kb-<kb_version>.tar.zst.sha256
   ls -lh kb-<kb_version>.tar.zst kb-<kb_version>.tar.zst.sha256
   ```

   把文件的 sha256 与大小（不是密钥）登记到发布记录。

2. **通道 A（U3 提供 S3 兼容接口，推荐）**：在 Colab 用 rclone 一次性配置 U3 remote
   （endpoint、bucket、access key、secret key 来自 Colab Secrets 或密码管理器；临时配置
   文件权限 600，不放共享 Drive、不进仓库、不打印内容），把 remote 命名为 `u3`，然后执行：

   ```bash
   rclone copyto /content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst \
     u3:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst
   rclone copyto /content/drive/MyDrive/cyberkb/packages/kb-<kb_version>.tar.zst.sha256 \
     u3:<bucket>/cyberkb/staging/<kb_version>/kb-<kb_version>.tar.zst.sha256
   rclone ls u3:<bucket>/cyberkb/staging/<kb_version>/
   ```

   核对文件名与大小；失败的传输重传到同一 staging 目录覆盖，不触碰 runtime。

3. **通道 B（U3 只支持控制台/浏览器上传）**：先把两个文件从 Drive 下载到有足够空间的
   工作站（可用空间至少为压缩包的 2 倍，即约 16 GB 以上），本地复核 sha256 后，由执行
   agent 直接调用 browser 工具在 Altare U3 控制台执行分片/可续传上传放进
   `staging/<kb_version>/`；上传中断就续传或覆盖同名文件。只有浏览器不可用时才停下报告
   Kestrel。不允许把 Drive 挂进运行中的服务容器，或用服务容器的 `/data/kb` 暂存。

4. 目标端必须复核后再安装（`install-package` 内部还会再校验一次）。用维护镜像只读挂载
   staging 执行：

   ```bash
   docker run --rm --platform linux/amd64 --entrypoint sh \
     --workdir /staging/<kb_version> \
     -v <u3-cyberkb>/staging:/staging:ro \
     <image> -c 'sha256sum -c kb-<kb_version>.tar.zst.sha256'
   ```

   校验失败就重新上传，不执行安装；不要用对象存储的 ETag 代替内容 sha256。

## 3. U3 目录、维护容器与安装/回滚

**挂载映射：**

- 服务容器：`<u3-cyberkb>/runtime` → `/data/kb:ro`；不挂 staging、不挂 Drive、不挂 Google
  Drive 凭据。环境变量为 `KB_DATA_DIR=/data/kb`、`KB_AUTH_TOKEN`、`SILICONFLOW_API_KEY`，
  端口 `8080`。
- 维护容器：同一个发布镜像，`--entrypoint cyberkb` 覆盖服务入口；`<u3-cyberkb>/runtime` →
  `/data/kb` 可写，`<u3-cyberkb>/staging` → `/staging:ro`。同一时间只运行一个维护容器；
  服务容器可以保持运行，因为它在启动时读取 `current.json`，但安装或回滚成功后必须重启
  App 才能加载新指针。
- 权限：镜像默认以 UID 10001 运行。U3 持久卷必须允许该 UID 写 `runtime/`；若卷由宿主机
  用户所有，先授予 UID 10001 写权限，或在维护容器上显式以对该目录有写权限的 UID 运行。
  写权限只给维护容器，服务容器始终只读。
- 容量：按当前估算，runtime 当前版本约 10–12 GB、新版本解压后的 incoming 约 10–12 GB、
  staging tar 约 5–8 GB；保留旧版本升级时峰值约 35–45 GB。首次安装至少需要容纳 tar +
  解压包（约 15–20 GB）。上线前用 `df -h` 实测；若可用空间不足 45 GB 且需要保留旧版本
  回滚，先人工清理更旧的 `packages/<version>` 和已安装版本的 staging tar，不要边删边安装。
  删除属于真实世界副作用，执行前先向 Kestrel 确认。

**安装（由操作者执行）：**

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

`install-package` 负责校验 tarball sha256、安全解压到 `runtime/packages/.incoming-*`、
执行 `validate_package(full=True)`、移动到 `runtime/packages/<kb_version>`，最后原子写
`runtime/current.json`。失败时退出码非零、清理 incoming、`current.json` 不变；不能用手工
复制文件或手改 JSON 代替。成功后需要重启 Altare 上的单个 Docker App；若该步骤在 Altare
控制台完成，执行 agent 直接用 browser 工具操作并重启，不交给 Kestrel 手动点击。随后访问
`<base-url>/healthz` 确认 `kb_version` 已切换且 `ready=true`，再运行
`TestKBCyberKBRemoteMCP` 并在 ARTEX 里做一次真实 `kb_search`/`kb_get`。ARTEX 的 MCP
URL/Token 配置不需要改动。

**回滚（由操作者执行）：**

```bash
docker run --rm --platform linux/amd64 \
  --entrypoint cyberkb \
  -v <u3-cyberkb>/runtime:/data/kb \
  <image> \
  activate --data-dir /data/kb --version <previous>
```

随后重启 App（Altare 控制台操作同样由执行 agent 用 browser 工具完成），确认 `/healthz`
显示旧版本，再跑一次 Go 契约测试。`<previous>` 包必须仍在 `runtime/packages/` 中；新版本
稳定前不要删除当前版本和上一版本。确认稳定后，才清理更旧的包、staging tar 和异常残留的
`.incoming-*` 目录；删除属于真实世界副作用，执行前先向 Kestrel 确认。

## 上线顺序与验收门禁

1. **代码完成与镜像固定**：`uv run --directory kb pytest -q` 全绿；
   `go test ./server -run '^(TestCyberKBSkillDeclaresGate|TestShippedSkillsParse)$' -count=1`
   全绿；本地 `docker build --platform linux/amd64 -t cyberkb:dev kb/` 验证通过。正式发布
   时按“发布、安装与人工操作清单”执行；push 镜像/发布属于真实世界副作用，执行前先向
   Kestrel 确认，Altare 固定使用 digest（或方式 B 的平台构建版本）。
2. **真实小规模验收**：至少 1,000 真实 chunks 走完 snapshot→ingest→pack→validate→serve→
   `mcphttp` 契约测试→eval；记录实际 tokens、耗时、降级/429 次数，不写入任何密钥。
3. **上线前容量与前置检查**：按“首次部署前置确认”核实 `linux/amd64` 单副本节点、环境
   变量注入、`runtime` 只读挂载与维护容器写权限；在 Altare/工作站运行
   `uv run --directory kb python scripts/bench_vector_search.py --rows 900000 --dim 1024`，
   确认 dense p95 与 RSS 可接受；用 `df -h` 确认 U3 持久卷可用空间满足安装峰值（保留
   旧版本时约需 35–45 GB，建议 ≥45 GB；不足时先按清单清理旧包和旧 staging tar）。
4. **全量构建**：`cyberkb ingest` 默认 Pro 优先（`Pro/BAAI/bge-m3`，1M tokens/min），
   遇到 429/5xx/网络故障或额度/余额耗尽时自动回退免费 `BAAI/bge-m3`（额度耗尽后跳过
   Pro 1 小时再探测，免费桶 `--free-tpm` 默认 600k，Colab 驱动用 `--free-tpm 1100000`）；
   约 7–8 小时。全量走 Pro 约 ¥30–35（0.07 元/1M tokens 常量估算），实际受账户余额约束；
   模型用量记录在 `report.json` 的 `models_used`、`tokens_by_model` 与 `cost_cny` 中。
5. **传包与校验**：按“Drive → U3 索引包传输”的通道 A 或通道 B 把
   `kb-<kb_version>.tar.zst` 与 `.sha256` 放到 `staging/<kb_version>/`，在目标端用维护镜像
   执行 `sha256sum -c` 通过；此时 `runtime/current.json` 不变。
6. **安装切换**：按“U3 目录、维护容器与安装/回滚”用同一发布镜像执行 `install-package`
   并校验通过 → 重启单个 Docker App → `/healthz` 显示新的 `kb_version` 且 `ready=true` →
   `TestKBCyberKBRemoteMCP` 通过 → ARTEX 用 `cyberkb` MCP + `cyber-kb` skill 做一次真实
   `kb_search`/`kb_get`。失败或质量问题用维护容器执行
   `activate --version <previous>` 回滚并重启，不改 MCP 配置。
7. **仍需后续观察（不阻塞上线）**：Pro 精确 TPM 上限、连续数小时 ingest 稳定性（当前
   最长 5 分钟压测）、80 万–90 万规模下的 dense 实测延迟、真实供应商故障下的降级演练、
   账户余额与限流等级（`/v1/user/info` 已 410，需控制台查看）。

## 验收命令速查

```bash
# 健康检查（匿名，不返回密钥）
curl -s http://<altare-host>:8080/healthz

# Go MCP 契约测试（真实服务；两变量未设时测试 skip，失败信息不打印 token）
ARTEX_KB_URL=http://<altare-host>:8080/mcp \
ARTEX_KB_TOKEN="<KB_AUTH_TOKEN>" \
  go test ./mcphttp -run '^TestKBCyberKBRemoteMCP$' -count=1

# 本地离线门禁
uv run --directory kb pytest -q
go test ./server -run '^(TestCyberKBSkillDeclaresGate|TestShippedSkillsParse)$' -count=1
```

ARTEX 侧的 MCP 注册（`POST /api/mcp` 或 UI）、Agent 可见性启用 `cyberkb` 以及回滚后
无需修改 MCP 配置的说明见 [`../README.md`](../README.md#artex-接入与回滚)。
