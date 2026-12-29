# 客户端使用指南（`levin-mcp`）

`levin-mcp` 是一个轻量级 Python `uv tool` 命令行工具，用于在本地：
1. 将远程 Levin Streamable HTTP MCP 端点桥接为标准 **stdio MCP server**（供 Claude Code、Codex、Cursor、Orca 等客户端直接挂载）。
2. 一键巡检远程插件健康状态、列出工具或直接从终端调用任意 MCP 工具。

## 1. 安装

需要 Python `>= 3.11` 与 `uv`（安装后会自动带上唯一运行时依赖 `mcp-proxy>=0.15.3`）：

```bash
# 从本地克隆的仓库以可编辑模式安装（推荐开发/本机使用）
uv tool install --force --editable /path/to/Levin-MCP

# 或普通安装
uv tool install /path/to/Levin-MCP

# 验证可执行文件路径（通常为 ~/.local/bin/levin-mcp）
which levin-mcp
levin-mcp --version
```

---

## 2. 配置与优先级

`levin-mcp` 按以下优先级解析连接参数（前者覆盖后者）：

```text
CLI 参数 > 环境变量 (LEVIN_MCP_*) > ~/.config/levin-mcp/config.toml > 内置默认值
```

内置默认主机为 `127.0.0.1`，端口为插件内置表 `8201–8212`，路径为 `/mcp`。

### 环境变量

| 变量 | 说明 |
| :--- | :--- |
| `LEVIN_MCP_HOST` | 远程服务器 IP 或主机名（如局域网示例 `192.0.2.1`） |
| `LEVIN_MCP_SCHEME` | 协议方案：`http`（默认）或 `https` |
| `LEVIN_MCP_PATH` | 端点路径（默认 `/mcp`） |
| `LEVIN_MCP_TOKEN` | Bearer 鉴权令牌（明文） |
| `LEVIN_MCP_TOKEN_ENV` | 存放 Bearer 令牌的**另一个环境变量名**（如 `MCP_PROXY_AUTH_TOKEN`） |
| `LEVIN_MCP_TIMEOUT` | HTTP 请求超时秒数（默认 `30`） |
| `LEVIN_MCP_NO_VERIFY_SSL` | 设为 `1`/`true` 时跳过 TLS 证书校验（仅限内网自签名证书） |
| `LEVIN_MCP_TRUST_ENV` | 设为 `1`/`true` 时保留终端 `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY`（默认全部剥离直连，防止代理劫持局域网请求、触发 `httpx` 的 SOCKS 报错，或因 `NO_PROXY` 含 `::1,[::1]` 触发 `httpx.InvalidURL: Invalid port: ':1]'`） |
| `LEVIN_MCP_CONFIG` | 自定义 `config.toml` 路径 |
| `LEVIN_MCP_FETCH_VIA` | `pull`/`push`/`status` 默认传输方式：`auto`（默认）、`ssh` 或 `http` |
| `LEVIN_MCP_SSH_HOST` | SSH 主机名/IP（默认复用 `host`） |
| `LEVIN_MCP_SSH_USER` | SSH 用户名 |
| `LEVIN_MCP_SSH_PORT` | SSH 端口 |
| `LEVIN_MCP_SSH_KEY` | SSH 私钥路径 |
| `LEVIN_MCP_SSH_TOOL` | SSH 传输工具：`auto`（优先 `rsync`）、`rsync` 或 `scp` |
| `LEVIN_MCP_ARTIFACT_URL` | 只读 HTTP 产物服务根地址（如 `http://<host>:8220`；配置后 `auto` 自动优先 HTTP） |
| `LEVIN_MCP_ARTIFACT_PORT` | 只读 HTTP 产物服务端口（默认 `8220`） |
| `LEVIN_MCP_ARTIFACT_TOKEN` | HTTP 产物服务 Bearer 令牌（明文） |
| `LEVIN_MCP_ARTIFACT_TOKEN_ENV` | 存放 HTTP 产物服务 Bearer 令牌的环境变量名 |

### 配置文件 `~/.config/levin-mcp/config.toml`

初始化默认配置（不会覆盖已有文件，需覆盖请加 `--force`）：

```bash
levin-mcp config init --host <host>
levin-mcp config path
levin-mcp config show
```

示例 `config.toml`（支持按插件覆盖端口、主机或自定义新插件）：

```toml
host = "<host>"
scheme = "http"
path = "/mcp"
timeout = 30
no_verify_ssl = false
# token_env = "MCP_PROXY_AUTH_TOKEN"

# 可选：产物传输与服务器状态默认配置（levin-mcp pull / push / status）
# fetch_via = "auto"            # "auto" | "ssh" | "http"
# ssh_user = "<remote-user>"
# ssh_port = 22
# ssh_key = "~/.ssh/id_ed25519"
# ssh_tool = "auto"             # "auto" | "rsync" | "scp"
# artifact_url = "http://<host>:8220"
# artifact_token_env = "LEVIN_ARTIFACTS_AUTH_TOKEN"

# 可选：单插件覆盖
# [plugins.alphafold3]
# timeout = 120
# token_env = "AF3_AUTH_TOKEN"

# 可选：自定义额外插件
# [plugins.propka3]
# port = 8213
# entry = "mcp/runner/server.py"
# description = "pKa prediction (PROPKA 3)"
```

> `levin-mcp config show` 会自动将配置文件中的明文字面量 `token = "..."` 与 `artifact_token = "..."` 脱敏显示为 `"<redacted>"`。

---

## 3. CLI 命令参考

### 3.1 `serve` 与简写：启动 stdio 桥接

```bash
# 标准写法
levin-mcp serve proteinmpnn --host <host>

# 简写（等价于 levin-mcp serve proteinmpnn ...）
levin-mcp proteinmpnn --host <host>

# 覆盖端口 / 完整 URL / 开启鉴权 / 跳过自签名 TLS 校验
levin-mcp serve alphafold3 --url https://<host>:8210/mcp --token-env AF3_TOKEN --no-verify-ssl
```

内部通过 `os.execvp` 直接替换为 `mcp-proxy --transport streamablehttp ... <url>`，无额外包装进程，信号与 stdio 流干净透传。

### 3.2 `list`：列出插件与目标 URL

```bash
levin-mcp list --host <host>
levin-mcp list --host <host> --json
```

### 3.3 `check`：端到端健康与运行时巡检

依次执行 `initialize` → `tools/list` → `health` → `preflight`（若插件暴露 `model_readiness` 也会一并检查），验证 `ok: true`、`runtime_ready: true` 以及（存在时的）`ready: true` / `model_ready: true`。任意插件失败时返回非零退出码。

```bash
# 巡检全部 12 个插件
levin-mcp check --host <host>

# 仅巡检指定插件，设置更长超时并输出 JSON
levin-mcp check proteinmpnn alphafold3 --host <host> --timeout 60 --json
```

### 3.4 `tools`：列出插件工具

```bash
levin-mcp tools proteinmpnn --host <host>
levin-mcp tools proteinmpnn --host <host> --json
```

### 3.5 `call`：直接调用单个工具

```bash
# 无参调用
levin-mcp call proteinmpnn preflight --host <host>

# 传入 JSON 参数字符串
levin-mcp call alphafold3 preflight --host <host> --args '{}'

# 从文件读取复杂参数，并打印原始 MCP envelope
levin-mcp call proteinmpnn design_sequences --host <host> --args-file params.json --timeout 180 --raw
```

### 3.6 `status`：查看服务器负载、GPU 显存与活跃任务

提交 `protenix-v2`、`alphafold3`、`bioemu2` 等大显存任务前，快速确认 GPU 显存余量、利用率、CPU/内存/磁盘以及正在运行的 Levin/GPU 进程和活跃 `job_id`（默认走 SSH 只读 Python 探针，免服务端安装；配置 `artifact_url` 或 `--via http` 时走 `GET /v1/status`）：

```bash
# 默认 SSH 探针（免服务端部署）
levin-mcp status --host <host> --ssh-user <user>

# 额外检查指定磁盘挂载点或任务状态目录，或输出 JSON
levin-mcp status --host <host> --ssh-user <user> --disk /data --job-dir /srv/levin/outputs --json

# 通过 HTTP 服务查询
levin-mcp status --via http --artifact-url http://<host>:8220 --artifact-token-env LEVIN_ARTIFACTS_AUTH_TOKEN
```

### 3.7 `pull`：拉取远端产物

支持直接指定远端 `output_dir` 路径，或自动调用插件状态工具（默认 `predict_structure_status`）解析 `output_dir` 后拉取；同时支持从状态 JSON 文件或管道 stdin 读取。

- **传输方式**：`--via auto`（默认）在配置了 `artifact_url` / `artifact_port` 时自动使用 **HTTP**，否则默认使用 **SSH**（优先 `rsync`，回退 `scp`，无需改动服务端）。
- **路径一致性**：无论是 HTTP `tar.gz`、`rsync` 还是 `scp`，拉取目录时都会将远端目录内容直接放入 `-o <dest_dir>`；省略 `-o` 时默认保存到 `./<basename>`。

```bash
# 1. 拉取目录、多个文件或通配符（SSH 下 rsync 和 scp 均支持目录、通配符与 --include/--exclude）
levin-mcp pull /srv/levin/outputs/job-123 -o ./job-123 --host <host> --ssh-user <user>
levin-mcp pull '/srv/levin/outputs/*.cif' '/srv/levin/outputs/*.json' -o ./out --host <host> --ssh-user <user>
levin-mcp pull '/srv/levin/outputs/job-*' --exclude '*.log' -o ./jobs --host <host> --ssh-user <user>
levin-mcp pull /srv/levin/outputs/job-123 --include '*.cif' --exclude 'debug*' -o ./out --host <host> --ssh-user <user>

# 2. 传插件 + job_id，自动调用 predict_structure_status 解析 output_dir 并拉取
levin-mcp pull alphafold3 job-123 -o ./job-123 --host <host> --ssh-user <user>

# 3. 支持可重复 --file 指定多个相对文件或通配符
levin-mcp pull alphafold3 job-123 --file model.cif --file summary_confidence.json -o ./out --host <host> --ssh-user <user>

# 4. 自定义状态工具与参数，或仅打印远端 output_dir 路径
levin-mcp pull --plugin protenix-v2 --status-tool predict_structure_status --args '{"job_id":"job-123"}' --print-path --host <host>

# 5. 配合 levin-mcp call 管道使用（支持普通 JSON 或 --raw MCP envelope）
levin-mcp call alphafold3 predict_structure_status --host <host> --args '{"job_id":"job-123"}' \
  | levin-mcp pull --from-json - -o ./job-123 --host <host> --ssh-user <user>

# 6. 使用 HTTP 产物服务（免 SSH）并支持过滤 / 预览 / 列表 / 单文件
levin-mcp pull alphafold3 job-123 --via http --artifact-url http://<host>:8220 \
  --artifact-token-env LEVIN_ARTIFACTS_AUTH_TOKEN --list
levin-mcp pull /srv/levin/outputs/job-123 --via http --artifact-url http://<host>:8220 \
  --artifact-token-env LEVIN_ARTIFACTS_AUTH_TOKEN --include '*.cif' --include '*.json' -o ./job-123
levin-mcp pull /srv/levin/outputs/job-123 --dry-run --json --host <host> --ssh-user <user>
```

### 3.8 `push`：上传本地文件/目录到远端 workspace

支持将本地输入文件（如 `.cif` / `.pdb` / `.fasta` / 配置 JSON）或整个 workspace 目录上传到远端；默认走 SSH（优先 `rsync`，回退 `scp`）。使用 `--via http` 时，需在服务端 `serve-artifacts` 显式开启 `LEVIN_ARTIFACTS_ALLOW_WRITE=1` 与 `LEVIN_ARTIFACTS_UPLOAD_ROOTS`。

```bash
# SSH 上传单文件或目录
levin-mcp push ./input.cif /srv/levin/workspaces/job-1/input.cif --host <host> --ssh-user <user>
levin-mcp push ./workspace /srv/levin/workspaces/job-1 --host <host> --ssh-user <user> --exclude '*.tmp'

# HTTP 上传（需服务端开启 --allow-write 与 --upload-root）
levin-mcp push ./workspace /srv/levin/workspaces/job-1 --via http \
  --artifact-url http://<host>:8220 --artifact-token-env LEVIN_ARTIFACTS_AUTH_TOKEN

# dry-run 预览
levin-mcp push ./workspace /srv/levin/workspaces/job-1 --dry-run --json --host <host> --ssh-user <user>
```

### 3.9 `snippet`：生成客户端配置片段

```bash
# JSON 格式（适用于 Claude Code / Cursor / Orca 等）
levin-mcp snippet --host <host> --format json proteinmpnn ligandmpnn alphafold3

# TOML 格式（适用于 Codex CLI）
levin-mcp snippet --host <host> --format toml proteinmpnn alphafold3

# 若已配置 ~/.config/levin-mcp/config.toml，可省略 --host 生成更简洁的片段
levin-mcp snippet --format json proteinmpnn
```

---

## 4. 接入常见 MCP 客户端

如果已在本地执行 `levin-mcp config init --host <host>`，客户端配置中甚至无需重复填写 `--host`（如需固定主机，也可在 `args` 中显式传入 `--host <host>`）。

### Claude Code

使用 CLI 添加（或粘贴 `levin-mcp snippet --format json` 到 `.mcp.json` / `~/.claude.json`）：

```bash
claude mcp add levin-proteinmpnn -- levin-mcp serve proteinmpnn --host <host>
claude mcp add levin-alphafold3 -- levin-mcp serve alphafold3 --host <host>
```

或在项目 `.mcp.json` 中声明：

```json
{
  "mcpServers": {
    "levin-proteinmpnn": {
      "command": "levin-mcp",
      "args": ["serve", "proteinmpnn", "--host", "<host>"]
    },
    "levin-alphafold3": {
      "command": "levin-mcp",
      "args": ["serve", "alphafold3", "--host", "<host>"]
    }
  }
}
```

### Codex CLI (`~/.codex/config.toml`)

通过 `levin-mcp snippet --host <host> --format toml` 生成并追加到 `~/.codex/config.toml`：

```toml
[mcp_servers."levin-proteinmpnn"]
command = "levin-mcp"
args = ["serve", "proteinmpnn", "--host", "<host>"]

[mcp_servers."levin-alphafold3"]
command = "levin-mcp"
args = ["serve", "alphafold3", "--host", "<host>"]
```

### Cursor (`.cursor/mcp.json` 或 `~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "levin-proteinmpnn": {
      "command": "levin-mcp",
      "args": ["serve", "proteinmpnn", "--host", "<host>"]
    }
  }
}
```

### Orca

在 Orca 的 MCP 服务器配置中新增 stdio 类型服务器：
- **Command**: `levin-mcp`（若 GUI 未继承 `~/.local/bin` 到 `PATH`，可使用绝对路径 `~/.local/bin/levin-mcp`）
- **Args**: `["serve", "proteinmpnn", "--host", "<host>"]`（或简写 `["proteinmpnn", "--host", "<host>"]`）
- 如服务端开启了鉴权，在环境变量中注入对应令牌变量并在 Args 中增加 `"--token-env", "MCP_PROXY_AUTH_TOKEN"`。

---

## 5. 常见排查

- **`HTTP 421 Misdirected Request`**：服务端 `mcp-proxy` 拒绝了请求中的 `Host` 头。请在服务端 systemd 单元的 `ExecStart` 中追加 `--allowed-host <host>:*` 并重启服务。
- **`HTTP 401/403`**：服务端配置了 `MCP_PROXY_AUTH_TOKEN`，请在客户端通过 `--token-env <VAR>` 或 `LEVIN_MCP_TOKEN` 提供一致的令牌。
- **插件 `preflight` 返回 `runtime_ready: false`**：通常是服务端 `levin-mcp-http@.service` 缺少 `--pass-environment`，参见 [docs/server-deployment.md](server-deployment.md)。
- **在 GUI 客户端中找不到 `levin-mcp`**：macOS/Linux 桌面应用可能未加载 `~/.local/bin`，可使用 `levin-mcp snippet --command "$(which levin-mcp)"` 生成绝对路径配置。
