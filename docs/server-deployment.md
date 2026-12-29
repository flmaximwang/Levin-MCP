# 服务端部署指南（`mcp-proxy` + `systemd --user`）

本文档说明如何在已安装 Levin Harness 插件运行时的 Linux GPU 服务器上，通过 `mcp-proxy` 将各个 stdio MCP 插件稳定暴露为 Streamable HTTP（`/mcp`）服务。

## 1. 前置条件

1. 已在目标服务器上部署 Levin 插件运行时（位于 `~/.levin/plugins/envs/<plugin>/<cacheKey>/<runtimeSpecHash>/`，且 `.levin-runtime.json` 中 `status` 为 `"ready"`）。
2. 安装 `uv` 与 `mcp-proxy >= 0.15.3`：
   ```bash
   uv tool install 'mcp-proxy>=0.15.3'
   mcp-proxy --version
   ```
3. 如需在退出 SSH 后保持用户级 systemd 服务常驻，启用 linger：
   ```bash
   loginctl enable-linger "$USER"
   ```

---

## 2. 生成每插件环境变量文件

每个插件实例对应 `~/.config/levin-mcp-http/<plugin>.env`，模板见 [deploy/env.example](../deploy/env.example)。

### 必需环境变量

| 变量 | 说明 |
| :--- | :--- |
| `LEVIN_PLUGIN_ROOT` | 插件 release 根目录（`.../releases/<bundleSourceHash>`） |
| `LEVIN_PLUGIN_RUNTIME_DATA_DIR` | 插件运行时数据目录（`.../runtime-data`） |
| `LEVIN_PLUGIN_PYTHON` | 插件独立虚拟环境 Python（`.../venv/bin/python`） |
| `LEVIN_PLUGIN_ID` | 插件 ID（如 `proteinmpnn`） |
| `LEVIN_PLUGIN_VERSION` | 插件版本号（如 `0.2.24`） |
| `LEVIN_PLUGIN_CONTRACT_VERSION` | 固定为 `3` |
| `LEVIN_PLUGIN_SDK_ABI_VERSION` | 固定为 `3` |
| `LEVIN_PLUGIN_MODEL_CACHE_DIR` | 模型缓存目录（`~/.levin/plugins/models/<plugin>/.cache`） |
| `MCP_ENTRY` | 相对 `LEVIN_PLUGIN_ROOT` 的入口脚本路径 |
| `MCP_PROXY_PORT` | 该插件监听的 TCP 端口（建议 `8201–8212`） |

> [!WARNING]
> **切勿**在真实部署中设置 `LEVIN_PLUGIN_CONTRACT_TEST=1`——该标志会让 `model_readiness` 直接返回测试 fixture 而不是检查真实权重。

### 入口路径例外（`MCP_ENTRY`）

绝大多数插件入口都是 `mcp/runner/server.py`，但以下两个插件例外：

- `pyrosetta` → `mcp/pyrosetta/server.py`
- `molprobity` → `mcp/molprobity/server.py`
- 其余 10 个插件 → `mcp/runner/server.py`

### 使用自动扫描脚本生成 `.env`

推荐使用 [deploy/generate-env.py](../deploy/generate-env.py) 自动扫描 `~/.levin/plugins/envs`（默认只读 dry-run，不会改动现有文件）：

```bash
# 预览所有 ready 插件及即将生成的 env 文件
python3 deploy/generate-env.py

# 查看完整文件内容
python3 deploy/generate-env.py --show-content

# 正式写入（默认跳过已存在文件，加 --force 才覆盖，覆盖时保留已有 MCP_PROXY_AUTH_TOKEN）
python3 deploy/generate-env.py --write
```

---

## 3. 配置 `systemd --user` 模板单元

仓库提供的模板位于 [deploy/systemd/levin-mcp-http@.service](../deploy/systemd/levin-mcp-http@.service)：

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/levin-mcp-http@.service ~/.config/systemd/user/
```

编辑 `~/.config/systemd/user/levin-mcp-http@.service`，在 `ExecStart` 中根据你的网络环境补充 `--allowed-host`（例如示例 IP `192.0.2.1` 或服务器主机名）：

```ini
ExecStart=%h/.local/bin/mcp-proxy \
  --transport streamablehttp \
  --host 0.0.0.0 \
  --port ${MCP_PROXY_PORT} \
  --cwd ${LEVIN_PLUGIN_ROOT} \
  --pass-environment \
  --allowed-host 127.0.0.1:* \
  --allowed-host localhost:* \
  --allowed-host <server-ip>:* \
  --allowed-host <server-hostname>:* \
  -- ${LEVIN_PLUGIN_PYTHON} ${LEVIN_PLUGIN_ROOT}/${MCP_ENTRY}
```

### 关键配置解析

#### 1) `--pass-environment` 深坑（必看）

在 `mcp-proxy 0.15.3`（`mcp_proxy/__main__.py`）中，拉起 stdio 子进程时的默认行为是：

```python
base_env: dict[str, str] = {}
if args_parsed.pass_environment:
    base_env.update(os.environ)
    base_env.pop("MCP_PROXY_AUTH_TOKEN", None)
```

- 如果 **未传 `--pass-environment`**（且未逐个 `-e KEY VALUE` 指定），MCP SDK 的 stdio 子进程只会保留 5 个极简白名单变量：`HOME`、`LOGNAME`、`PATH`、`SHELL`、`USER`。
- 这会导致 systemd `EnvironmentFile=` 注入的全部 `LEVIN_PLUGIN_*` 变量被静默丢弃：
  - 11 个 Levin 插件静默回退到 `/tmp/levin-plugin-runtime/<plugin>`，使 `preflight` 返回 `runtime_ready: false`。
  - `opendde-preview` 直接抛出 `KeyError: 'LEVIN_PLUGIN_RUNTIME_DATA_DIR'`。
  - **更隐蔽的是**：只调用 `initialize`、`tools/list` 或 `health` 可能全部返回 `ok: true`，完全看不出环境变量丢失！必须通过 `preflight` 验证 `runtime_ready: true`。

#### 2) 屏蔽代理环境变量（`UnsetEnvironment`）

开启 `--pass-environment` 后，如果宿主机或 systemd 用户环境中存在代理变量，可能会被子进程继承并干扰本地模型加载或内部回环通信。模板中已通过以下指令显式清除：

```ini
UnsetEnvironment=HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
```

#### 3) Host 头防护（`--allowed-host`）

`--allowed-host <host>:*` 用于防范 DNS rebinding 攻击。若客户端请求携带的 `Host` 头不在白名单中，`mcp-proxy` 会直接返回 **`HTTP 421 Misdirected Request`**。每新增一个客户端访问域名或局域网 IP，都需同步追加对应的 `--allowed-host <host>:*` 并重载重启服务。

#### 4) 可选 Bearer 鉴权（`MCP_PROXY_AUTH_TOKEN`）

默认部署在受控内网时可不启用鉴权；若需开启 RFC 6750 Bearer Token 校验，推荐将令牌写入对应 `.env` 文件（避免暴露在进程 CLI 参数中）：

```dotenv
MCP_PROXY_AUTH_TOKEN=<replace-with-strong-random-token>
```

设置后重启对应服务：

```bash
systemctl --user restart levin-mcp-http@proteinmpnn.service
```

如上述源码所示，**即使启用了 `--pass-environment`，`mcp-proxy` 也会自动将 `MCP_PROXY_AUTH_TOKEN` 从子进程环境中剔除**，不会泄露给插件代码。

---

## 4. 启动与管理服务

```bash
# 重新加载 unit 文件
systemctl --user daemon-reload

# 启用并启动全部 12 个插件
for p in proteinmpnn ligandmpnn protenix-v2 pyrosetta gromacs opendde-preview \
         proteinhunter thermompnn molprobity alphafold3 pallatom-ligand bioemu2; do
  systemctl --user enable --now "levin-mcp-http@${p}.service"
done

# 查看状态与日志
systemctl --user list-units 'levin-mcp-http@*.service'
journalctl --user -u levin-mcp-http@proteinmpnn.service -n 50 --no-pager

# 修改 .env 或升级插件版本后重启
systemctl --user restart 'levin-mcp-http@*.service'
```

每个实例暴露以下端点（监听于 `0.0.0.0:<MCP_PROXY_PORT>`）：
- `http://<host>:<port>/mcp` — Streamable HTTP（推荐，`levin-mcp` 默认使用）
- `http://<host>:<port>/sse` — 旧版 SSE 端点
- `http://<host>:<port>/status` — `mcp-proxy` 状态页

---

## 5. 上线与升级验证清单

每次新增插件、修改 `.env` 或修改 systemd unit 后，务必完成以下 3 步检查：

1. **检查 stdio 子进程真实环境变量**：
   ```bash
   pid=$(systemctl --user show -p MainPID --value levin-mcp-http@proteinmpnn.service)
   child=$(pgrep -P "$pid" | head -n1)
   tr '\0' '\n' < "/proc/${child}/environ" | grep -E '^(LEVIN_PLUGIN_|MCP_PROXY_AUTH_TOKEN|HTTP_PROXY|HTTPS_PROXY)' | sort
   ```
   确认：`LEVIN_PLUGIN_*` 全部存在，且**不应出现** `MCP_PROXY_AUTH_TOKEN` 或 `HTTP_PROXY`/`HTTPS_PROXY`。

2. **通过 HTTP 端运行完整巡检（含 `preflight`）**：
   ```bash
   levin-mcp check --host <host>
   ```
   确认全部 12 个插件均返回 `PASS`，且 `runtime_ready: true`（含模型校验的插件 `model_ready: true`，`proteinmpnn` 的 `model_readiness` 为 `ready: true`）。

3. **确认未生成回退临时目录**：
   ```bash
   ls -la /tmp/levin-plugin-runtime 2>/dev/null || echo "OK: no fallback runtime dir"
   ```
   如果出现了 `/tmp/levin-plugin-runtime/<plugin>`，说明该实例未正确收到 `LEVIN_PLUGIN_RUNTIME_DATA_DIR`，请检查 `--pass-environment` 与 `.env` 文件并清理该临时目录后重启。

---

## 6. 可选：HTTP 产物与服务器状态服务（`levin-mcp serve-artifacts`）

如果客户端没有 SSH 权限（或希望通过统一 Bearer Token + 根目录白名单查看 GPU/任务状态、拉取 `predict_structure_status` 返回的 `output_dir`，以及按需上传 workspace 输入），可在 GPU 服务器上部署内置的 HTTP 服务（默认只读）：

1. **安装 `levin-mcp` 到服务端**（`uv tool install /path/to/Levin-MCP`）。
2. **创建环境文件** `~/.config/levin-mcp-http/artifacts.env`（模板见 [deploy/artifacts.env.example](../deploy/artifacts.env.example)）：
   ```dotenv
   LEVIN_ARTIFACTS_BIND=0.0.0.0
   LEVIN_ARTIFACTS_PORT=8220
   LEVIN_ARTIFACTS_ALLOW_ROOTS=/home/<user>/levin-outputs:/home/<user>/.levin/plugins/runtime-outputs
   LEVIN_ARTIFACTS_AUTH_TOKEN=<replace-with-strong-random-token>
   LEVIN_ARTIFACTS_ALLOWED_HOSTS=127.0.0.1:*,localhost:*,<server-ip>:*
   # 如需支持 `levin-mcp push --via http`，同时显式开启以下两项（默认只读）：
   # LEVIN_ARTIFACTS_ALLOW_WRITE=1
   # LEVIN_ARTIFACTS_UPLOAD_ROOTS=/home/<user>/levin-workspaces
   # LEVIN_ARTIFACTS_MAX_UPLOAD_BYTES=536870912
   ```
3. **安装并启动 systemd user 单元**（[deploy/systemd/levin-mcp-artifacts.service](../deploy/systemd/levin-mcp-artifacts.service)）：
   ```bash
   cp deploy/systemd/levin-mcp-artifacts.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now levin-mcp-artifacts.service
   ```
4. **安全特性**：
   - 默认只读：仅允许 `GET`（`/health`、`/v1/status`、`/v1/list`、`/v1/file`、`/v1/archive`）；`PUT /v1/file` 与 `POST /v1/archive` 仅在同时设置 `LEVIN_ARTIFACTS_ALLOW_WRITE=1` 和独立的 `LEVIN_ARTIFACTS_UPLOAD_ROOTS` 后才会启用。
   - `/v1/status` 返回 GPU 显存/利用率/温度/功耗、CPU 负载、内存、磁盘余量、运行中的 Levin/GPU 进程以及 `runtime-data`/指定目录中活跃的 `job_id`。
   - 读写均强制校验根目录白名单并解析符号链接，拒绝越权路径与符号链接逃逸（`403`）。
   - 绑定非回环地址时若未配置 `LEVIN_ARTIFACTS_AUTH_TOKEN` 会拒绝启动（除非显式传递 `--allow-unauthenticated`）。
   - 使用 `hmac.compare_digest` 校验 Bearer Token，可选 `LEVIN_ARTIFACTS_ALLOWED_HOSTS` 防护 Host 头。

---

## 7. 已知运行限制与注意事项

1. **绕过 Levin Remote Worker，无 GPU 作业排队**：
   HTTP 桥接直接拉起各插件的 stdio MCP 进程，不经过 Levin Remote Worker 的调度与隔离。并发调用多个 GPU 插件会共享同一张 GPU（默认 GPU 0），大显存任务（如 AlphaFold 3、Protenix v2、OpenDDE、BioEmu2）请避免同时并发执行以防 OOM。
2. **`workspace_dir` 必须是服务端本机路径**：
   工具参数中的输入/输出路径（如 `workspace_dir`、PDB/mmCIF 路径）均在**服务端**进程中解析，必须指向服务端本机文件系统可访问的路径，而非客户端本地路径。
3. **`alphafold3` 无内置本地 MSA 数据库**：
   调用 `alphafold3` 折叠任务时，需显式传入单序列策略：
   ```json
   "msa_policy": { "mode": "single_sequence", "confirmed": true }
   ```
   或提供外部预计算好的 MSA 文件。
4. **`molprobity` 含 DNA 结构的上游问题**：
   `cctbx-base 2025.11` 的 `clashscore2.decode_atom_string` 在处理含 DNA 的结构（如 `1BC8` 原始复合物）时会触发 15 字符原子串 `IndexError`；对纯蛋白链分析正常。

---

## 8. 在 Google Colab 上临时部署（无 `systemd`）

可通过 `google-colab-cli`（`uv tool install google-colab-cli`）在 Colab GPU 会话上按需部署任意一个插件（通用读取 `.levin-plugin/plugin.json`），推荐使用内置子命令 `levin-mcp colab`：

```bash
# 1. 一键部署（仅上传 ~0.2–1.4 MB 插件壳，venv/上游源码/开源权重全部在 Colab 会话内拉取）
levin-mcp colab deploy protenix-v2 --session levin-protenix --gpu G4 \
  --release-archive /path/to/protenix-v2-release.tar.gz

# 1b. 非开源/受许可限制权重（如 AlphaFold 3 的 af3.bin.zst）通过 SSH 流式上传并校验 SHA-256
levin-mcp colab deploy alphafold3 --session levin-af3 --gpu G4 \
  --release-archive /path/to/alphafold3-release.tar.gz \
  --model-file /path/to/af3.bin.zst

# 也可以单独补充上传本地模型文件、目录或压缩包（支持断点外的流式大文件，避免 colab upload 内存爆掉）
levin-mcp colab upload-models alphafold3 -s levin-af3 --model-file /path/to/af3.bin.zst
levin-mcp colab upload-models protenix-v2 -s levin-protenix --model-dir /path/to/models

# 2. 启动单条 SSH 端口转发隧道（另一个终端可运行 levin-mcp serve/check --host 127.0.0.1）
levin-mcp colab tunnel -s levin-protenix -p 8203

# 3. 查看状态 / 用完停机释放计费实例
levin-mcp colab status
levin-mcp colab stop -s levin-protenix
```

仓库中也保留了等价的独立脚本 `deploy/colab-setup.sh` 与 `deploy/colab-tunnel.sh`。

实测注意事项：
- **安装走 SSH 流式 `bash -s`（不走 `colab exec`）**：`colab exec` 走单队列 Jupyter kernel 且默认 30 秒静默超时，超时后不会终止远端进程；改走 SSH 流式执行可实时打印安装进度且避免阻塞 kernel。
- **大权重上传走 SSH 流式传输（不走 `colab upload`）**：`google-colab-cli` 的 `colab upload` 会将整个文件读入内存并 base64 编码后单次 HTTP PUT，无法上传 ~1 GB 的 `af3.bin.zst` 或数 GB 模型。`--model-file` / `--model-dir` / `--model-archive` 与 `upload-models` 均通过 SSH 管道流式写入，支持临时 `.part` 原子重命名与 SHA-256 校验。
- **无 `systemd --user`**：通过 `nohup env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy mcp-proxy ... --pass-environment` 后台启动，保持与 systemd 模板相同的环境变量语义。
- **单 SSH 连接限制（HTTP 429）**：Colab 每个 runtime 同时只允许 1 个 `colab ssh` 连接；安装、上传模型与端口转发按顺序复用单条 `colab ssh --proxy-mode --force`。
- **自动适配插件差异**：`levin-mcp colab deploy` 自动从 tarball 内 `.levin-plugin/plugin.json` 解析版本号、runtime key（含 `molprobity` / `pyrosetta`）、Python 版本（3.11 / 3.12）、依赖清单（0 pip 包如 `gromacs` 自动跳过）和全部 `install.steps`，并自动跳过不含 `download_models` 的插件（如 `gromacs`、`thermompnn`、`molprobity`、`pyrosetta`）。
- **GPU 选择**：`protenix-v2` 等 `torch 2.8.0+cu128` 插件同时支持 `T4`（`sm_75`，低成本验证）与 `G4`（`sm_120`，96 GB 显存，推荐生产）。
- **已实测通过插件**（Colab T4，全部 `STATUS: PASS`）：`proteinmpnn`（8201, 18 tools）、`ligandmpnn`（8202, 14 tools）、`protenix-v2`（8203, 8 tools）、`gromacs`（8205, 20 tools, micromamba CUDA）、`thermompnn`（8208, 8 tools）、`alphafold3`（8210, 8 tools, 本地 SSH 流式上传 `af3.bin.zst` + 原地 SHA-256 核验）。

---

## 9. 在 AutoDL 上按需部署（官方 OpenAPI + 原生 SSH）

`levin-mcp autodl` 直接对接 AutoDL 官方 OpenAPI（`https://api.autodl.com`，仅需 `export AUTODL_TOKEN=<开发者Token>`，零额外依赖）并复用原生 SSH 部署逻辑。为避开 AutoDL 私有镜像 **30 GB 免费上限**，默认把插件 venv、模型缓存与工作目录全部放在数据盘 **`/root/autodl-tmp`**（也可改到文件存储 `/root/autodl-fs`）：

```bash
export AUTODL_TOKEN="<AutoDL 控制台 → 设置 → 开发者 Token>"

# 1. 查看余额 / 私有镜像 / 内置常用底座与规格参考 / Pro 实例 / 启停 / 释放
levin-mcp autodl status
levin-mcp autodl images
levin-mcp autodl specs
levin-mcp autodl create --gpu-spec pro6000-p --image base-image-ec1e9vdbd3 --cuda-from 128 --name levin-protenix
levin-mcp autodl start <pro-uuid>
levin-mcp autodl stop <pro-uuid>
levin-mcp autodl release <pro-uuid> --stop-first

# 2. 部署插件（自动通过 OpenAPI 解析 SSH 地址；也可直接传 --ssh-host/--ssh-port 跳过 API）
levin-mcp autodl deploy protenix-v2 --instance <pro-uuid> \
  --release-archive /path/to/protenix-v2-release.tar.gz

# 2b. 上传本地非开源权重（如 AlphaFold 3 的 af3.bin.zst）并放到文件存储/数据盘
levin-mcp autodl deploy alphafold3 --instance <pro-uuid> \
  --release-archive /path/to/alphafold3-release.tar.gz \
  --model-cache-root /root/autodl-fs/levin-models \
  --model-file /path/to/af3.bin.zst

# 3. 原生 SSH 端口转发（无 Colab 单连接限制，支持一次转发多个 -p）
levin-mcp autodl tunnel --instance <pro-uuid> -p 8203 -p 8210
```

> 说明：
> - **必须使用主账号开发者 Token**（实测子账号 Token 即使开通了「容器实例 Pro」权限，调用 `/api/v1/dev/*` 仍返回 `AuthorizeFailed: 登录超时，请重新登录`）。
> - **国内源与 Python 默认行为**：AutoDL 已停用 `/etc/network_turbo`，`levin-mcp autodl deploy` 默认使用清华 PyPI（`--pypi-index`）、`https://hf-mirror.com`（`--hf-endpoint`）、`UV_PYTHON_DOWNLOADS=never`（复用容器自带 Python，避免直连超时的 `github.com`），并默认保持严格隔离 venv（`--system-site-packages` 仅按需显式开启）。
> - **已实测通过**：RTX PRO 6000 96 GB（Blackwell `sm_120`）部署 `protenix-v2`（0.3.21）总耗时 18m26s（清华源安装依赖 10m18s + `hf-mirror.com` 下载 2.53 GB 权重约 7m），`torch 2.8.0+cu128` 覆盖 `sm_70`–`sm_120` 并通过 `setup_runtime.py` 门禁；后续经 `levin-mcp call` + `levin-mcp pull --via ssh` 稳定跑通 60+ 个 6-mer 构象，零报错。
- **生产已知限制**：
  - `protenix-v2` 上游硬编码了 `n_token <= 2560` 护栏（即使 96 GB 显存充足也会报 `protenix-v2 model does not support n_token > 2560`）。
  - 多会话共用同一端口（如 `127.0.0.1:8203`）同时提交大任务仍无 GPU 排队锁，实测并发 `66 GB + 60 GB` 会 OOM，建议错峰提交或在提交前用 `levin-mcp status` 检查空闲显存。
> - AutoDL 私有镜像仅建议保留轻量基础环境（Python 3.11/3.12、`uv`、`mcp-proxy`）；`--env-root`、`--model-cache-root` 与 `--workspace-dir` 均指向数据盘/文件存储，不占用镜像体积。
