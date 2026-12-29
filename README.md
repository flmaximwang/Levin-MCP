# Levin-MCP

> **声明 / Disclaimer**：本项目为**非官方社区工具**，与 **Lévin™ Harness / Hangzhou Levinthal Biotechnology** 无关联，亦未获得其背书。本仓库仅包含客户端桥接与部署编排代码，**不包含**任何 Levin 插件源码、release 包或模型权重；相关商标归各自权利方所有。使用各科学插件与模型参数（包括但不限于 AlphaFold 3 参数、PyRosetta 及 Lévin™ Harness 服务条款）时，请自行遵守对应官方许可协议。

将已部署在远程 GPU 服务器上的 [Levin Harness](https://github.com/levinthal/levin-harness) 插件（标准 stdio MCP server）通过 `mcp-proxy`（Streamable HTTP + systemd user 模板）暴露为远程 MCP 服务，并提供极简 Python `uv tool` 客户端 **`levin-mcp`**，实现一行命令桥接、健康巡检、工具查询、Colab/AutoDL 按需部署与直接调用。

```text
本地 MCP 客户端 (Claude Code / Codex / Cursor / Orca)
    │  stdio JSON-RPC
    ▼
levin-mcp serve <plugin>  (或简写: levin-mcp <plugin>)
    │  exec mcp-proxy --transport streamablehttp
    ▼  Streamable HTTP (/mcp)
远程 GPU 服务器 systemd: levin-mcp-http@<plugin>.service
    │  mcp-proxy --pass-environment --allowed-host <host>:*
    ▼  stdio JSON-RPC
Levin 插件 venv + mcp/{runner,pyrosetta,molprobity}/server.py
```

## 特性

- **服务端一键模板**：提供开箱即用的 `systemd --user` 模板单元、`.env` 示例与自动扫描脚本 `deploy/generate-env.py`（默认只读 dry-run）。
- **规避核心深坑**：systemd 模板已内置 `--pass-environment`（避免 `mcp-proxy` 丢弃 `LEVIN_PLUGIN_*` 导致静默回退 `/tmp` 或 `KeyError`）与 `UnsetEnvironment`（避免本地插件继承代理变量）。
- **极简客户端工具 (`levin-mcp`)**：仅依赖 `mcp-proxy>=0.15.3` 与 Python 3.11+ 标准库，支持：
  - `levin-mcp serve <plugin>` / `levin-mcp <plugin>`：本地 stdio 桥接远程 Streamable HTTP `/mcp`
  - `levin-mcp check`：端到端校验 `initialize` → `tools/list` → `health` → `preflight`（及 `model_readiness`）
  - `levin-mcp status`：查看远端 GPU 显存/利用率/温度/功耗、CPU/内存/磁盘余量，以及运行中的 Levin/GPU 进程与活跃 `job_id`
  - `levin-mcp pull` / `push`：拉取远端 `output_dir` 产物或上传本地 workspace 输入文件（默认 SSH `rsync`/`scp` 零服务端改造，也支持可选 HTTP 服务 `levin-mcp serve-artifacts`）
  - `levin-mcp list` / `tools` / `call` / `snippet` / `config`

---

## 服务端快速部署

> 完整指南、排障要点与已知限制见 [docs/server-deployment.md](docs/server-deployment.md)。

1. **安装 `mcp-proxy`（`>= 0.15.3`）**：
   ```bash
   uv tool install 'mcp-proxy>=0.15.3'
   ```

2. **扫描本地已安装的 Levin 插件并生成环境文件**：
   ```bash
   # 先 dry-run 预览（只读，不修改任何文件）
   python3 deploy/generate-env.py

   # 确认路径与端口无误后写入 ~/.config/levin-mcp-http/<plugin>.env
   python3 deploy/generate-env.py --write
   ```

3. **安装 systemd user 模板并配置允许的 Host**：
   ```bash
   mkdir -p ~/.config/systemd/user
   cp deploy/systemd/levin-mcp-http@.service ~/.config/systemd/user/
   # 编辑 ~/.config/systemd/user/levin-mcp-http@.service：
   # 在 ExecStart 中追加服务端局域网 IP / 主机名，例如：
   #   --allowed-host <server-ip>:* --allowed-host <server-hostname>:*
   # 切勿删除 --pass-environment 与 UnsetEnvironment！
   ```

4. **启动并验证服务**：
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now levin-mcp-http@proteinmpnn.service
   # 如需开机自启（无需登录会话）：
   loginctl enable-linger "$USER"

   # 务必通过 preflight 复核 runtime_ready=true（不要只测 health）
   levin-mcp check proteinmpnn --host 127.0.0.1
   ```

> [!IMPORTANT]
> `mcp-proxy` 默认**不会**将父进程环境变量传给 stdio 子进程。如果 systemd `ExecStart` 遗漏 `--pass-environment`，11 个插件会静默回退到 `/tmp/levin-plugin-runtime/<plugin>`（`runtime_ready: false`），`opendde-preview` 会直接报 `KeyError: 'LEVIN_PLUGIN_RUNTIME_DATA_DIR'`。

---

## 客户端快速上手 (`levin-mcp`)

> 完整用法、配置优先级与各客户端接入示例见 [docs/client-usage.md](docs/client-usage.md)。

1. **安装为 `uv tool`**：
   ```bash
   # 本地仓库开发/可编辑安装
   uv tool install --force --editable /path/to/Levin-MCP

   # 或直接从仓库路径安装
   uv tool install /path/to/Levin-MCP
   ```

2. **初始化默认配置（可选）**：
   ```bash
   # 将 <host> 替换为你的服务端地址（例如示例 IP 192.0.2.1）
   levin-mcp config init --host <host>
   ```
   也可随时通过环境变量 `LEVIN_MCP_HOST=<host>` 或命令行 `--host <host>` 覆盖（优先级：`CLI > 环境变量 > ~/.config/levin-mcp/config.toml > 默认 127.0.0.1`）。

3. **巡检与调用**：
   ```bash
   # 查看全部内置插件与解析后的 URL
   levin-mcp list --host <host>

   # 巡检全部 12 个插件（校验 ok / runtime_ready / model_ready）
   levin-mcp check --host <host>

   # 查看单个插件暴露的工具
   levin-mcp tools proteinmpnn --host <host>

   # 直接调用单个工具
   levin-mcp call proteinmpnn preflight --host <host>

   # 查看远端 GPU 显存/利用率、CPU/内存/磁盘与当前 running 的任务/进程
   levin-mcp status --host <host> --ssh-user <user>

   # 上传本地输入文件/目录到远端 workspace
   levin-mcp push ./input.cif /srv/levin/workspaces/job-1/input.cif --host <host> --ssh-user <user>

   # 拉取远端产物（目录、通配符、多文件，或通过 predict_structure_status 自动解析 output_dir）
   levin-mcp pull /srv/levin/outputs/job-123 -o ./job-123 --host <host> --ssh-user <user>
   levin-mcp pull '/srv/levin/outputs/*.cif' '/srv/levin/outputs/*.json' -o ./out --host <host> --ssh-user <user>
   levin-mcp pull alphafold3 job-123 -o ./job-123 --host <host> --via http --artifact-token-env LEVIN_ARTIFACTS_AUTH_TOKEN

   # 作为 stdio MCP server 运行（两种写法等价）
   levin-mcp serve proteinmpnn --host <host>
   levin-mcp proteinmpnn --host <host>

   # 生成 Claude Code / Cursor / Orca (JSON) 或 Codex (TOML) 配置片段
   levin-mcp snippet --host <host> --format json proteinmpnn alphafold3
   levin-mcp snippet --host <host> --format toml proteinmpnn alphafold3
   ```

---

## 内置插件与端口映射表

| 端口 | 插件 ID | MCP 入口脚本（相对 `LEVIN_PLUGIN_ROOT`） | 硬件 | 说明 / 已知注意 |
| ---: | :--- | :--- | :---: | :--- |
| `8201` | `proteinmpnn` | `mcp/runner/server.py` | GPU | 蛋白序列逆折叠设计；额外提供 `model_readiness` |
| `8202` | `ligandmpnn` | `mcp/runner/server.py` | GPU | 配体感知序列设计 |
| `8203` | `protenix-v2` | `mcp/runner/server.py` | GPU | 生物大分子结构预测（Protenix v2） |
| `8204` | `pyrosetta` | **`mcp/pyrosetta/server.py`** | CPU | Rosetta 打分、打包与松弛（入口例外） |
| `8205` | `gromacs` | `mcp/runner/server.py` | GPU | 分子动力学模拟（GROMACS CUDA） |
| `8206` | `opendde-preview` | `mcp/runner/server.py` | GPU | 复合物折叠与模板准备（含抗体-抗原权重） |
| `8207` | `proteinhunter` | `mcp/runner/server.py` | GPU | Boltz2 扩散模型结合体设计 |
| `8208` | `thermompnn` | `mcp/runner/server.py` | GPU | 热稳定性 $\Delta\Delta G$ 预测与突变扫描 |
| `8209` | `molprobity` | **`mcp/molprobity/server.py`** | CPU | 结构质检 QC（入口例外；含 DNA 结构存在上游 `IndexError`） |
| `8210` | `alphafold3` | `mcp/runner/server.py` | GPU | AlphaFold 3 结构预测（无内置 MSA 库，需单序列策略或外部 MSA） |
| `8211` | `pallatom-ligand` | `mcp/runner/server.py` | GPU | 配体结合蛋白全原子扩散设计 |
| `8212` | `bioemu2` | `mcp/runner/server.py` | GPU | 平衡态构象系综采样与结构预测 |

---

## 仓库结构

```text
Levin-MCP/
├── README.md
├── pyproject.toml
├── docs/
│   ├── server-deployment.md    # 服务端部署、--pass-environment 深坑、验证清单与已知限制
│   └── client-usage.md         # uv tool 客户端、config.toml、各 MCP 客户端接入指南
├── deploy/
│   ├── systemd/
│   │   ├── levin-mcp-http@.service
│   │   └── levin-mcp-artifacts.service
│   ├── env.example
│   ├── artifacts.env.example
│   └── generate-env.py         # 扫描 ~/.levin/plugins/envs 自动生成 env 文件
├── src/levin_mcp/
│   ├── plugins.py              # 12 个 Levin 插件注册表
│   ├── config.py               # 配置与优先级解析（含 SSH 与产物服务）
│   ├── rpc.py                  # 纯标准库 Streamable HTTP MCP JSON-RPC 客户端
│   ├── artifacts.py            # 远端状态查询、pull/push（SSH/HTTP）与可选 HTTP 服务
│   ├── bridge.py               # exec mcp-proxy stdio 桥接
│   ├── colab.py                # Google Colab 部署、SSH 流式权重上传与隧道
│   ├── autodl.py               # AutoDL 官方 OpenAPI 与数据盘 SSH 部署/隧道
│   └── cli.py                  # CLI 主入口
└── tests/
    ├── test_levin_mcp.py
    ├── test_artifacts.py
    ├── test_colab.py
    └── test_autodl.py
```

## 开发与测试

```bash
python3 -m unittest discover -s tests -v
```

## 许可协议

本仓库代码基于 [MIT License](LICENSE) 开源；各第三方插件、上游软件与模型权重遵循其各自原始许可协议。
