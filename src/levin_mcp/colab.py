"""Google Colab deployment and SSH tunnel helpers powered by google-colab-cli."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plugins import get_plugin
from .rpc import MCPError, MCPHttpClient, extract_tool_payload

DEFAULT_COLAB_SESSION = "levin-protenix"
DEFAULT_COLAB_GPU = "G4"
DEFAULT_COLAB_PLUGIN = "protenix-v2"
DEFAULT_COLAB_SSH_KEY = "~/.ssh/google_colab"
DEFAULT_COLAB_CACHE_KEY = "runner-torch28-hft"
DEFAULT_COLAB_RUNTIME_SPEC_HASH = "f7b68382c503"
DEFAULT_COLAB_RELEASE_HASH = "1248e031038333e44145ac62cf76da1a0ef2dd0b10cc98736ab2b921c5c4f585"
DEFAULT_COLAB_PLUGIN_VERSION = "0.3.21"
DEFAULT_COLAB_WORKSPACE_DIR = "/content/levin-work"
DEFAULT_KNOWN_HOSTS = "/tmp/colab_known_hosts"


class ColabError(RuntimeError):
    """Raised when a google-colab-cli deployment or tunnel operation fails."""


@dataclass(frozen=True)
class ColabDeployConfig:
    """Parameters for deploying a Levin MCP plugin onto a Colab runtime."""

    session: str = DEFAULT_COLAB_SESSION
    gpu: str = DEFAULT_COLAB_GPU
    plugin: str = DEFAULT_COLAB_PLUGIN
    port: int | None = None
    ssh_key: str = DEFAULT_COLAB_SSH_KEY
    release_archive: str = ""
    cache_key: str = DEFAULT_COLAB_CACHE_KEY
    runtime_spec_hash: str = DEFAULT_COLAB_RUNTIME_SPEC_HASH
    release_hash: str = DEFAULT_COLAB_RELEASE_HASH
    plugin_version: str = DEFAULT_COLAB_PLUGIN_VERSION
    mcp_entry: str | None = None
    workspace_dir: str = DEFAULT_COLAB_WORKSPACE_DIR
    create_session: bool = True
    download_models: bool = True

    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        return get_plugin(self.plugin).port

    def resolved_entry(self) -> str:
        if self.mcp_entry is not None:
            return self.mcp_entry
        return get_plugin(self.plugin).entry

    def resolved_ssh_key(self) -> Path:
        return Path(self.ssh_key).expanduser()


def _require_binaries(*names: str) -> None:
    for name in names:
        if shutil.which(name) is None:
            raise ColabError(f"Required executable not found in PATH: {name}")


def _require_ssh_key(ssh_key: Path) -> Path:
    pub_key = ssh_key.with_suffix(ssh_key.suffix + ".pub")
    if not pub_key.is_file():
        raise ColabError(
            f"SSH public key not found: {pub_key}. "
            f"Generate one with: ssh-keygen -t ed25519 -f {shlex.quote(str(ssh_key))} -N '' -C google-colab-cli"
        )
    return pub_key


def build_ssh_tunnel_command(
    *,
    session: str,
    port: int,
    ssh_key: str | Path = DEFAULT_COLAB_SSH_KEY,
    force: bool = True,
    known_hosts: str = DEFAULT_KNOWN_HOSTS,
) -> list[str]:
    """Build the OpenSSH port-forward command routed through ``colab ssh --proxy-mode``."""
    key_path = Path(ssh_key).expanduser()
    pub_key = key_path.with_suffix(key_path.suffix + ".pub")
    proxy_parts = ["colab", "ssh", "--proxy-mode"]
    if force:
        proxy_parts.append("--force")
    proxy_parts.extend(["-s", session, "-i", str(pub_key)])
    proxy_cmd = " ".join(shlex.quote(part) for part in proxy_parts)
    return [
        "ssh",
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-i",
        str(key_path),
        "-L",
        f"{port}:127.0.0.1:{port}",
        f"root@colab-{session}",
    ]


def build_remote_install_script(config: ColabDeployConfig) -> str:
    """Generate the Python snippet sent to ``colab exec`` to install and start mcp-proxy."""
    port = config.resolved_port()
    entry = config.resolved_entry()
    shell_script = f"""
set -euo pipefail
PLUGIN_BASE="$HOME/.levin/plugins/envs/{config.plugin}/{config.cache_key}/{config.runtime_spec_hash}"
REL="$PLUGIN_BASE/releases/{config.release_hash}"
RUNTIME_DATA="$PLUGIN_BASE/runtime-data"
MODEL_CACHE="$HOME/.levin/plugins/models/{config.plugin}/.cache"
PY="$PLUGIN_BASE/venv/bin/python"
ENV_FILE="$HOME/.config/levin-mcp-http/{config.plugin}.env"
LOG_FILE="$HOME/.config/levin-mcp-http/{config.plugin}.log"
PID_FILE="$HOME/.config/levin-mcp-http/{config.plugin}.pid"

mkdir -p "$PLUGIN_BASE/releases" "$RUNTIME_DATA" "$MODEL_CACHE" "{config.workspace_dir}" "$HOME/.config/levin-mcp-http"
tar -xzf "/content/{config.plugin}-release.tar.gz" -C "$PLUGIN_BASE/releases/"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v mcp-proxy >/dev/null 2>&1; then
  uv tool install 'mcp-proxy>=0.15.3'
fi

if [ ! -x "$PY" ]; then
  uv venv --python 3.12 "$PLUGIN_BASE/venv"
fi

python3 - "$REL/.levin-plugin/plugin.json" > "/tmp/{config.plugin}-reqs.txt" <<'PYEOF'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("\\n".join(data["levin"]["runtimes"]["runner"]["install"]["packages"]))
PYEOF
uv pip install --python "$PY" -r "/tmp/{config.plugin}-reqs.txt"

SETUP_REV=$(python3 - "$REL/.levin-plugin/plugin.json" <<'PYEOF'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
args = data["levin"]["runtimes"]["runner"]["install"]["steps"][0]["args"]
print(args[args.index("--expected-revision") + 1])
PYEOF
)

cat > "$ENV_FILE" <<ENVEOF
LEVIN_PLUGIN_ROOT=$REL
LEVIN_PLUGIN_RUNTIME_DATA_DIR=$RUNTIME_DATA
LEVIN_PLUGIN_PYTHON=$PY
LEVIN_PLUGIN_ID={config.plugin}
LEVIN_PLUGIN_VERSION={config.plugin_version}
LEVIN_PLUGIN_CONTRACT_VERSION=3
LEVIN_PLUGIN_SDK_ABI_VERSION=3
LEVIN_PLUGIN_MODEL_CACHE_DIR=$MODEL_CACHE
MCP_ENTRY={entry}
MCP_PROXY_PORT={port}
ENVEOF

set -a
. "$ENV_FILE"
set +a

(cd "$REL" && "$PY" ./mcp/runner/setup_runtime.py --expected-revision "$SETUP_REV")

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  kill "$(cat "$PID_FILE")" 2>/dev/null || true
  sleep 1
fi

nohup env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \\
  mcp-proxy \\
  --transport streamablehttp \\
  --host 127.0.0.1 \\
  --port "$MCP_PROXY_PORT" \\
  --cwd "$LEVIN_PLUGIN_ROOT" \\
  --pass-environment \\
  --allowed-host 127.0.0.1:* \\
  --allowed-host localhost:* \\
  -- "$LEVIN_PLUGIN_PYTHON" "$LEVIN_PLUGIN_ROOT/$MCP_ENTRY" \\
  > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"

for _ in $(seq 1 20); do
  if curl -sS -m 2 "http://127.0.0.1:$MCP_PROXY_PORT/status" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -sS -m 5 "http://127.0.0.1:$MCP_PROXY_PORT/status"
echo ""
"""
    return (
        "import subprocess, sys\n"
        f"script = {shell_script!r}\n"
        "res = subprocess.run(['bash', '-lc', script], check=False)\n"
        "sys.exit(res.returncode)\n"
    )


def _run_checked(cmd: list[str], *, input_text: str | None = None) -> None:
    result = subprocess.run(cmd, input=input_text, text=True, check=False)
    if result.returncode != 0:
        raise ColabError(f"Command failed (exit {result.returncode}): {' '.join(cmd)}")


def _wait_for_proxy(port: int, timeout_s: float = 25.0) -> None:
    url = f"http://127.0.0.1:{port}/status"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1.0)
    raise ColabError(f"Timed out waiting for mcp-proxy status endpoint at {url}")


def _download_models_via_mcp(port: int, workspace_dir: str, *, poll_interval_s: float = 10.0) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/mcp"
    client = MCPHttpClient(url, timeout=120.0)
    client.initialize()
    launch_raw = client.call_tool("download_models", {"workspace_dir": workspace_dir})
    launch = extract_tool_payload(launch_raw)
    job_id = launch.get("job_id")
    if not job_id:
        raise ColabError(f"download_models did not return a job_id: {json.dumps(launch)}")
    print(f"download_models job_id={job_id}", flush=True)

    for attempt in range(1, 91):
        time.sleep(poll_interval_s)
        status_raw = client.call_tool(
            "download_models_status",
            {"workspace_dir": workspace_dir, "job_id": job_id},
        )
        payload = extract_tool_payload(status_raw)
        status = payload.get("status")
        print(f"[{attempt}] download_models status={status}", flush=True)
        if status in {"completed", "succeeded"}:
            return payload
        if status == "failed":
            raise ColabError(f"download_models failed: {json.dumps(payload)}")
    raise ColabError("Timed out waiting for download_models to complete")


def deploy_to_colab(config: ColabDeployConfig) -> int:
    """Provision a Colab session, install the plugin runtime, start mcp-proxy, and download models."""
    _require_binaries("colab", "ssh")
    archive = Path(config.release_archive).expanduser()
    if not archive.is_file():
        raise ColabError(f"Release archive not found: {archive}")
    ssh_key = config.resolved_ssh_key()
    _require_ssh_key(ssh_key)
    port = config.resolved_port()

    if config.create_session:
        print(f"[1/5] Creating Colab session {config.session!r} (--gpu {config.gpu})...", flush=True)
        _run_checked(["colab", "new", "-s", config.session, "--gpu", config.gpu])
    else:
        print(f"[1/5] Reusing existing Colab session {config.session!r}...", flush=True)

    remote_archive = f"/content/{config.plugin}-release.tar.gz"
    print(f"[2/5] Uploading plugin release archive to {remote_archive}...", flush=True)
    _run_checked(["colab", "upload", "-s", config.session, str(archive), remote_archive])

    print(f"[3/5] Installing runtime & starting mcp-proxy inside Colab session {config.session!r}...", flush=True)
    remote_script = build_remote_install_script(config)
    _run_checked(["colab", "exec", "-s", config.session], input_text=remote_script)

    print(f"[4/5] Opening SSH port-forward tunnel (127.0.0.1:{port} -> Colab:{port})...", flush=True)
    tunnel_cmd = build_ssh_tunnel_command(session=config.session, port=port, ssh_key=ssh_key, force=True)
    tunnel_proc = subprocess.Popen(tunnel_cmd)
    try:
        _wait_for_proxy(port)
        if config.download_models:
            print("[5/5] Triggering download_models via MCP...", flush=True)
            _download_models_via_mcp(port, config.workspace_dir)
        else:
            print("[5/5] Skipping download_models (--skip-models).", flush=True)
    except MCPError as exc:
        raise ColabError(f"MCP call failed during Colab deployment: {exc}") from exc
    finally:
        tunnel_proc.terminate()
        try:
            tunnel_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            tunnel_proc.kill()

    print(
        f"Deployed {config.plugin} on Colab session {config.session!r}.\n"
        f"Start tunnel: levin-mcp colab tunnel -s {config.session} -p {port}\n"
        f"Stop billing: levin-mcp colab stop -s {config.session}",
        flush=True,
    )
    return 0


def run_tunnel(*, session: str, port: int, ssh_key: str | Path = DEFAULT_COLAB_SSH_KEY) -> int:
    """Open a foreground single SSH port-forward tunnel to a Colab session."""
    _require_binaries("colab", "ssh")
    key_path = Path(ssh_key).expanduser()
    _require_ssh_key(key_path)
    cmd = build_ssh_tunnel_command(session=session, port=port, ssh_key=key_path, force=True)
    print(f"Forwarding 127.0.0.1:{port} -> Colab {session!r} 127.0.0.1:{port} (Ctrl+C to stop)...", flush=True)
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130


def show_status() -> int:
    """Show active Colab sessions and compute-unit usage."""
    _require_binaries("colab")
    _run_checked(["colab", "sessions"])
    _run_checked(["colab", "usage"])
    return 0


def stop_session(*, session: str | None = None, stop_all: bool = False) -> int:
    """Stop a Colab session or all active sessions."""
    _require_binaries("colab")
    cmd = ["colab", "stop"]
    if stop_all:
        cmd.append("--all")
    elif session:
        cmd.extend(["-s", session])
    _run_checked(cmd)
    return 0
