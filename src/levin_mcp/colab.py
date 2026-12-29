"""Google Colab deployment, local model upload, and SSH tunnel helpers."""

from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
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
DEFAULT_COLAB_WORKSPACE_DIR = "/content/levin-work"
DEFAULT_KNOWN_HOSTS = "/tmp/colab_known_hosts"
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class ColabError(RuntimeError):
    """Raised when a google-colab-cli deployment, upload, or tunnel operation fails."""


@dataclass(frozen=True)
class ReleaseMetadata:
    """Metadata extracted from a plugin release tarball's ``.levin-plugin/plugin.json``."""

    plugin_id: str
    version: str
    release_hash: str
    runtime_key: str
    cache_key: str
    runtime_spec_hash: str
    python_version: str
    package_count: int
    has_steps: bool


@dataclass(frozen=True)
class ColabDeployConfig:
    """Parameters for deploying a Levin MCP plugin onto a Colab runtime."""

    session: str = DEFAULT_COLAB_SESSION
    gpu: str = DEFAULT_COLAB_GPU
    plugin: str = DEFAULT_COLAB_PLUGIN
    port: int | None = None
    ssh_key: str = DEFAULT_COLAB_SSH_KEY
    release_archive: str = ""
    cache_key: str = ""
    runtime_spec_hash: str = ""
    release_hash: str = ""
    plugin_version: str = ""
    mcp_entry: str | None = None
    workspace_dir: str = DEFAULT_COLAB_WORKSPACE_DIR
    create_session: bool = True
    download_models: bool = True
    model_files: tuple[str, ...] = ()
    model_dir: str = ""
    model_archive: str = ""
    model_subdir: str = ""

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

    def has_local_models(self) -> bool:
        return bool(self.model_files or self.model_dir or self.model_archive)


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


def _validate_relative_subdir(subdir: str) -> str:
    cleaned = subdir.strip().strip("/")
    if not cleaned:
        return ""
    if cleaned.startswith("/") or ".." in Path(cleaned).parts:
        raise ColabError(f"Invalid relative --model-subdir: {subdir!r}")
    return cleaned


def model_cache_remote_path(plugin: str, subdir: str = "") -> str:
    """Return the remote ``$HOME``-relative path expression for a plugin model cache."""
    base = f"$HOME/.levin/plugins/models/{plugin}/.cache"
    rel = _validate_relative_subdir(subdir)
    return f"{base}/{rel}" if rel else base


def _validate_local_model_inputs(
    *,
    model_files: tuple[str, ...] = (),
    model_dir: str = "",
    model_archive: str = "",
    model_subdir: str = "",
) -> tuple[list[Path], Path | None, Path | None, str]:
    files: list[Path] = []
    for raw in model_files:
        p = Path(raw).expanduser()
        if not p.is_file():
            raise ColabError(f"Local model file not found: {p}")
        files.append(p)
    dir_path: Path | None = None
    if model_dir:
        p = Path(model_dir).expanduser()
        if not p.is_dir():
            raise ColabError(f"Local model directory not found: {p}")
        dir_path = p
    archive_path: Path | None = None
    if model_archive:
        p = Path(model_archive).expanduser()
        if not p.is_file():
            raise ColabError(f"Local model archive not found: {p}")
        archive_path = p
    return files, dir_path, archive_path, _validate_relative_subdir(model_subdir)


def inspect_release_archive(archive_path: Path | str, *, expected_plugin: str | None = None) -> ReleaseMetadata:
    """Inspect a plugin release tarball locally to fail fast and derive defaults."""
    path = Path(archive_path).expanduser()
    if not path.is_file():
        raise ColabError(f"Release archive not found: {path}")
    try:
        with tarfile.open(path, mode="r:*") as tf:
            manifest_member = None
            top_dirs: set[str] = set()
            for member in tf.getmembers():
                parts = Path(member.name.lstrip("./")).parts
                if not parts:
                    continue
                if parts[0]:
                    top_dirs.add(parts[0])
                if len(parts) == 3 and parts[1] == ".levin-plugin" and parts[2] == "plugin.json":
                    manifest_member = member
            if manifest_member is None:
                raise ColabError(
                    f"Release archive {path} does not contain <release>/.levin-plugin/plugin.json"
                )
            extracted = tf.extractfile(manifest_member)
            if extracted is None:
                raise ColabError(f"Unable to read {manifest_member.name} from {path}")
            data = json.loads(extracted.read().decode("utf-8"))
            release_hash = Path(manifest_member.name.lstrip("./")).parts[0]
    except ColabError:
        raise
    except Exception as exc:
        raise ColabError(f"Failed to inspect release archive {path}: {exc}") from exc

    plugin_id = str(data.get("name") or "").strip()
    if expected_plugin and plugin_id and plugin_id != expected_plugin:
        raise ColabError(
            f"Release archive plugin id {plugin_id!r} does not match requested plugin {expected_plugin!r}"
        )
    version = str(data.get("version") or "0.0.0").strip()
    runtimes = data.get("levin", {}).get("runtimes", {})
    if not isinstance(runtimes, dict) or not runtimes:
        raise ColabError(f"No runtimes declared in {path} .levin-plugin/plugin.json")
    runtime_key, runtime_spec = next(iter(runtimes.items()))
    cache_key = str(runtime_spec.get("cacheKey") or runtime_key).strip()
    canonical = json.dumps(runtime_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    runtime_spec_hash = hashlib.sha256(canonical).hexdigest()[:12]
    python_version = str(runtime_spec.get("python") or "3.12").strip()
    install = runtime_spec.get("install", {}) if isinstance(runtime_spec.get("install"), dict) else {}
    packages = install.get("packages") if isinstance(install.get("packages"), list) else []
    steps = install.get("steps") if isinstance(install.get("steps"), list) else []
    return ReleaseMetadata(
        plugin_id=plugin_id or (expected_plugin or ""),
        version=version,
        release_hash=release_hash,
        runtime_key=runtime_key,
        cache_key=cache_key,
        runtime_spec_hash=runtime_spec_hash,
        python_version=python_version,
        package_count=len(packages),
        has_steps=bool(steps),
    )


def _ssh_base_args(
    *,
    session: str,
    ssh_key: str | Path,
    force: bool = True,
    known_hosts: str = DEFAULT_KNOWN_HOSTS,
) -> list[str]:
    key_path = Path(ssh_key).expanduser()
    pub_key = key_path.with_suffix(key_path.suffix + ".pub")
    proxy_parts = ["colab", "ssh", "--proxy-mode"]
    if force:
        proxy_parts.append("--force")
    proxy_parts.extend(["-s", session, "-i", str(pub_key)])
    proxy_cmd = " ".join(shlex.quote(part) for part in proxy_parts)
    return [
        "ssh",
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
    ]


def build_ssh_tunnel_command(
    *,
    session: str,
    port: int,
    ssh_key: str | Path = DEFAULT_COLAB_SSH_KEY,
    force: bool = True,
    known_hosts: str = DEFAULT_KNOWN_HOSTS,
) -> list[str]:
    """Build the OpenSSH port-forward command routed through ``colab ssh --proxy-mode``."""
    base = _ssh_base_args(session=session, ssh_key=ssh_key, force=force, known_hosts=known_hosts)
    return [
        base[0],
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        *base[1:],
        "-L",
        f"{port}:127.0.0.1:{port}",
        f"root@colab-{session}",
    ]


def build_ssh_exec_command(
    *,
    session: str,
    remote_cmd: str,
    ssh_key: str | Path = DEFAULT_COLAB_SSH_KEY,
    force: bool = True,
    known_hosts: str = DEFAULT_KNOWN_HOSTS,
) -> list[str]:
    """Build an OpenSSH command that runs ``remote_cmd`` over ``colab ssh --proxy-mode``."""
    base = _ssh_base_args(session=session, ssh_key=ssh_key, force=force, known_hosts=known_hosts)
    return [*base, f"root@colab-{session}", remote_cmd]


def build_remote_install_script(
    config: ColabDeployConfig,
    meta: ReleaseMetadata | None = None,
    *,
    env_root: str = "$HOME/.levin/plugins/envs",
    model_cache_root: str = "$HOME/.levin/plugins/models",
    archive_remote_path: str | None = None,
    uv_cache_dir: str | None = None,
    pypi_index: str | None = None,
    hf_endpoint: str | None = None,
    uv_python_downloads: str | None = None,
    system_site_packages: bool = False,
) -> str:
    """Generate the bash script run over SSH to install the plugin runtime and start mcp-proxy.

    Reads runtime key, Python version, pip packages, and setup steps dynamically from
    ``.levin-plugin/plugin.json`` inside the extracted release so it works across all
    12 Levin MCP plugins (including ``molprobity``, ``pyrosetta``, and ``gromacs``).
    """
    port = config.resolved_port()
    entry = config.resolved_entry()
    plugin_q = shlex.quote(config.plugin)
    cache_key = config.cache_key or (meta.cache_key if meta else "runner")
    runtime_spec_hash = config.runtime_spec_hash or (meta.runtime_spec_hash if meta else "colab")
    release_hash = config.release_hash or (meta.release_hash if meta else "")
    plugin_version = config.plugin_version or (meta.version if meta else "")
    cache_key_q = shlex.quote(cache_key)
    spec_hash_q = shlex.quote(runtime_spec_hash)
    rel_hash_q = shlex.quote(release_hash)
    ver_q = shlex.quote(plugin_version)
    entry_q = shlex.quote(entry)
    workspace_q = shlex.quote(config.workspace_dir)
    archive_expr = shlex.quote(archive_remote_path) if archive_remote_path else '"/content/${PLUGIN_ID}-release.tar.gz"'
    extra_env_lines: list[str] = []
    if uv_cache_dir:
        extra_env_lines.append(f"export UV_CACHE_DIR={shlex.quote(uv_cache_dir)}")
        extra_env_lines.append('mkdir -p "$UV_CACHE_DIR"')
    if pypi_index:
        extra_env_lines.append(f"export UV_DEFAULT_INDEX={shlex.quote(pypi_index)}")
        extra_env_lines.append(f"export PIP_INDEX_URL={shlex.quote(pypi_index)}")
    if uv_python_downloads:
        extra_env_lines.append(f"export UV_PYTHON_DOWNLOADS={shlex.quote(uv_python_downloads)}")
    if hf_endpoint:
        extra_env_lines.append(f"export HF_ENDPOINT={shlex.quote(hf_endpoint)}")
    extra_env_block = ("\n".join(extra_env_lines) + "\n") if extra_env_lines else ""
    venv_flags = "--system-site-packages " if system_site_packages else ""
    env_file_hf_line = f"HF_ENDPOINT={hf_endpoint}\n" if hf_endpoint else ""

    return f"""set -euo pipefail
PLUGIN_ID={plugin_q}
CACHE_KEY={cache_key_q}
SPEC_HASH={spec_hash_q}
EXPLICIT_REL_HASH={rel_hash_q}
EXPLICIT_VERSION={ver_q}
MCP_ENTRY={entry_q}
MCP_PROXY_PORT={port}
WORKSPACE_DIR={workspace_q}
ARCHIVE={archive_expr}

PLUGIN_BASE="{env_root}/${{PLUGIN_ID}}/${{CACHE_KEY}}/${{SPEC_HASH}}"
RUNTIME_DATA="$PLUGIN_BASE/runtime-data"
MODEL_CACHE="{model_cache_root}/${{PLUGIN_ID}}/.cache"
PY="$PLUGIN_BASE/venv/bin/python"
ENV_FILE="$HOME/.config/levin-mcp-http/${{PLUGIN_ID}}.env"
LOG_FILE="$HOME/.config/levin-mcp-http/${{PLUGIN_ID}}.log"
PID_FILE="$HOME/.config/levin-mcp-http/${{PLUGIN_ID}}.pid"

mkdir -p "$PLUGIN_BASE/releases" "$RUNTIME_DATA" "$MODEL_CACHE" "$WORKSPACE_DIR" "$HOME/.config/levin-mcp-http"

echo "[install 1/5] Extracting release archive..."
if [ -n "$EXPLICIT_REL_HASH" ]; then
  REL_HASH="$EXPLICIT_REL_HASH"
else
  REL_HASH=$(tar -tzf "$ARCHIVE" | awk -F/ 'NF>=2 && $1!="." && $1!="" {{print $1; exit}}')
fi
REL="$PLUGIN_BASE/releases/${{REL_HASH}}"
tar -xzf "$ARCHIVE" -C "$PLUGIN_BASE/releases/"

echo "[install 2/5] Ensuring uv and mcp-proxy..."
export PATH="$HOME/.local/bin:/root/miniconda3/bin:/opt/conda/bin:/usr/local/bin:$PATH"
{extra_env_block}if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing uv..."
  if command -v python3 >/dev/null 2>&1; then
    python3 -m pip install --no-cache-dir -U uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:/root/miniconda3/bin:/opt/conda/bin:/usr/local/bin:$PATH"
fi
if ! command -v mcp-proxy >/dev/null 2>&1; then
  SYS_PY=$(command -v python3 || true)
  if [ -n "$SYS_PY" ]; then
    uv tool install --python "$SYS_PY" 'mcp-proxy>=0.15.3'
  else
    uv tool install 'mcp-proxy>=0.15.3'
  fi
fi

META_JSON=$(python3 - "$REL/.levin-plugin/plugin.json" <<'PYEOF'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
runtimes = data.get("levin", {{}}).get("runtimes", {{}})
rt_key, rt = next(iter(runtimes.items()))
inst = rt.get("install", {{}}) if isinstance(rt.get("install"), dict) else {{}}
out = {{
    "version": str(data.get("version") or "0.0.0"),
    "runtime_key": rt_key,
    "python": str(rt.get("python") or "3.12"),
    "packages": inst.get("packages") or [],
    "steps": inst.get("steps") or [],
}}
print(json.dumps(out))
PYEOF
)

PY_VER=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["python"])' "$META_JSON")
PLUGIN_VERSION="$EXPLICIT_VERSION"
if [ -z "$PLUGIN_VERSION" ]; then
  PLUGIN_VERSION=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["version"])' "$META_JSON")
fi

echo "[install 3/5] Checking GPU/CUDA compatibility and creating virtualenv (python $PY_VER)..."
python3 - "$META_JSON" <<'PYEOF'
import json, re, shutil, subprocess, sys

meta = json.loads(sys.argv[1])
pkgs = [str(p) for p in (meta.get("packages") or [])]

def _ver_tuple(raw: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\\d+", raw)]
    return tuple(nums[:2]) if nums else ()

if shutil.which("nvidia-smi") is None:
    print("[gpu] nvidia-smi not found (CPU-only runtime).")
    sys.exit(0)

try:
    banner = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL, timeout=10)
    m = re.search(r"CUDA Version:\\s*([0-9]+(?:\\.[0-9]+)?)", banner)
    driver_cuda = m.group(1) if m else ""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    ).strip().splitlines()
except Exception as exc:
    print(f"[gpu] warning: unable to query nvidia-smi ({{exc}})")
    sys.exit(0)

driver_ver = _ver_tuple(driver_cuda)
torch_pkg = next((p for p in pkgs if re.match(r"^torch($|[=<>!~\\[])", p, re.I)), "")
torch_ver_m = re.search(r"==\\s*([0-9]+\\.[0-9]+)", torch_pkg)
torch_ver = _ver_tuple(torch_ver_m.group(1)) if torch_ver_m else ()

for row in rows:
    parts = [c.strip() for c in row.split(",")]
    if len(parts) < 3:
        continue
    name, mem, cc = parts[0], parts[1], parts[2]
    print(f"[gpu] {{name}} | {{mem}} | compute_cap={{cc}} | driver_cuda={{driver_cuda or 'unknown'}}")
    cc_ver = _ver_tuple(cc)
    if cc_ver >= (12, 0):
        if driver_ver and driver_ver < (12, 8):
            print(f"[gpu] WARNING: {{name}} (sm_120) typically requires CUDA 12.8+ driver, detected {{driver_cuda}}.")
        if torch_ver and torch_ver < (2, 7):
            print(f"[gpu] WARNING: {{name}} (sm_120) may lack kernels in pinned {{torch_pkg!r}} (prefer torch>=2.7+cu128).")
    elif cc_ver >= (8, 0) and driver_ver and driver_ver < (11, 1):
        print(f"[gpu] WARNING: {{name}} (compute_cap={{cc}}) requires CUDA 11.1+ driver, detected {{driver_cuda}}.")
PYEOF

if [ ! -x "$PY" ]; then
  uv venv {venv_flags}--python "$PY_VER" "$PLUGIN_BASE/venv"
fi

REQ_FILE="/tmp/${{PLUGIN_ID}}-reqs.txt"
python3 -c 'import json,sys; pkgs=json.loads(sys.argv[1])["packages"]; print("\\n".join(pkgs))' "$META_JSON" > "$REQ_FILE"
if [ -s "$REQ_FILE" ]; then
  UV_START=$SECONDS
  uv pip install --python "$PY" -r "$REQ_FILE" &
  UV_PID=$!
  while kill -0 "$UV_PID" 2>/dev/null; do
    sleep 15
    if kill -0 "$UV_PID" 2>/dev/null; then
      UV_SZ=$(du -sh "$PLUGIN_BASE/venv" "${{UV_CACHE_DIR:-$HOME/.cache/uv}}" 2>/dev/null | tr '\\n' ' ' || true)
      echo "[uv progress] elapsed=$((SECONDS - UV_START))s $UV_SZ"
    fi
  done
  wait "$UV_PID"
else
  echo "No pip packages declared for ${{PLUGIN_ID}}; skipping uv pip install."
fi

cat > "$ENV_FILE" <<ENVEOF
LEVIN_PLUGIN_ROOT=$REL
LEVIN_PLUGIN_RUNTIME_DATA_DIR=$RUNTIME_DATA
LEVIN_PLUGIN_PYTHON=$PY
LEVIN_PLUGIN_ID=$PLUGIN_ID
LEVIN_PLUGIN_VERSION=$PLUGIN_VERSION
LEVIN_PLUGIN_CONTRACT_VERSION=3
LEVIN_PLUGIN_SDK_ABI_VERSION=3
LEVIN_PLUGIN_MODEL_CACHE_DIR=$MODEL_CACHE
MCP_ENTRY=$MCP_ENTRY
MCP_PROXY_PORT=$MCP_PROXY_PORT
{env_file_hf_line}ENVEOF

set -a
. "$ENV_FILE"
set +a

echo "[install 4/5] Running plugin setup_runtime steps..."
PYTHONUNBUFFERED=1 python3 - "$META_JSON" "$PY" "$REL" <<'PYEOF'
import json, subprocess, sys
meta = json.loads(sys.argv[1])
py = sys.argv[2]
rel = sys.argv[3]
for idx, step in enumerate(meta.get("steps") or []):
    if step.get("kind") != "command":
        continue
    cmd_raw = step.get("command") or "${{python}}"
    cmd = py if cmd_raw == "${{python}}" else cmd_raw
    args = [py if a == "${{python}}" else str(a) for a in (step.get("args") or [])]
    full = [cmd, *args]
    print(f"[setup step {{idx+1}}] {{' '.join(full)}}", flush=True)
    res = subprocess.run(full, cwd=rel, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)
PYEOF

echo "[install 5/5] Starting mcp-proxy on 127.0.0.1:$MCP_PROXY_PORT..."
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

for _ in $(seq 1 30); do
  if curl --noproxy '*' -sS -m 2 "http://127.0.0.1:$MCP_PROXY_PORT/status" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl --noproxy '*' -sS -m 5 "http://127.0.0.1:$MCP_PROXY_PORT/status"
echo ""
"""


def _run_checked(cmd: list[str], *, input_text: str | None = None) -> None:
    result = subprocess.run(cmd, input=input_text, text=True, check=False)
    if result.returncode != 0:
        raise ColabError(f"Command failed (exit {result.returncode}): {' '.join(cmd)}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _stream_file_via_ssh(
    *,
    session: str,
    ssh_key: Path,
    local_file: Path,
    remote_dir_expr: str,
    remote_name: str,
    extract_tar: bool = False,
) -> None:
    """Stream a local file of any size to Colab over a single SSH connection."""
    total_bytes = local_file.stat().st_size
    dest_expr = f"{remote_dir_expr}/{shlex.quote(remote_name)}"
    tmp_expr = f"{dest_expr}.part"
    if extract_tar:
        remote_cmd = (
            f"set -euo pipefail; mkdir -p {remote_dir_expr}; "
            f"tar -xf - -C {remote_dir_expr}; "
            f"ls -lh {remote_dir_expr}"
        )
    else:
        remote_cmd = (
            f"set -euo pipefail; mkdir -p {remote_dir_expr}; "
            f"cat > {tmp_expr}; mv -f {tmp_expr} {dest_expr}; "
            f"sha256sum {dest_expr}; stat -c%s {dest_expr}"
        )
    ssh_cmd = build_ssh_exec_command(session=session, remote_cmd=remote_cmd, ssh_key=ssh_key, force=True)
    action = "Extracting archive" if extract_tar else f"Uploading {remote_name}"
    print(f"{action} ({total_bytes / (1024 * 1024):.1f} MiB) over SSH stream...", flush=True)

    proc = subprocess.Popen(ssh_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sent = 0
    last_report = time.monotonic()
    local_sha = hashlib.sha256() if not extract_tar else None
    assert proc.stdin is not None
    try:
        with local_file.open("rb") as handle:
            while True:
                chunk = handle.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                proc.stdin.write(chunk)
                sent += len(chunk)
                if local_sha is not None:
                    local_sha.update(chunk)
                now = time.monotonic()
                if now - last_report >= 5.0 or sent == total_bytes:
                    pct = (sent / total_bytes * 100.0) if total_bytes else 100.0
                    print(f"  {sent / (1024 * 1024):.1f}/{total_bytes / (1024 * 1024):.1f} MiB ({pct:.1f}%)", flush=True)
                    last_report = now
        proc.stdin.flush()
        proc.stdin.close()
    except BrokenPipeError:
        try:
            proc.stdin.close()
        except OSError:
            pass
    out_bytes = proc.stdout.read() if proc.stdout is not None else b""
    err_bytes = proc.stderr.read() if proc.stderr is not None else b""
    proc.wait()
    stdout = out_bytes.decode("utf-8", errors="replace").strip()
    stderr = err_bytes.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise ColabError(f"SSH model upload failed (exit {proc.returncode}): {stderr or stdout}")
    if local_sha is not None:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if lines:
            remote_sha = lines[0].split()[0]
            expected_sha = local_sha.hexdigest()
            if remote_sha != expected_sha:
                raise ColabError(
                    f"Uploaded file SHA-256 mismatch for {local_file.name}: "
                    f"local={expected_sha} remote={remote_sha}"
                )
            print(f"  verified sha256={remote_sha}", flush=True)
    elif stdout:
        print(stdout, flush=True)


def _stream_dir_via_ssh(
    *,
    session: str,
    ssh_key: Path,
    local_dir: Path,
    remote_dir_expr: str,
) -> None:
    """Stream a local model directory into ``remote_dir_expr`` via tar-over-SSH."""
    remote_cmd = f"set -euo pipefail; mkdir -p {remote_dir_expr}; tar -xf - -C {remote_dir_expr}; ls -lh {remote_dir_expr}"
    ssh_cmd = build_ssh_exec_command(session=session, remote_cmd=remote_cmd, ssh_key=ssh_key, force=True)
    tar_cmd = ["tar", "-C", str(local_dir), "-cf", "-", "."]
    print(f"Streaming directory {local_dir} -> {remote_dir_expr} over SSH...", flush=True)
    tar_proc = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert tar_proc.stdout is not None
    ssh_proc = subprocess.Popen(ssh_cmd, stdin=tar_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tar_proc.stdout.close()
    ssh_out, ssh_err = ssh_proc.communicate()
    tar_err = tar_proc.stderr.read() if tar_proc.stderr is not None else b""
    tar_rc = tar_proc.wait()
    if tar_rc != 0:
        raise ColabError(f"Local tar failed (exit {tar_rc}): {tar_err.decode('utf-8', errors='replace').strip()}")
    if ssh_proc.returncode != 0:
        raise ColabError(
            f"SSH model dir upload failed (exit {ssh_proc.returncode}): "
            f"{ssh_err.decode('utf-8', errors='replace').strip()}"
        )
    stdout = ssh_out.decode("utf-8", errors="replace").strip()
    if stdout:
        print(stdout, flush=True)


def upload_models_to_colab(
    *,
    plugin: str,
    session: str = DEFAULT_COLAB_SESSION,
    ssh_key: str | Path = DEFAULT_COLAB_SSH_KEY,
    model_files: tuple[str, ...] = (),
    model_dir: str = "",
    model_archive: str = "",
    model_subdir: str = "",
) -> int:
    """Upload local model files, directory, or archive into a plugin's Colab model cache.

    Uses streaming SSH rather than ``colab upload`` because ``colab upload`` buffers
    and base64-encodes the entire file in memory as a single JSON PUT request, which
    cannot handle multi-hundred-MB or multi-GB weights such as ``af3.bin.zst``.
    """
    get_plugin(plugin)
    _require_binaries("colab", "ssh")
    key_path = Path(ssh_key).expanduser()
    _require_ssh_key(key_path)
    files, dir_path, archive_path, subdir = _validate_local_model_inputs(
        model_files=model_files,
        model_dir=model_dir,
        model_archive=model_archive,
        model_subdir=model_subdir,
    )
    if not files and dir_path is None and archive_path is None:
        raise ColabError("Specify at least one of --model-file, --model-dir, or --model-archive.")

    remote_dir_expr = model_cache_remote_path(plugin, subdir)
    for fp in files:
        _stream_file_via_ssh(
            session=session,
            ssh_key=key_path,
            local_file=fp,
            remote_dir_expr=remote_dir_expr,
            remote_name=fp.name,
            extract_tar=False,
        )
    if archive_path is not None:
        _stream_file_via_ssh(
            session=session,
            ssh_key=key_path,
            local_file=archive_path,
            remote_dir_expr=remote_dir_expr,
            remote_name=archive_path.name,
            extract_tar=True,
        )
    if dir_path is not None:
        _stream_dir_via_ssh(
            session=session,
            ssh_key=key_path,
            local_dir=dir_path,
            remote_dir_expr=remote_dir_expr,
        )
    return 0


def _wait_for_proxy(port: int, timeout_s: float = 30.0) -> None:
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


def _format_bytes(num_bytes: float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.0f} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def format_download_progress(attempt: int, payload: dict[str, Any]) -> str:
    """Format a concise live progress line from a ``download_models_status`` payload."""
    status = str(payload.get("status") or "unknown")
    parts = [f"[{attempt}] download_models status={status}"]
    progress = payload.get("progress") if isinstance(payload.get("progress"), dict) else {}

    pct = payload.get("progress_percent")
    if pct is None:
        pct = progress.get("progress_percent")
    if isinstance(pct, (int, float)):
        parts.append(f"{float(pct):.1f}%")

    downloaded = payload.get("downloaded_bytes")
    if downloaded is None:
        downloaded = progress.get("downloaded_bytes")
    total = payload.get("total_bytes")
    if total is None:
        total = progress.get("total_bytes")
    if isinstance(downloaded, (int, float)) and downloaded > 0:
        if isinstance(total, (int, float)) and total > 0:
            parts.append(f"({_format_bytes(downloaded)}/{_format_bytes(total)})")
        else:
            parts.append(f"({_format_bytes(downloaded)})")

    bps = payload.get("bytes_per_second")
    if bps is None:
        bps = progress.get("bytes_per_second")
    if isinstance(bps, (int, float)) and bps > 0:
        parts.append(f"{_format_bytes(bps)}/s")

    eta = payload.get("eta_seconds")
    if eta is None:
        eta = progress.get("eta_seconds")
    if isinstance(eta, (int, float)) and eta >= 0:
        parts.append(f"ETA {int(eta)}s")

    current_file = payload.get("current_file") or progress.get("current_file")
    if isinstance(current_file, str) and current_file and current_file != "pending":
        parts.append(f"file={current_file}")

    return " ".join(parts)


def _download_models_via_mcp(
    port: int,
    workspace_dir: str,
    *,
    poll_interval_s: float = 5.0,
    max_attempts: int = 360,
) -> dict[str, Any] | None:
    url = f"http://127.0.0.1:{port}/mcp"
    client = MCPHttpClient(url, timeout=120.0)
    client.initialize()
    tools = client.list_tools()
    tool_names = {str(t.get("name")) for t in tools if isinstance(t, dict)}
    if "download_models" not in tool_names:
        print("Plugin does not expose download_models tool; skipping model download.", flush=True)
        return None
    launch_raw = client.call_tool("download_models", {"workspace_dir": workspace_dir})
    launch, is_error = extract_tool_payload(launch_raw)
    if is_error:
        raise ColabError(f"download_models returned error: {launch}")
    if not isinstance(launch, dict):
        raise ColabError(f"Unexpected download_models payload: {launch!r}")
    job_id = launch.get("job_id")
    if not job_id:
        if launch.get("status") in {"completed", "succeeded", "ready"} or launch.get("ready") is True:
            print(f"download_models completed immediately: {json.dumps(launch)}", flush=True)
            return launch
        raise ColabError(f"download_models did not return a job_id: {json.dumps(launch)}")
    print(f"download_models job_id={job_id}", flush=True)

    for attempt in range(1, max_attempts + 1):
        time.sleep(poll_interval_s)
        status_raw = client.call_tool(
            "download_models_status",
            {"workspace_dir": workspace_dir, "job_id": job_id},
        )
        payload, st_error = extract_tool_payload(status_raw)
        if st_error:
            raise ColabError(f"download_models_status returned error: {payload}")
        if not isinstance(payload, dict):
            raise ColabError(f"Unexpected download_models_status payload: {payload!r}")
        status = payload.get("status")
        print(format_download_progress(attempt, payload), flush=True)
        if status in {"completed", "succeeded"}:
            return payload
        if status == "failed":
            raise ColabError(f"download_models failed: {json.dumps(payload)}")
    raise ColabError("Timed out waiting for download_models to complete")


def deploy_to_colab(config: ColabDeployConfig) -> int:
    """Provision a Colab session, install plugin runtime, optionally upload models, and start mcp-proxy."""
    _require_binaries("colab", "ssh")
    port = config.resolved_port()
    config.resolved_entry()
    meta = inspect_release_archive(config.release_archive, expected_plugin=config.plugin)
    archive = Path(config.release_archive).expanduser()
    ssh_key = config.resolved_ssh_key()
    _require_ssh_key(ssh_key)
    if config.has_local_models():
        _validate_local_model_inputs(
            model_files=config.model_files,
            model_dir=config.model_dir,
            model_archive=config.model_archive,
            model_subdir=config.model_subdir,
        )

    if config.create_session:
        print(f"[1/6] Creating Colab session {config.session!r} (--gpu {config.gpu})...", flush=True)
        _run_checked(["colab", "new", "-s", config.session, "--gpu", config.gpu])
    else:
        print(f"[1/6] Reusing existing Colab session {config.session!r}...", flush=True)

    remote_archive = f"/content/{config.plugin}-release.tar.gz"
    print(f"[2/6] Uploading plugin release archive ({meta.plugin_id} v{meta.version}) to {remote_archive}...", flush=True)
    _run_checked(["colab", "upload", "-s", config.session, str(archive), remote_archive])

    print(f"[3/6] Installing runtime & starting mcp-proxy over SSH inside Colab session {config.session!r}...", flush=True)
    remote_script = build_remote_install_script(config, meta=meta)
    install_cmd = build_ssh_exec_command(
        session=config.session,
        remote_cmd="bash -s",
        ssh_key=ssh_key,
        force=True,
    )
    _run_checked(install_cmd, input_text=remote_script)

    if config.has_local_models():
        print(f"[4/6] Streaming local model assets into {config.plugin} cache over SSH...", flush=True)
        upload_models_to_colab(
            plugin=config.plugin,
            session=config.session,
            ssh_key=ssh_key,
            model_files=config.model_files,
            model_dir=config.model_dir,
            model_archive=config.model_archive,
            model_subdir=config.model_subdir,
        )
    else:
        print("[4/6] No local model assets specified.", flush=True)

    print(f"[5/6] Opening SSH port-forward tunnel (127.0.0.1:{port} -> Colab:{port})...", flush=True)
    tunnel_cmd = build_ssh_tunnel_command(session=config.session, port=port, ssh_key=ssh_key, force=True)
    tunnel_proc = subprocess.Popen(tunnel_cmd)
    try:
        _wait_for_proxy(port)
        if config.download_models:
            print("[6/6] Running download_models / in-place verification via MCP...", flush=True)
            _download_models_via_mcp(port, config.workspace_dir)
        else:
            print("[6/6] Skipping download_models (--skip-models).", flush=True)
    except MCPError as exc:
        raise ColabError(f"MCP call failed during Colab deployment: {exc}") from exc
    finally:
        tunnel_proc.terminate()
        try:
            tunnel_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            tunnel_proc.kill()

    print(
        f"Deployed {config.plugin} v{meta.version} on Colab session {config.session!r}.\n"
        f"Start tunnel: levin-mcp colab tunnel -s {config.session} -p {port}\n"
        f"Check health: levin-mcp check {config.plugin} --host 127.0.0.1 --port {port}\n"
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
