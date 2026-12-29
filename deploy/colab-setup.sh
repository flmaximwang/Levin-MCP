#!/usr/bin/env bash
# Deploy a Levin Harness MCP plugin (default: protenix-v2) onto a Google Colab
# runtime using google-colab-cli without systemd.
#
# Only the small plugin release tarball (~1.4 MB) is uploaded; the Python venv,
# upstream archive, and model weights are fetched directly inside the Colab VM.
set -euo pipefail

SESSION="${COLAB_SESSION:-levin-protenix}"
GPU="${COLAB_GPU:-G4}"
PLUGIN="${LEVIN_PLUGIN_ID:-protenix-v2}"
PORT="${MCP_PROXY_PORT:-8203}"
SSH_KEY="${COLAB_SSH_KEY:-$HOME/.ssh/google_colab}"
RELEASE_ARCHIVE="${LEVIN_RELEASE_ARCHIVE:-}"
CACHE_KEY="${LEVIN_CACHE_KEY:-runner-torch28-hft}"
RUNTIME_SPEC_HASH="${LEVIN_RUNTIME_SPEC_HASH:-f7b68382c503}"
RELEASE_HASH="${LEVIN_RELEASE_HASH:-1248e031038333e44145ac62cf76da1a0ef2dd0b10cc98736ab2b921c5c4f585}"
PLUGIN_VERSION="${LEVIN_PLUGIN_VERSION:-0.3.21}"
MCP_ENTRY="${MCP_ENTRY:-mcp/runner/server.py}"
WORKSPACE_DIR="${LEVIN_WORKSPACE_DIR:-/content/levin-work}"
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-1}"
CREATE_SESSION="${CREATE_SESSION:-1}"

usage() {
  cat <<EOF
Usage: $(basename "$0") --release-archive /path/to/${PLUGIN}-release.tar.gz [options]

Options:
  -s, --session NAME         Colab session name (default: ${SESSION})
  -g, --gpu GPU              GPU variant: G4, A100, L4, T4 (default: ${GPU})
  -i, --identity PATH        SSH private key path (default: ${SSH_KEY})
  -p, --port PORT            mcp-proxy port (default: ${PORT})
      --release-archive FILE Path to plugin release tarball (required)
      --no-create            Reuse an existing Colab session instead of creating one
      --skip-models          Skip invoking download_models after startup
  -h, --help                 Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -s|--session) SESSION="$2"; shift 2 ;;
    -g|--gpu) GPU="$2"; shift 2 ;;
    -i|--identity) SSH_KEY="$2"; shift 2 ;;
    -p|--port) PORT="$2"; shift 2 ;;
    --release-archive) RELEASE_ARCHIVE="$2"; shift 2 ;;
    --no-create) CREATE_SESSION=0; shift ;;
    --skip-models) DOWNLOAD_MODELS=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [ -z "$RELEASE_ARCHIVE" ] || [ ! -f "$RELEASE_ARCHIVE" ]; then
  echo "Error: --release-archive must point to an existing plugin release tarball." >&2
  usage
  exit 1
fi

if [ ! -f "${SSH_KEY}.pub" ]; then
  echo "Error: SSH public key not found: ${SSH_KEY}.pub" >&2
  echo "Generate one with: ssh-keygen -t ed25519 -f '${SSH_KEY}' -N '' -C google-colab-cli" >&2
  exit 1
fi

for cmd in colab ssh levin-mcp python3 curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required command not found: $cmd" >&2
    exit 1
  fi
done

if [ "$CREATE_SESSION" -eq 1 ]; then
  echo "[1/5] Creating Colab session '${SESSION}' (--gpu ${GPU})..."
  colab new -s "$SESSION" --gpu "$GPU"
else
  echo "[1/5] Reusing existing Colab session '${SESSION}'..."
fi

echo "[2/5] Uploading plugin release archive to /content/${PLUGIN}-release.tar.gz..."
colab upload -s "$SESSION" "$RELEASE_ARCHIVE" "/content/${PLUGIN}-release.tar.gz"

echo "[3/5] Installing runtime & starting mcp-proxy inside Colab session '${SESSION}'..."
REMOTE_SCRIPT=$(cat <<EOF
import subprocess, sys

script = r"""
set -euo pipefail
PLUGIN_BASE="\$HOME/.levin/plugins/envs/${PLUGIN}/${CACHE_KEY}/${RUNTIME_SPEC_HASH}"
REL="\$PLUGIN_BASE/releases/${RELEASE_HASH}"
RUNTIME_DATA="\$PLUGIN_BASE/runtime-data"
MODEL_CACHE="\$HOME/.levin/plugins/models/${PLUGIN}/.cache"
PY="\$PLUGIN_BASE/venv/bin/python"
ENV_FILE="\$HOME/.config/levin-mcp-http/${PLUGIN}.env"
LOG_FILE="\$HOME/.config/levin-mcp-http/${PLUGIN}.log"
PID_FILE="\$HOME/.config/levin-mcp-http/${PLUGIN}.pid"

mkdir -p "\$PLUGIN_BASE/releases" "\$RUNTIME_DATA" "\$MODEL_CACHE" "${WORKSPACE_DIR}" "\$HOME/.config/levin-mcp-http"
tar -xzf "/content/${PLUGIN}-release.tar.gz" -C "\$PLUGIN_BASE/releases/"

export PATH="\$HOME/.local/bin:\$PATH"
if ! command -v mcp-proxy >/dev/null 2>&1; then
  uv tool install 'mcp-proxy>=0.15.3'
fi

if [ ! -x "\$PY" ]; then
  uv venv --python 3.12 "\$PLUGIN_BASE/venv"
fi

python3 - "\$REL/.levin-plugin/plugin.json" > "/tmp/${PLUGIN}-reqs.txt" <<'PYEOF'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("\n".join(data["levin"]["runtimes"]["runner"]["install"]["packages"]))
PYEOF
uv pip install --python "\$PY" -r "/tmp/${PLUGIN}-reqs.txt"

SETUP_REV=\$(python3 - "\$REL/.levin-plugin/plugin.json" <<'PYEOF'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text())
args = data["levin"]["runtimes"]["runner"]["install"]["steps"][0]["args"]
print(args[args.index("--expected-revision") + 1])
PYEOF
)

cat > "\$ENV_FILE" <<ENVEOF
LEVIN_PLUGIN_ROOT=\$REL
LEVIN_PLUGIN_RUNTIME_DATA_DIR=\$RUNTIME_DATA
LEVIN_PLUGIN_PYTHON=\$PY
LEVIN_PLUGIN_ID=${PLUGIN}
LEVIN_PLUGIN_VERSION=${PLUGIN_VERSION}
LEVIN_PLUGIN_CONTRACT_VERSION=3
LEVIN_PLUGIN_SDK_ABI_VERSION=3
LEVIN_PLUGIN_MODEL_CACHE_DIR=\$MODEL_CACHE
MCP_ENTRY=${MCP_ENTRY}
MCP_PROXY_PORT=${PORT}
ENVEOF

set -a
. "\$ENV_FILE"
set +a

(cd "\$REL" && "\$PY" ./mcp/runner/setup_runtime.py --expected-revision "\$SETUP_REV")

if [ -f "\$PID_FILE" ] && kill -0 "\$(cat "\$PID_FILE")" 2>/dev/null; then
  kill "\$(cat "\$PID_FILE")" 2>/dev/null || true
  sleep 1
fi

nohup env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \\
  mcp-proxy \\
  --transport streamablehttp \\
  --host 127.0.0.1 \\
  --port "\$MCP_PROXY_PORT" \\
  --cwd "\$LEVIN_PLUGIN_ROOT" \\
  --pass-environment \\
  --allowed-host 127.0.0.1:* \\
  --allowed-host localhost:* \\
  -- "\$LEVIN_PLUGIN_PYTHON" "\$LEVIN_PLUGIN_ROOT/\$MCP_ENTRY" \\
  > "\$LOG_FILE" 2>&1 < /dev/null &
echo \$! > "\$PID_FILE"

for _ in \$(seq 1 20); do
  if curl -sS -m 2 "http://127.0.0.1:\$MCP_PROXY_PORT/status" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -sS -m 5 "http://127.0.0.1:\$MCP_PROXY_PORT/status"
echo ""
"""

res = subprocess.run(["bash", "-lc", script], check=False)
sys.exit(res.returncode)
EOF
)
printf '%s\n' "$REMOTE_SCRIPT" | colab exec -s "$SESSION"

echo "[4/5] Opening single SSH port-forward tunnel (127.0.0.1:${PORT} -> Colab:${PORT})..."
ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o StrictHostKeyChecking=accept-new \
  -o UserKnownHostsFile=/tmp/colab_known_hosts \
  -o "ProxyCommand=colab ssh --proxy-mode --force -s ${SESSION} -i ${SSH_KEY}.pub" \
  -i "$SSH_KEY" \
  -L "${PORT}:127.0.0.1:${PORT}" \
  "root@colab-${SESSION}" &
TUN_PID=$!
trap 'kill "$TUN_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 20); do
  if curl -sS -m 2 "http://127.0.0.1:${PORT}/status" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [ "$DOWNLOAD_MODELS" -eq 1 ]; then
  echo "[5/5] Triggering download_models via MCP..."
  OUT=$(levin-mcp call "$PLUGIN" download_models --host 127.0.0.1 --port "$PORT" \
    --args "{\"workspace_dir\":\"${WORKSPACE_DIR}\"}")
  JOB_ID=$(printf '%s' "$OUT" | python3 -c 'import json, sys; print(json.load(sys.stdin)["job_id"])')
  echo "download_models job_id=${JOB_ID}"
  for i in $(seq 1 90); do
    sleep 10
    ST=$(levin-mcp call "$PLUGIN" download_models_status --host 127.0.0.1 --port "$PORT" \
      --args "{\"workspace_dir\":\"${WORKSPACE_DIR}\",\"job_id\":\"${JOB_ID}\"}")
    STATUS=$(printf '%s' "$ST" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("status"))')
    echo "[$i] download_models status=${STATUS}"
    if [ "$STATUS" = "completed" ] || [ "$STATUS" = "succeeded" ]; then
      break
    fi
    if [ "$STATUS" = "failed" ]; then
      echo "$ST" >&2
      exit 1
    fi
  done
else
  echo "[5/5] Skipping download_models (--skip-models)."
fi

levin-mcp check "$PLUGIN" --host 127.0.0.1 --port "$PORT"
echo "Done. Remember to stop billing when finished: colab stop -s ${SESSION}"
