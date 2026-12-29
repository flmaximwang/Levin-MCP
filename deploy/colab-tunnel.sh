#!/usr/bin/env bash
# Open a single SSH-over-WebSocket port-forward tunnel to a Colab session.
# Colab allows only one concurrent `colab ssh` connection per runtime, so
# --force is used to replace any stale session.
set -euo pipefail

SESSION="${COLAB_SESSION:-levin-protenix}"
PORT="${MCP_PROXY_PORT:-8203}"
SSH_KEY="${COLAB_SSH_KEY:-$HOME/.ssh/google_colab}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [-s SESSION] [-p PORT] [-i SSH_KEY]

Forwards local 127.0.0.1:PORT -> Colab 127.0.0.1:PORT via \`colab ssh --proxy-mode\`.
Keep this process running in a terminal while using \`levin-mcp --host 127.0.0.1\`.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -s|--session) SESSION="$2"; shift 2 ;;
    -p|--port) PORT="$2"; shift 2 ;;
    -i|--identity) SSH_KEY="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [ ! -f "${SSH_KEY}.pub" ]; then
  echo "Error: SSH public key not found: ${SSH_KEY}.pub" >&2
  exit 1
fi

echo "Forwarding 127.0.0.1:${PORT} -> Colab '${SESSION}' 127.0.0.1:${PORT} (Ctrl+C to stop)..."
exec ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o StrictHostKeyChecking=accept-new \
  -o UserKnownHostsFile=/tmp/colab_known_hosts \
  -o "ProxyCommand=colab ssh --proxy-mode --force -s ${SESSION} -i ${SSH_KEY}.pub" \
  -i "$SSH_KEY" \
  -L "${PORT}:127.0.0.1:${PORT}" \
  "root@colab-${SESSION}"
