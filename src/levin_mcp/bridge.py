"""Stdio-to-Streamable-HTTP bridge powered by mcp-proxy."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import NoReturn


PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)


class BridgeError(RuntimeError):
    """Raised when mcp-proxy cannot be located or invoked."""


def find_mcp_proxy() -> str:
    """Locate the ``mcp-proxy`` executable.

    Prefers the sibling executable inside the current Python environment (e.g.
    the ``uv tool`` venv), falling back to ``PATH``.
    """
    sibling = Path(sys.executable).parent / "mcp-proxy"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)

    found = shutil.which("mcp-proxy")
    if found:
        return found

    raise BridgeError(
        "Could not find 'mcp-proxy' executable. Install it with: uv tool install 'mcp-proxy>=0.15.3'"
    )


def build_proxy_argv(
    url: str,
    *,
    token: str | None = None,
    no_verify_ssl: bool = False,
    proxy_bin: str = "mcp-proxy",
) -> list[str]:
    """Build argv for ``mcp-proxy`` in Streamable HTTP client mode."""
    argv: list[str] = [proxy_bin, "--transport", "streamablehttp"]
    if token:
        argv.extend(["-H", "Authorization", f"Bearer {token}"])
    if no_verify_ssl:
        argv.append("--no-verify-ssl")
    argv.append(url)
    return argv


def clean_proxy_env(
    env: dict[str, str],
    *,
    trust_env: bool = False,
) -> dict[str, str]:
    """Return a copy of ``env`` with proxy variables stripped unless ``trust_env`` is True.

    ``mcp-proxy`` uses ``httpx``, which eagerly initializes proxy transports from
    ``ALL_PROXY``/``HTTP_PROXY`` (crashing if ``ALL_PROXY=socks5://...`` without
    ``socksio`` or routing LAN servers through a local proxy).
    """
    cleaned = dict(env)
    if not trust_env:
        for key in PROXY_ENV_VARS:
            cleaned.pop(key, None)
    return cleaned


def exec_bridge(
    url: str,
    *,
    token: str | None = None,
    no_verify_ssl: bool = False,
    trust_env: bool | None = None,
) -> NoReturn:
    """Replace the current process with ``mcp-proxy`` bridging stdio <-> HTTP."""
    proxy_bin = find_mcp_proxy()
    argv = build_proxy_argv(
        url,
        token=token,
        no_verify_ssl=no_verify_ssl,
        proxy_bin=proxy_bin,
    )
    if trust_env is None:
        trust_env = os.environ.get("LEVIN_MCP_TRUST_ENV", "").strip().lower() in {"1", "true", "yes", "on"}
    if not trust_env:
        for key in PROXY_ENV_VARS:
            os.environ.pop(key, None)
    os.execvp(proxy_bin, argv)
