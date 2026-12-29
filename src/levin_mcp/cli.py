"""Command-line interface for levin-mcp."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import __version__
from .artifacts import (
    ArtifactError,
    ArtifactServerConfig,
    DEFAULT_ARTIFACT_BIND,
    DEFAULT_MAX_LIST_ENTRIES,
    FetchResult,
    HttpArtifactClient,
    RemoteFileEntry,
    StatusInfo,
    create_artifact_server,
    extract_status_info,
    fetch_via_ssh,
    format_status_report,
    has_glob,
    parse_allowed_roots,
    push_via_ssh,
    safe_local_relpath,
    status_via_ssh,
)
from .autodl import (
    AutoDLClient,
    AutoDLDeployConfig,
    AutoDLError,
    DEFAULT_AUTODL_API_BASE,
    DEFAULT_AUTODL_ENV_ROOT,
    DEFAULT_AUTODL_HF_ENDPOINT,
    DEFAULT_AUTODL_MODEL_CACHE_ROOT,
    DEFAULT_AUTODL_PYPI_INDEX,
    DEFAULT_AUTODL_SSH_USER,
    DEFAULT_AUTODL_TOKEN_ENV,
    DEFAULT_AUTODL_WORKSPACE_DIR,
    deploy_to_autodl,
    resolve_autodl_token,
    run_autodl_tunnel,
    show_balance_and_status,
    show_reference_specs,
)
from .bridge import BridgeError, exec_bridge
from .colab import (
    ColabDeployConfig,
    ColabError,
    DEFAULT_COLAB_GPU,
    DEFAULT_COLAB_PLUGIN,
    DEFAULT_COLAB_SESSION,
    DEFAULT_COLAB_SSH_KEY,
    DEFAULT_COLAB_WORKSPACE_DIR,
    deploy_to_colab,
    run_tunnel,
    show_status,
    stop_session,
    upload_models_to_colab,
)
from .config import (
    ArtifactCLIOverrides,
    CLIOverrides,
    ConfigError,
    DEFAULT_ARTIFACT_PORT,
    DEFAULT_HOST,
    DEFAULT_SCHEME,
    DEFAULT_TIMEOUT,
    ResolvedTarget,
    all_plugin_specs,
    format_default_config,
    load_config_file,
    redact_toml_secrets,
    resolve_artifact_target,
    resolve_config_path,
    resolve_target,
)
from .plugins import PLUGIN_BY_NAME, UnknownPluginError
from .rpc import MCPError, MCPHttpClient, extract_tool_payload

SUBCOMMANDS = {"serve", "list", "check", "tools", "call", "pull", "push", "status", "serve-artifacts", "snippet", "config", "colab", "autodl"}
DEFAULT_STATUS_TOOL = "predict_structure_status"
DEFAULT_JOB_ID_KEY = "job_id"


@dataclass
class CheckResult:
    """Structured diagnostic outcome for one plugin."""

    plugin: str
    url: str
    passed: bool
    tool_count: int = 0
    version: str | None = None
    health_ok: bool | None = None
    preflight_ok: bool | None = None
    runtime_ready: bool | None = None
    ready: bool | None = None
    model_ready: bool | None = None
    model_readiness_ok: bool | None = None
    latency_ms: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plugin": self.plugin,
            "url": self.url,
            "passed": self.passed,
            "tool_count": self.tool_count,
            "version": self.version,
            "health_ok": self.health_ok,
            "preflight_ok": self.preflight_ok,
            "runtime_ready": self.runtime_ready,
            "ready": self.ready,
            "model_ready": self.model_ready,
            "model_readiness_ok": self.model_readiness_ok,
            "latency_ms": self.latency_ms,
            "errors": self.errors or [],
        }


def normalize_argv(
    argv: Sequence[str],
    *,
    known_plugins: set[str] | None = None,
) -> list[str]:
    """Support shorthand ``levin-mcp <plugin> [flags]`` by dispatching to ``serve``."""
    args = list(argv)
    if not args:
        return args
    first = args[0]
    if first.startswith("-") or first in SUBCOMMANDS:
        return args
    plugins = known_plugins if known_plugins is not None else set(PLUGIN_BY_NAME)
    if first in plugins:
        return ["serve", *args]
    return args


def _add_connection_args(parser: argparse.ArgumentParser, *, include_port_url: bool = True, include_timeout: bool = True) -> None:
    parser.add_argument("--host", help="Remote server hostname or IP")
    if include_port_url:
        parser.add_argument("--port", type=int, help="Override plugin TCP port")
        parser.add_argument("--url", help="Full Streamable HTTP endpoint URL (overrides host/port/path)")
    token_group = parser.add_mutually_exclusive_group()
    token_group.add_argument("--token", help="Bearer auth token (prefer --token-env or LEVIN_MCP_TOKEN)")
    token_group.add_argument("--token-env", help="Environment variable holding the Bearer auth token")
    parser.add_argument(
        "--no-verify-ssl",
        action="store_true",
        default=None,
        help="Disable TLS certificate verification",
    )
    if include_timeout:
        parser.add_argument("--timeout", type=float, help="HTTP request timeout in seconds")
    parser.add_argument("--config", dest="config_path", help="Path to config.toml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="levin-mcp",
        description=(
            "CLI client and stdio bridge for remote Levin Harness MCP plugin servers.\n"
            "Shorthand: 'levin-mcp <plugin> [flags]' is equivalent to 'levin-mcp serve <plugin> [flags]'."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="<command|plugin>")

    # serve
    p_serve_mcp = subparsers.add_parser(
        "serve",
        help="Bridge a remote Levin MCP plugin over Streamable HTTP to local stdio via mcp-proxy",
    )
    p_serve_mcp.add_argument("plugin", help="Plugin ID (e.g. proteinmpnn, alphafold3)")
    _add_connection_args(p_serve_mcp, include_port_url=True, include_timeout=False)

    # list
    p_list = subparsers.add_parser("list", help="List Levin plugins, ports, entry paths, and resolved URLs")
    p_list.add_argument("--host", help="Remote server hostname or IP")
    p_list.add_argument("--config", dest="config_path", help="Path to config.toml")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    # check
    p_check = subparsers.add_parser(
        "check",
        help="Verify initialize, tools/list, health, preflight (and model_readiness) on remote plugins",
    )
    p_check.add_argument("plugins", nargs="*", help="Plugin IDs to check (default: all built-in plugins)")
    _add_connection_args(p_check, include_port_url=True, include_timeout=True)
    p_check.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")

    # tools
    p_tools = subparsers.add_parser("tools", help="List tools exposed by a remote plugin")
    p_tools.add_argument("plugin", help="Plugin ID")
    _add_connection_args(p_tools, include_port_url=True, include_timeout=True)
    p_tools.add_argument("--json", action="store_true", dest="as_json", help="Output raw tools JSON")

    # call
    p_call = subparsers.add_parser("call", help="Invoke a single MCP tool on a remote plugin")
    p_call.add_argument("plugin", help="Plugin ID")
    p_call.add_argument("tool", help="Tool name (e.g. health, preflight, design_sequences)")
    args_group = p_call.add_mutually_exclusive_group()
    args_group.add_argument("--args", dest="args_json", help="Tool arguments as a JSON object string")
    args_group.add_argument("--args-file", help="Path to a JSON file containing tool arguments")
    _add_connection_args(p_call, include_port_url=True, include_timeout=True)
    p_call.add_argument("--raw", action="store_true", help="Print the full raw MCP tools/call result object")

    # pull
    p_pull = subparsers.add_parser(
        "pull",
        help="Download remote files, directories, globs, or output_dir artifacts via SSH or HTTP",
        description=(
            "Pull artifacts from a remote Levin server.\n\n"
            "Examples:\n"
            "  levin-mcp pull /srv/levin/outputs/job-123 -o ./job-123\n"
            "  levin-mcp pull '/srv/levin/outputs/*.cif' '/srv/levin/outputs/*.json' -o ./out\n"
            "  levin-mcp pull '/srv/levin/outputs/job-*' --exclude '*.log' -o ./jobs\n"
            "  levin-mcp pull alphafold3 job-123 -o ./job-123\n"
            "  levin-mcp pull alphafold3 job-123 --file model.cif --file summary_confidence.json -o ./out\n"
            "  levin-mcp call alphafold3 predict_structure_status --args '{\"job_id\":\"job-123\"}' | levin-mcp pull --from-json - -o ./out"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_pull.add_argument(
        "targets",
        nargs="*",
        metavar="path|plugin job_id",
        help="One or more remote paths/globs (or directories), OR '<plugin> <job_id>'",
    )
    p_pull.add_argument(
        "--remote-path",
        "--path",
        action="append",
        dest="remote_paths",
        help="Explicit remote path or glob to pull (repeatable)",
    )
    p_pull.add_argument("--plugin", help="Plugin ID to query for output_dir via MCP status tool")
    p_pull.add_argument(
        "--status-tool",
        default=DEFAULT_STATUS_TOOL,
        help=f"MCP tool name used to resolve output_dir (default: {DEFAULT_STATUS_TOOL})",
    )
    p_pull.add_argument("--job-id", help="Job ID passed to the status tool")
    p_pull.add_argument(
        "--job-id-key",
        default=DEFAULT_JOB_ID_KEY,
        help=f"Argument key for --job-id (default: {DEFAULT_JOB_ID_KEY})",
    )
    pull_args_group = p_pull.add_mutually_exclusive_group()
    pull_args_group.add_argument("--args", dest="args_json", help="Status tool arguments as JSON object string")
    pull_args_group.add_argument("--args-file", help="Path to JSON file containing status tool arguments")
    pull_args_group.add_argument(
        "--from-json",
        dest="from_json",
        help="Resolve output_dir from a status JSON file (or '-' for stdin)",
    )
    p_pull.add_argument(
        "--file",
        action="append",
        dest="subfiles",
        help="Pull specific relative file(s) or glob(s) inside output_dir (repeatable)",
    )
    p_pull.add_argument("-o", "--output", help="Local output directory or file path")
    p_pull.add_argument(
        "--via",
        choices=("auto", "ssh", "http"),
        help="Transport: auto (HTTP if artifact_url configured, else SSH), ssh, or http",
    )
    p_pull.add_argument("--include", action="append", help="Include glob pattern (repeatable)")
    p_pull.add_argument("--exclude", action="append", help="Exclude glob pattern (repeatable)")
    p_pull.add_argument("--list", action="store_true", dest="list_only", help="List remote files without downloading")
    p_pull.add_argument("--dry-run", action="store_true", help="Show resolved paths/command without downloading")
    p_pull.add_argument("--print-path", action="store_true", help="Print only the resolved remote output_dir and exit")
    p_pull.add_argument("--no-archive", action="store_true", help="Download files individually instead of tar.gz (HTTP)")
    p_pull.add_argument("--single-file", action="store_true", help="Treat remote path as a single file (SSH)")
    p_pull.add_argument("--json", action="store_true", dest="as_json", help="Output JSON result")

    # HTTP artifact server overrides for pull
    p_pull.add_argument("--artifact-url", help="Base URL of remote HTTP artifact server (e.g. http://host:8220)")
    p_pull.add_argument("--artifact-port", type=int, help=f"Port of remote HTTP artifact server (default: {DEFAULT_ARTIFACT_PORT})")
    art_tok_group = p_pull.add_mutually_exclusive_group()
    art_tok_group.add_argument("--artifact-token", help="Bearer token for HTTP artifact server")
    art_tok_group.add_argument("--artifact-token-env", help="Env var holding Bearer token for HTTP artifact server")

    # SSH overrides for pull
    p_pull.add_argument("--ssh-host", help="SSH hostname/IP (defaults to --host)")
    p_pull.add_argument("--ssh-user", help="SSH username")
    p_pull.add_argument("--ssh-port", type=int, help="SSH port")
    p_pull.add_argument("--ssh-key", help="Path to SSH private key")
    p_pull.add_argument(
        "--ssh-tool",
        choices=("auto", "rsync", "scp"),
        help="SSH transfer tool (default: auto, prefers rsync)",
    )
    _add_connection_args(p_pull, include_port_url=True, include_timeout=True)

    # push
    p_push = subparsers.add_parser(
        "push",
        help="Upload a local file or directory to a remote Levin workspace via SSH or HTTP",
        description=(
            "Push input files to a remote Levin workspace.\n\n"
            "Examples:\n"
            "  levin-mcp push ./input.cif /srv/levin/workspaces/job-1/input.cif --host <host> --ssh-user <user>\n"
            "  levin-mcp push ./workspace /srv/levin/workspaces/job-1 --via http --artifact-url http://<host>:8220"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_push.add_argument("local_path", help="Local file or directory to upload")
    p_push.add_argument("remote_path", help="Remote destination file or directory path")
    p_push.add_argument(
        "--via",
        choices=("auto", "ssh", "http"),
        help="Transport: auto (HTTP if artifact_url configured, else SSH), ssh, or http",
    )
    p_push.add_argument("--include", action="append", help="Include glob pattern (repeatable)")
    p_push.add_argument("--exclude", action="append", help="Exclude glob pattern (repeatable)")
    p_push.add_argument("--dry-run", action="store_true", help="Show resolved paths/command without uploading")
    p_push.add_argument("--no-archive", action="store_true", help="Upload files individually instead of tar.gz (HTTP)")
    p_push.add_argument("--json", action="store_true", dest="as_json", help="Output JSON result")
    p_push.add_argument("--artifact-url", help="Base URL of remote HTTP artifact server (e.g. http://host:8220)")
    p_push.add_argument("--artifact-port", type=int, help=f"Port of remote HTTP artifact server (default: {DEFAULT_ARTIFACT_PORT})")
    push_art_tok = p_push.add_mutually_exclusive_group()
    push_art_tok.add_argument("--artifact-token", help="Bearer token for HTTP artifact server")
    push_art_tok.add_argument("--artifact-token-env", help="Env var holding Bearer token for HTTP artifact server")
    p_push.add_argument("--ssh-host", help="SSH hostname/IP (defaults to --host)")
    p_push.add_argument("--ssh-user", help="SSH username")
    p_push.add_argument("--ssh-port", type=int, help="SSH port")
    p_push.add_argument("--ssh-key", help="Path to SSH private key")
    p_push.add_argument(
        "--ssh-tool",
        choices=("auto", "rsync", "scp"),
        help="SSH transfer tool (default: auto, prefers rsync)",
    )
    _add_connection_args(p_push, include_port_url=False, include_timeout=True)

    # status
    p_status = subparsers.add_parser(
        "status",
        help="Inspect remote GPU VRAM/utilization, CPU, RAM, disk space, and running Levin jobs",
    )
    p_status.add_argument(
        "--via",
        choices=("auto", "ssh", "http"),
        help="Transport: auto (HTTP if artifact_url configured, else SSH), ssh, or http",
    )
    p_status.add_argument("--disk", action="append", dest="disks", help="Remote path(s) to check disk usage for (repeatable)")
    p_status.add_argument(
        "--job-dir",
        action="append",
        dest="job_dirs",
        help="Additional remote directory(ies) to scan for active job JSONs (SSH mode)",
    )
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    p_status.add_argument("--artifact-url", help="Base URL of remote HTTP artifact server (e.g. http://host:8220)")
    p_status.add_argument("--artifact-port", type=int, help=f"Port of remote HTTP artifact server (default: {DEFAULT_ARTIFACT_PORT})")
    st_art_tok = p_status.add_mutually_exclusive_group()
    st_art_tok.add_argument("--artifact-token", help="Bearer token for HTTP artifact server")
    st_art_tok.add_argument("--artifact-token-env", help="Env var holding Bearer token for HTTP artifact server")
    p_status.add_argument("--ssh-host", help="SSH hostname/IP (defaults to --host)")
    p_status.add_argument("--ssh-user", help="SSH username")
    p_status.add_argument("--ssh-port", type=int, help="SSH port")
    p_status.add_argument("--ssh-key", help="Path to SSH private key")
    _add_connection_args(p_status, include_port_url=False, include_timeout=True)

    # serve-artifacts
    p_serve = subparsers.add_parser(
        "serve-artifacts",
        help="Run the HTTP artifact & status server (read-only by default; Bearer auth + root allowlist)",
    )
    p_serve.add_argument("--bind", help=f"Listen address (default: env LEVIN_ARTIFACTS_BIND or {DEFAULT_ARTIFACT_BIND})")
    p_serve.add_argument("--port", type=int, help=f"Listen TCP port (default: env LEVIN_ARTIFACTS_PORT or {DEFAULT_ARTIFACT_PORT})")
    p_serve.add_argument(
        "--allow-root",
        action="append",
        dest="allow_roots",
        help="Allowed root directory to serve for reads (repeatable; or LEVIN_ARTIFACTS_ALLOW_ROOTS)",
    )
    p_serve.add_argument(
        "--allow-write",
        action="store_true",
        help="Enable PUT /v1/file and POST /v1/archive uploads (requires --upload-root)",
    )
    p_serve.add_argument(
        "--upload-root",
        action="append",
        dest="upload_roots",
        help="Allowed root directory for uploads when --allow-write is set (repeatable; or LEVIN_ARTIFACTS_UPLOAD_ROOTS)",
    )
    p_serve.add_argument(
        "--status-path",
        action="append",
        dest="status_paths",
        help="Path(s) included in /v1/status disk usage checks (repeatable; or LEVIN_ARTIFACTS_STATUS_PATHS)",
    )
    p_serve.add_argument(
        "--job-dir",
        action="append",
        dest="job_dirs",
        help="Directory(ies) scanned by /v1/status for active job JSONs (repeatable; or LEVIN_ARTIFACTS_JOB_DIRS)",
    )
    serve_tok_group = p_serve.add_mutually_exclusive_group()
    serve_tok_group.add_argument("--token", help="Bearer auth token (prefer --token-env or LEVIN_ARTIFACTS_AUTH_TOKEN)")
    serve_tok_group.add_argument("--token-env", help="Env var holding Bearer auth token")
    p_serve.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        help="Allowed Host header pattern, e.g. <server-ip>:* (repeatable; or LEVIN_ARTIFACTS_ALLOWED_HOSTS)",
    )
    p_serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow binding unauthenticated on non-loopback address (not recommended)",
    )
    p_serve.add_argument(
        "--max-list-entries",
        type=int,
        default=DEFAULT_MAX_LIST_ENTRIES,
        help=f"Maximum files returned per listing/archive (default: {DEFAULT_MAX_LIST_ENTRIES})",
    )
    p_serve.add_argument(
        "--max-archive-bytes",
        type=int,
        help="Optional maximum uncompressed byte size allowed for /v1/archive",
    )
    p_serve.add_argument(
        "--max-upload-bytes",
        type=int,
        help="Optional maximum byte size allowed per upload (or LEVIN_ARTIFACTS_MAX_UPLOAD_BYTES)",
    )

    # snippet
    p_snippet = subparsers.add_parser(
        "snippet",
        help="Generate MCP client config snippets (JSON for Claude/Cursor/Orca, TOML for Codex)",
    )
    p_snippet.add_argument("plugins", nargs="*", help="Plugin IDs (default: all built-in plugins)")
    p_snippet.add_argument("--host", help="Embed --host <host> in generated args")
    p_snippet.add_argument("--token-env", help="Embed --token-env <VAR> in generated args")
    p_snippet.add_argument("--no-verify-ssl", action="store_true", help="Embed --no-verify-ssl in generated args")
    p_snippet.add_argument(
        "--format",
        choices=("json", "toml"),
        default="json",
        help="Snippet format (default: json)",
    )
    p_snippet.add_argument(
        "--command",
        default="levin-mcp",
        dest="bin_command",
        help="Executable name or path to emit (default: levin-mcp)",
    )
    p_snippet.add_argument("--config", dest="config_path", help="Path to config.toml")

    # config
    p_cfg = subparsers.add_parser("config", help="Inspect or initialize ~/.config/levin-mcp/config.toml")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_cfg_path = cfg_sub.add_parser("path", help="Print resolved config file path")
    p_cfg_path.add_argument("--config", dest="config_path", help="Path to config.toml")

    p_cfg_show = cfg_sub.add_parser("show", help="Show config file contents and effective defaults (redacted)")
    p_cfg_show.add_argument("--config", dest="config_path", help="Path to config.toml")

    p_cfg_init = cfg_sub.add_parser("init", help="Create a starter config.toml")
    p_cfg_init.add_argument("--host", default=DEFAULT_HOST, help=f"Default host (default: {DEFAULT_HOST})")
    p_cfg_init.add_argument("--scheme", default=DEFAULT_SCHEME, choices=("http", "https"), help="URL scheme")
    p_cfg_init.add_argument("--token-env", help="Default Bearer token environment variable name")
    p_cfg_init.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Default timeout in seconds")
    p_cfg_init.add_argument("--force", action="store_true", help="Overwrite an existing config file")
    p_cfg_init.add_argument("--config", dest="config_path", help="Path to config.toml")

    # colab
    p_colab = subparsers.add_parser(
        "colab",
        help="Deploy and tunnel Levin MCP plugins on Google Colab via google-colab-cli",
    )
    colab_sub = p_colab.add_subparsers(dest="colab_action", metavar="<action>")

    p_colab_deploy = colab_sub.add_parser(
        "deploy",
        help="Provision a Colab session, install plugin runtime, start mcp-proxy, and download models",
    )
    p_colab_deploy.add_argument("plugin", nargs="?", default=DEFAULT_COLAB_PLUGIN, help=f"Plugin ID (default: {DEFAULT_COLAB_PLUGIN})")
    p_colab_deploy.add_argument("-s", "--session", default=DEFAULT_COLAB_SESSION, help=f"Colab session name (default: {DEFAULT_COLAB_SESSION})")
    p_colab_deploy.add_argument("-g", "--gpu", default=DEFAULT_COLAB_GPU, help=f"GPU variant: G4, A100, L4, T4 (default: {DEFAULT_COLAB_GPU})")
    p_colab_deploy.add_argument("-p", "--port", type=int, help="Override mcp-proxy TCP port")
    p_colab_deploy.add_argument("-i", "--identity", dest="ssh_key", default=DEFAULT_COLAB_SSH_KEY, help=f"SSH private key path (default: {DEFAULT_COLAB_SSH_KEY})")
    p_colab_deploy.add_argument("--release-archive", required=True, help="Path to plugin release tarball (.tar.gz)")
    p_colab_deploy.add_argument("--cache-key", default="", help="Override plugin runtime cacheKey (auto-detected from plugin.json)")
    p_colab_deploy.add_argument("--runtime-spec-hash", default="", help="Override plugin runtimeSpecHash (auto-derived from plugin.json)")
    p_colab_deploy.add_argument("--release-hash", default="", help="Override plugin release hash (auto-detected from tarball)")
    p_colab_deploy.add_argument("--plugin-version", default="", help="Override plugin version (auto-detected from plugin.json)")
    p_colab_deploy.add_argument("--workspace-dir", default=DEFAULT_COLAB_WORKSPACE_DIR, help=f"Remote workspace dir for download_models (default: {DEFAULT_COLAB_WORKSPACE_DIR})")
    p_colab_deploy.add_argument("--model-file", action="append", default=[], dest="model_files", help="Local model file to stream over SSH into plugin model cache (repeatable, e.g. af3.bin.zst)")
    p_colab_deploy.add_argument("--model-dir", default="", help="Local model directory to stream into plugin model cache via tar-over-SSH")
    p_colab_deploy.add_argument("--model-archive", default="", help="Local model tar archive to stream and extract into plugin model cache")
    p_colab_deploy.add_argument("--model-subdir", default="", help="Optional relative subdirectory inside plugin model cache")
    p_colab_deploy.add_argument("--no-create", action="store_true", help="Reuse an existing Colab session")
    p_colab_deploy.add_argument("--skip-models", action="store_true", help="Skip invoking download_models after startup")

    p_colab_upload = colab_sub.add_parser(
        "upload-models",
        help="Stream local model weights/files into a plugin's Colab model cache over SSH",
    )
    p_colab_upload.add_argument("plugin", help="Plugin ID (e.g. alphafold3, protenix-v2)")
    p_colab_upload.add_argument("-s", "--session", default=DEFAULT_COLAB_SESSION, help=f"Colab session name (default: {DEFAULT_COLAB_SESSION})")
    p_colab_upload.add_argument("-i", "--identity", dest="ssh_key", default=DEFAULT_COLAB_SSH_KEY, help=f"SSH private key path (default: {DEFAULT_COLAB_SSH_KEY})")
    p_colab_upload.add_argument("--model-file", action="append", default=[], dest="model_files", help="Local model file to upload (repeatable)")
    p_colab_upload.add_argument("--model-dir", default="", help="Local model directory to stream via tar-over-SSH")
    p_colab_upload.add_argument("--model-archive", default="", help="Local model tar archive to stream and extract")
    p_colab_upload.add_argument("--model-subdir", default="", help="Optional relative subdirectory inside plugin model cache")

    p_colab_tunnel = colab_sub.add_parser(
        "tunnel",
        help="Open a single SSH port-forward tunnel to a running Colab session",
    )
    p_colab_tunnel.add_argument("-s", "--session", default=DEFAULT_COLAB_SESSION, help=f"Colab session name (default: {DEFAULT_COLAB_SESSION})")
    p_colab_tunnel.add_argument("-p", "--port", type=int, default=8203, help="Local and remote mcp-proxy port (default: 8203)")
    p_colab_tunnel.add_argument("-i", "--identity", dest="ssh_key", default=DEFAULT_COLAB_SSH_KEY, help=f"SSH private key path (default: {DEFAULT_COLAB_SSH_KEY})")

    colab_sub.add_parser("status", help="Show active Colab sessions and compute-unit usage")

    p_colab_stop = colab_sub.add_parser("stop", help="Stop a Colab session to end billing")
    p_colab_stop.add_argument("-s", "--session", default=DEFAULT_COLAB_SESSION, help=f"Colab session name (default: {DEFAULT_COLAB_SESSION})")
    p_colab_stop.add_argument("--all", action="store_true", dest="stop_all", help="Stop all active Colab sessions")

    # autodl
    p_autodl = subparsers.add_parser(
        "autodl",
        help="Manage AutoDL Pro instances via OpenAPI and deploy plugins over native SSH",
    )
    autodl_sub = p_autodl.add_subparsers(dest="autodl_action", metavar="<action>")

    def _add_autodl_api_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--token-env", default=DEFAULT_AUTODL_TOKEN_ENV, help=f"Env var holding AutoDL developer token (default: {DEFAULT_AUTODL_TOKEN_ENV})")
        sp.add_argument("--api-base", default=DEFAULT_AUTODL_API_BASE, help=f"AutoDL OpenAPI base URL (default: {DEFAULT_AUTODL_API_BASE})")

    p_ad_status = autodl_sub.add_parser("status", help="Show AutoDL balance and Pro instances")
    _add_autodl_api_flags(p_ad_status)
    p_ad_status.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ad_list = autodl_sub.add_parser("list", help="List AutoDL Pro instances")
    _add_autodl_api_flags(p_ad_list)
    p_ad_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ad_images = autodl_sub.add_parser("images", help="List private AutoDL images")
    _add_autodl_api_flags(p_ad_images)
    p_ad_images.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ad_specs = autodl_sub.add_parser("specs", help="Show built-in reference GPU specs and public base images")
    p_ad_specs.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ad_create = autodl_sub.add_parser("create", help="Create a new AutoDL Pro instance")
    _add_autodl_api_flags(p_ad_create)
    p_ad_create.add_argument("--gpu-spec", required=True, help="AutoDL gpu_spec_uuid (e.g. pro6000-p)")
    p_ad_img_group = p_ad_create.add_mutually_exclusive_group(required=True)
    p_ad_img_group.add_argument("--image", dest="image_uuid", default="", help="AutoDL image_uuid (e.g. base-image-ec1e9vdbd3)")
    p_ad_img_group.add_argument("--app", dest="app_uuid", default="", help="AutoDL.art application_uuid (for app instances)")
    p_ad_create.add_argument("--cuda-from", type=int, default=128, help="Minimum host CUDA version for --image (e.g. 128 for CUDA >= 12.8, default: 128)")
    p_ad_create.add_argument("--app-version", default="latest", help="Application version for --app (default: latest)")
    p_ad_create.add_argument("--gpu-amount", type=int, default=1, help="Number of GPUs (1-4, default: 1)")
    p_ad_create.add_argument("--expand-disk", type=int, default=0, help="Expand system disk by GB (0-500, default: 0)")
    p_ad_create.add_argument("--dc", action="append", default=[], dest="data_centers", help="Preferred data center (repeatable, e.g. westDC3)")
    p_ad_create.add_argument("--name", default="", help="Optional instance name")
    p_ad_create.add_argument("--start-command", default="", help="Optional startup command")

    p_ad_start = autodl_sub.add_parser("start", help="Power on an AutoDL Pro instance")
    _add_autodl_api_flags(p_ad_start)
    p_ad_start.add_argument("instance_uuid", help="AutoDL Pro instance UUID")
    p_ad_start.add_argument("--payload", default="gpu", help="Power-on mode (default: gpu)")
    p_ad_start.add_argument("--start-command", default="", help="Optional startup command override")

    p_ad_stop = autodl_sub.add_parser("stop", help="Power off an AutoDL Pro instance")
    _add_autodl_api_flags(p_ad_stop)
    p_ad_stop.add_argument("instance_uuid", help="AutoDL Pro instance UUID")

    p_ad_rel = autodl_sub.add_parser("release", help="Release an AutoDL Pro instance (must be stopped first)")
    _add_autodl_api_flags(p_ad_rel)
    p_ad_rel.add_argument("instance_uuid", help="AutoDL Pro instance UUID")
    p_ad_rel.add_argument("--stop-first", action="store_true", help="Call power_off before releasing")

    p_ad_ssh = autodl_sub.add_parser("ssh-info", help="Fetch SSH connection info for an AutoDL Pro instance")
    _add_autodl_api_flags(p_ad_ssh)
    p_ad_ssh.add_argument("instance_uuid", help="AutoDL Pro instance UUID")
    p_ad_ssh.add_argument("--show-password", action="store_true", help="Include root_password in output")
    p_ad_ssh.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ad_deploy = autodl_sub.add_parser(
        "deploy",
        help="Deploy a Levin MCP plugin onto an AutoDL container (defaults to /root/autodl-tmp)",
    )
    _add_autodl_api_flags(p_ad_deploy)
    p_ad_deploy.add_argument("plugin", help="Plugin ID (e.g. protenix-v2, alphafold3)")
    p_ad_deploy.add_argument("--instance", dest="instance_uuid", default="", help="AutoDL Pro instance UUID (auto-resolves SSH)")
    p_ad_deploy.add_argument("--ssh-host", default="", help="Explicit SSH host (bypasses OpenAPI lookup)")
    p_ad_deploy.add_argument("--ssh-port", type=int, help="Explicit SSH port")
    p_ad_deploy.add_argument("--ssh-user", default=DEFAULT_AUTODL_SSH_USER, help=f"SSH user (default: {DEFAULT_AUTODL_SSH_USER})")
    p_ad_deploy.add_argument("-i", "--identity", dest="ssh_key", default="", help="SSH private key path")
    p_ad_deploy.add_argument("-p", "--port", type=int, help="Override mcp-proxy TCP port")
    p_ad_deploy.add_argument("--release-archive", required=True, help="Path to plugin release tarball (.tar.gz)")
    p_ad_deploy.add_argument("--env-root", default=DEFAULT_AUTODL_ENV_ROOT, help=f"Remote plugin venv root (default: {DEFAULT_AUTODL_ENV_ROOT})")
    p_ad_deploy.add_argument("--model-cache-root", default=DEFAULT_AUTODL_MODEL_CACHE_ROOT, help=f"Remote model cache root (default: {DEFAULT_AUTODL_MODEL_CACHE_ROOT})")
    p_ad_deploy.add_argument("--workspace-dir", default=DEFAULT_AUTODL_WORKSPACE_DIR, help=f"Remote workspace dir (default: {DEFAULT_AUTODL_WORKSPACE_DIR})")
    p_ad_deploy.add_argument("--cache-key", default="", help="Override plugin runtime cacheKey")
    p_ad_deploy.add_argument("--runtime-spec-hash", default="", help="Override plugin runtimeSpecHash")
    p_ad_deploy.add_argument("--release-hash", default="", help="Override plugin release hash")
    p_ad_deploy.add_argument("--plugin-version", default="", help="Override plugin version")
    p_ad_deploy.add_argument("--model-file", action="append", default=[], dest="model_files", help="Local model file to stream over SSH (repeatable)")
    p_ad_deploy.add_argument("--model-dir", default="", help="Local model directory to stream via tar-over-SSH")
    p_ad_deploy.add_argument("--model-archive", default="", help="Local model archive to stream and extract")
    p_ad_deploy.add_argument("--model-subdir", default="", help="Optional relative subdirectory inside model cache")
    p_ad_deploy.add_argument("--pypi-index", default=DEFAULT_AUTODL_PYPI_INDEX, help=f"PyPI index URL for uv/pip (default: {DEFAULT_AUTODL_PYPI_INDEX})")
    p_ad_deploy.add_argument("--hf-endpoint", default=DEFAULT_AUTODL_HF_ENDPOINT, help=f"HuggingFace mirror endpoint (default: {DEFAULT_AUTODL_HF_ENDPOINT})")
    p_ad_deploy.add_argument("--system-site-packages", action="store_true", help="Create venv with --system-site-packages to reuse base image torch/CUDA wheels")
    p_ad_deploy.add_argument("--skip-models", action="store_true", help="Skip invoking download_models after startup")

    p_ad_tun = autodl_sub.add_parser("tunnel", help="Open a native SSH port-forward tunnel (supports multiple -p)")
    _add_autodl_api_flags(p_ad_tun)
    p_ad_tun.add_argument("--instance", dest="instance_uuid", default="", help="AutoDL Pro instance UUID")
    p_ad_tun.add_argument("--ssh-host", default="", help="Explicit SSH host")
    p_ad_tun.add_argument("--ssh-port", type=int, help="Explicit SSH port")
    p_ad_tun.add_argument("--ssh-user", default=DEFAULT_AUTODL_SSH_USER, help=f"SSH user (default: {DEFAULT_AUTODL_SSH_USER})")
    p_ad_tun.add_argument("-i", "--identity", dest="ssh_key", default="", help="SSH private key path")
    p_ad_tun.add_argument("-p", "--port", action="append", type=int, dest="ports", help="Port to forward (repeatable, default: 8203)")

    return parser


def _overrides_from_ns(ns: argparse.Namespace) -> CLIOverrides:
    return CLIOverrides(
        host=getattr(ns, "host", None),
        port=getattr(ns, "port", None),
        url=getattr(ns, "url", None),
        token=getattr(ns, "token", None),
        token_env=getattr(ns, "token_env", None),
        no_verify_ssl=getattr(ns, "no_verify_ssl", None),
        timeout=getattr(ns, "timeout", None),
        config_path=getattr(ns, "config_path", None),
    )


def evaluate_plugin_check(
    target: ResolvedTarget,
    *,
    init_result: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]],
    health_result: Mapping[str, Any] | None,
    preflight_result: Mapping[str, Any] | None,
    model_readiness_result: Mapping[str, Any] | None = None,
    latency_ms: int = 0,
) -> CheckResult:
    """Evaluate health/preflight/model_readiness payloads into a CheckResult."""
    errors: list[str] = []
    server_info = init_result.get("serverInfo") if isinstance(init_result, Mapping) else None
    version = str(server_info.get("version")) if isinstance(server_info, Mapping) and server_info.get("version") else None
    tool_names = {str(t.get("name")) for t in tools if isinstance(t, Mapping) and t.get("name")}

    health_ok: bool | None = None
    if health_result is None:
        if "health" in tool_names:
            errors.append("health tool was not executed")
        else:
            errors.append("missing 'health' tool")
    else:
        payload, is_err = extract_tool_payload(health_result)
        if is_err:
            health_ok = False
            errors.append(f"health returned isError=true: {payload}")
        elif isinstance(payload, Mapping):
            health_ok = payload.get("ok") is True
            if not health_ok:
                errors.append(f"health ok={payload.get('ok')!r}")
            if not version and payload.get("plugin_version"):
                version = str(payload["plugin_version"])
        else:
            health_ok = False
            errors.append(f"health returned non-object payload: {payload!r}")

    preflight_ok: bool | None = None
    runtime_ready: bool | None = None
    ready: bool | None = None
    model_ready: bool | None = None
    if preflight_result is None:
        if "preflight" in tool_names:
            errors.append("preflight tool was not executed")
        else:
            errors.append("missing 'preflight' tool")
    else:
        payload, is_err = extract_tool_payload(preflight_result)
        if is_err:
            preflight_ok = False
            errors.append(f"preflight returned isError=true: {payload}")
        elif isinstance(payload, Mapping):
            preflight_ok = payload.get("ok") is True
            if not preflight_ok:
                errors.append(f"preflight ok={payload.get('ok')!r}")
            if "runtime_ready" in payload:
                runtime_ready = payload.get("runtime_ready") is True
                if not runtime_ready:
                    errors.append(f"preflight runtime_ready={payload.get('runtime_ready')!r}")
            else:
                runtime_ready = False
                errors.append("preflight missing 'runtime_ready' field")
            if "ready" in payload:
                ready = payload.get("ready") is True
                if not ready:
                    errors.append(f"preflight ready={payload.get('ready')!r}")
            if "model_ready" in payload:
                model_ready = payload.get("model_ready") is True
                if not model_ready:
                    errors.append(f"preflight model_ready={payload.get('model_ready')!r}")
        else:
            preflight_ok = False
            errors.append(f"preflight returned non-object payload: {payload!r}")

    model_readiness_ok: bool | None = None
    if model_readiness_result is not None:
        payload, is_err = extract_tool_payload(model_readiness_result)
        if is_err:
            model_readiness_ok = False
            errors.append(f"model_readiness returned isError=true: {payload}")
        elif isinstance(payload, Mapping):
            mr_ok = payload.get("ok") is True
            mr_ready = payload.get("ready") is True if "ready" in payload else True
            model_readiness_ok = mr_ok and mr_ready
            if not mr_ok:
                errors.append(f"model_readiness ok={payload.get('ok')!r}")
            if "ready" in payload and not mr_ready:
                errors.append(f"model_readiness ready={payload.get('ready')!r}")
        else:
            model_readiness_ok = False
            errors.append(f"model_readiness returned non-object payload: {payload!r}")

    return CheckResult(
        plugin=target.plugin,
        url=target.url,
        passed=len(errors) == 0,
        tool_count=len(tools),
        version=version,
        health_ok=health_ok,
        preflight_ok=preflight_ok,
        runtime_ready=runtime_ready,
        ready=ready,
        model_ready=model_ready,
        model_readiness_ok=model_readiness_ok,
        latency_ms=latency_ms,
        errors=errors,
    )


def run_plugin_check(target: ResolvedTarget) -> CheckResult:
    """Execute live MCP checks against one resolved plugin target."""
    started = time.monotonic()
    try:
        with MCPHttpClient(
            target.url,
            token=target.token,
            timeout=target.timeout,
            no_verify_ssl=target.no_verify_ssl,
        ) as client:
            init_result = client.initialize()
            tools = client.list_tools()
            tool_names = {str(t.get("name")) for t in tools if t.get("name")}
            health_res = client.call_tool("health") if "health" in tool_names else None
            preflight_res = client.call_tool("preflight") if "preflight" in tool_names else None
            mr_res = client.call_tool("model_readiness") if "model_readiness" in tool_names else None
    except MCPError as exc:
        elapsed = int((time.monotonic() - started) * 1000)
        return CheckResult(
            plugin=target.plugin,
            url=target.url,
            passed=False,
            latency_ms=elapsed,
            errors=[str(exc)],
        )

    elapsed = int((time.monotonic() - started) * 1000)
    return evaluate_plugin_check(
        target,
        init_result=init_result,
        tools=tools,
        health_result=health_res,
        preflight_result=preflight_res,
        model_readiness_result=mr_res,
        latency_ms=elapsed,
    )


def _cmd_serve(ns: argparse.Namespace) -> int:
    target = resolve_target(ns.plugin, cli=_overrides_from_ns(ns))
    exec_bridge(
        target.url,
        token=target.token,
        no_verify_ssl=target.no_verify_ssl,
    )


def _cmd_list(ns: argparse.Namespace) -> int:
    overrides = _overrides_from_ns(ns)
    _, config_data, _ = load_config_file(overrides.config_path)
    specs = all_plugin_specs(config_data)
    rows: list[dict[str, Any]] = []
    for spec in specs:
        target = resolve_target(spec.name, cli=overrides, config_data=config_data)
        rows.append(
            {
                "plugin": spec.name,
                "port": target.port,
                "entry": target.entry,
                "gpu": target.gpu,
                "url": target.url,
                "description": target.description,
                "notes": target.notes,
            }
        )

    if ns.as_json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0

    header = f"{'PLUGIN':<17} {'PORT':<5} {'GPU':<4} {'ENTRY':<24} {'URL'}"
    print(header)
    print("-" * len(header))
    for row in rows:
        port_s = str(row["port"]) if row["port"] else "-"
        gpu_s = "yes" if row["gpu"] else "cpu"
        print(f"{row['plugin']:<17} {port_s:<5} {gpu_s:<4} {row['entry']:<24} {row['url']}")
    return 0


def _cmd_check(ns: argparse.Namespace) -> int:
    overrides = _overrides_from_ns(ns)
    _, config_data, _ = load_config_file(overrides.config_path)
    plugin_names = list(ns.plugins) if ns.plugins else [spec.name for spec in all_plugin_specs(config_data)]

    if (overrides.port is not None or overrides.url is not None) and len(plugin_names) != 1:
        raise ConfigError("--port and --url can only be used when checking a single plugin")

    results: list[CheckResult] = []
    for name in plugin_names:
        target = resolve_target(name, cli=overrides, config_data=config_data)
        results.append(run_plugin_check(target))

    all_passed = all(r.passed for r in results)

    if ns.as_json:
        report = {
            "ok": all_passed,
            "passed": sum(1 for r in results if r.passed),
            "total": len(results),
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if all_passed else 1

    header = f"{'PLUGIN':<17} {'STATUS':<6} {'VER':<8} {'TOOLS':<5} {'RUNTIME':<7} {'MODEL':<7} {'MS':<5} {'URL'}"
    print(header)
    print("-" * len(header))
    for r in results:
        status_s = "PASS" if r.passed else "FAIL"
        ver_s = r.version or "-"
        rt_s = _fmt_tri(r.runtime_ready)
        if r.model_readiness_ok is not None:
            model_s = _fmt_tri(r.model_ready is not False and r.model_readiness_ok)
        else:
            model_s = _fmt_tri(r.model_ready)
        print(
            f"{r.plugin:<17} {status_s:<6} {ver_s:<8} {r.tool_count:<5} {rt_s:<7} {model_s:<7} {r.latency_ms:<5} {r.url}"
        )
        if r.errors:
            for err in r.errors:
                print(f"  ! {err}")

    passed_count = sum(1 for r in results if r.passed)
    print(f"\nSummary: {passed_count}/{len(results)} passed")
    return 0 if all_passed else 1


def _fmt_tri(value: bool | None) -> str:
    if value is True:
        return "ready"
    if value is False:
        return "FAIL"
    return "n/a"


def _cmd_tools(ns: argparse.Namespace) -> int:
    target = resolve_target(ns.plugin, cli=_overrides_from_ns(ns))
    with MCPHttpClient(
        target.url,
        token=target.token,
        timeout=target.timeout,
        no_verify_ssl=target.no_verify_ssl,
    ) as client:
        client.initialize()
        tools = client.list_tools()

    if ns.as_json:
        print(json.dumps(tools, indent=2, ensure_ascii=False))
        return 0

    print(f"{target.plugin} ({target.url}) — {len(tools)} tools:")
    for tool in tools:
        name = str(tool.get("name", "<unnamed>"))
        desc = str(tool.get("description", "")).strip().splitlines()
        summary = desc[0] if desc else ""
        if summary:
            print(f"  - {name}: {summary}")
        else:
            print(f"  - {name}")
    return 0


def _load_tool_args(ns: argparse.Namespace) -> dict[str, Any]:
    if ns.args_json is not None:
        raw = ns.args_json
        source = "--args"
    elif ns.args_file is not None:
        try:
            raw = Path(ns.args_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Failed to read --args-file {ns.args_file}: {exc}") from exc
        source = f"--args-file {ns.args_file}"
    else:
        return {}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {source}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"Tool arguments in {source} must be a JSON object")
    return parsed


def _cmd_call(ns: argparse.Namespace) -> int:
    arguments = _load_tool_args(ns)
    target = resolve_target(ns.plugin, cli=_overrides_from_ns(ns))
    with MCPHttpClient(
        target.url,
        token=target.token,
        timeout=target.timeout,
        no_verify_ssl=target.no_verify_ssl,
    ) as client:
        client.initialize()
        result = client.call_tool(ns.tool, arguments)

    if ns.raw:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 1 if result.get("isError") else 0

    payload, is_err = extract_tool_payload(result)
    if isinstance(payload, (dict, list)):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(payload)
    return 1 if is_err else 0


def build_snippet_entries(
    plugin_names: Sequence[str],
    *,
    command: str = "levin-mcp",
    host: str | None = None,
    token_env: str | None = None,
    no_verify_ssl: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build MCP client server entries using ``levin-mcp serve <plugin>``."""
    servers: dict[str, dict[str, Any]] = {}
    for plugin in plugin_names:
        args = ["serve", plugin]
        if host:
            args.extend(["--host", host])
        if token_env:
            args.extend(["--token-env", token_env])
        if no_verify_ssl:
            args.append("--no-verify-ssl")
        servers[f"levin-{plugin}"] = {
            "command": command,
            "args": args,
        }
    return servers


def render_snippet_toml(servers: Mapping[str, Mapping[str, Any]]) -> str:
    """Render Codex-style ``[mcp_servers.<name>]`` TOML snippet."""
    blocks: list[str] = []
    for name, spec in servers.items():
        cmd = json.dumps(spec["command"])
        args_list = ", ".join(json.dumps(item) for item in spec["args"])
        blocks.append(f'[mcp_servers."{name}"]\ncommand = {cmd}\nargs = [{args_list}]')
    return "\n\n".join(blocks)


def _cmd_snippet(ns: argparse.Namespace) -> int:
    _, config_data, _ = load_config_file(ns.config_path)
    specs = all_plugin_specs(config_data)
    valid_names = {spec.name for spec in specs}
    plugin_names = list(ns.plugins) if ns.plugins else [spec.name for spec in specs]
    for name in plugin_names:
        if name not in valid_names:
            raise UnknownPluginError(name, available=[spec.name for spec in specs])

    servers = build_snippet_entries(
        plugin_names,
        command=ns.bin_command,
        host=ns.host,
        token_env=ns.token_env,
        no_verify_ssl=bool(ns.no_verify_ssl),
    )

    if ns.format == "toml":
        print(render_snippet_toml(servers))
    else:
        print(json.dumps({"mcpServers": servers}, indent=2, ensure_ascii=False))
    return 0


def _artifact_overrides_from_ns(ns: argparse.Namespace) -> ArtifactCLIOverrides:
    return ArtifactCLIOverrides(
        via=getattr(ns, "via", None),
        host=getattr(ns, "host", None),
        artifact_url=getattr(ns, "artifact_url", None),
        artifact_port=getattr(ns, "artifact_port", None),
        artifact_token=getattr(ns, "artifact_token", None),
        artifact_token_env=getattr(ns, "artifact_token_env", None),
        token=getattr(ns, "token", None),
        token_env=getattr(ns, "token_env", None),
        no_verify_ssl=getattr(ns, "no_verify_ssl", None),
        timeout=getattr(ns, "timeout", None),
        ssh_host=getattr(ns, "ssh_host", None),
        ssh_user=getattr(ns, "ssh_user", None),
        ssh_port=getattr(ns, "ssh_port", None),
        ssh_key=getattr(ns, "ssh_key", None),
        ssh_tool=getattr(ns, "ssh_tool", None),
        config_path=getattr(ns, "config_path", None),
    )


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def _load_status_json(source: str) -> Any:
    if source == "-":
        raw = sys.stdin.read()
        label = "stdin"
    else:
        try:
            raw = Path(source).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Failed to read --from-json {source}: {exc}") from exc
        label = f"--from-json {source}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON from {label}: {exc}") from exc
    if isinstance(parsed, Mapping) and ("structuredContent" in parsed or "content" in parsed):
        payload, is_err = extract_tool_payload(parsed)
        if is_err:
            raise ArtifactError(f"Status payload indicates error: {payload}")
        return payload
    return parsed


def _resolve_fetch_sources(
    ns: argparse.Namespace,
    *,
    known_plugins: set[str],
    config_data: Mapping[str, Any],
) -> tuple[list[str], str | None, StatusInfo | None]:
    """Return ``(remote_paths, plugin_name, status_info)`` for ``pull``."""
    plugin_name: str | None = ns.plugin
    job_id: str | None = ns.job_id
    explicit_remotes: list[str] = list(ns.remote_paths or ())
    targets: list[str] = list(ns.targets or ())

    if targets:
        if (
            len(targets) == 2
            and not plugin_name
            and not explicit_remotes
            and ns.from_json is None
            and targets[0] in known_plugins
            and not has_glob(targets[0])
            and "/" not in targets[0]
        ):
            if job_id:
                raise ConfigError("Cannot specify both --job-id and positional <job_id>")
            plugin_name = targets[0]
            job_id = targets[1]
        elif len(targets) == 1 and plugin_name:
            if job_id:
                raise ConfigError("Unexpected extra positional argument when --plugin and --job-id are set")
            job_id = targets[0]
        elif (
            len(targets) == 1
            and targets[0] in known_plugins
            and ns.from_json is None
            and not explicit_remotes
            and not has_glob(targets[0])
            and "/" not in targets[0]
        ):
            if not (ns.args_json or ns.args_file or job_id):
                raise ConfigError(
                    f"Plugin {targets[0]!r} requires a job ID or status args, e.g. "
                    f"'levin-mcp pull {targets[0]} <job_id>' or '--args ...'"
                )
            plugin_name = targets[0]
        else:
            explicit_remotes.extend(targets)

    if explicit_remotes and (plugin_name or ns.from_json or ns.args_json or ns.args_file):
        raise ConfigError("Specify either remote path(s) OR --plugin/--from-json, not both")

    if explicit_remotes:
        return explicit_remotes, None, None

    if ns.from_json is not None:
        if plugin_name:
            raise ConfigError("Cannot combine --from-json with --plugin")
        payload = _load_status_json(ns.from_json)
        info = extract_status_info(payload)
        return [info.output_dir], None, info

    if plugin_name:
        arguments = _load_tool_args(ns)
        if job_id is not None:
            arguments.setdefault(ns.job_id_key, job_id)
        target = resolve_target(plugin_name, cli=_overrides_from_ns(ns), config_data=config_data)
        with MCPHttpClient(
            target.url,
            token=target.token,
            timeout=target.timeout,
            no_verify_ssl=target.no_verify_ssl,
        ) as client:
            client.initialize()
            result = client.call_tool(ns.status_tool, arguments)
        payload, is_err = extract_tool_payload(result)
        if is_err:
            raise ArtifactError(f"{plugin_name}.{ns.status_tool} returned error: {payload}")
        info = extract_status_info(payload)
        return [info.output_dir], plugin_name, info

    raise ConfigError(
        "Missing artifact source. Pass remote path(s)/glob(s), '<plugin> <job_id>', '--plugin <plugin> --args ...', or '--from-json <file|->'."
    )


def _cmd_pull(ns: argparse.Namespace) -> int:
    _, config_data, _ = load_config_file(ns.config_path)
    known_plugins = {spec.name for spec in all_plugin_specs(config_data)}

    base_paths, plugin_name, status_info = _resolve_fetch_sources(
        ns, known_plugins=known_plugins, config_data=config_data
    )
    if status_info and status_info.is_incomplete_or_failed:
        print(
            f"warning: job status is {status_info.status!r}; artifacts may be incomplete",
            file=sys.stderr,
        )

    subfiles = list(ns.subfiles or ())
    if subfiles:
        remote_specs: list[tuple[str, bool]] = []
        for base in base_paths:
            for sf in subfiles:
                rel = safe_local_relpath(sf)
                joined = posixpath.join(base.rstrip("/"), rel.as_posix())
                remote_specs.append((joined, not has_glob(joined)))
    else:
        remote_specs = [(p, bool(ns.single_file) and not has_glob(p)) for p in base_paths]

    if ns.print_path:
        if ns.as_json:
            out: dict[str, Any] = {
                "ok": True,
                "remote_path": remote_specs[0][0] if len(remote_specs) == 1 else [r for r, _ in remote_specs],
            }
            if status_info:
                if status_info.status is not None:
                    out["status"] = status_info.status
                if status_info.job_id is not None:
                    out["job_id"] = status_info.job_id
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            for r_path, _ in remote_specs:
                print(r_path)
        return 0

    art_target = resolve_artifact_target(
        plugin_name=plugin_name,
        cli=_artifact_overrides_from_ns(ns),
        config_data=config_data,
    )
    output_path = Path(ns.output).expanduser() if ns.output else None
    is_multi = len(remote_specs) > 1
    if is_multi and output_path is None:
        output_path = Path(".")

    results: list[FetchResult] = []
    for r_path, is_single in remote_specs:
        if art_target.via == "http":
            client = HttpArtifactClient(
                art_target.artifact_url,
                token=art_target.artifact_token,
                timeout=art_target.timeout,
                no_verify_ssl=art_target.no_verify_ssl,
            )
            res = client.fetch(
                r_path,
                output=output_path,
                include=ns.include,
                exclude=ns.exclude,
                dry_run=bool(ns.dry_run),
                list_only=bool(ns.list_only),
                use_archive=not bool(ns.no_archive),
            )
        else:
            res = fetch_via_ssh(
                r_path,
                output=output_path,
                host=art_target.ssh_host,
                user=art_target.ssh_user,
                port=art_target.ssh_port,
                key=art_target.ssh_key,
                tool=art_target.ssh_tool,
                include=ns.include,
                exclude=ns.exclude,
                dry_run=bool(ns.dry_run),
                list_only=bool(ns.list_only),
                single_file=is_single and not is_multi,
            )
        results.append(res)

    if len(results) == 1:
        result = results[0]
    else:
        combined_files: list[RemoteFileEntry] = []
        combined_warnings: list[str] = []
        for r in results:
            combined_files.extend(r.files)
            combined_warnings.extend(r.warnings)
        commands = [shlex.join(r.command) for r in results if r.command]
        result = FetchResult(
            via=results[0].via,
            remote_path=", ".join(r.remote_path for r in results),
            local_path=None if ns.list_only else str(output_path),
            files=combined_files,
            total_bytes=sum(r.total_bytes for r in results),
            dry_run=bool(ns.dry_run),
            listed_only=bool(ns.list_only),
            command=commands if (ns.dry_run and commands) else None,
            warnings=combined_warnings,
        )

    if status_info:
        result = FetchResult(
            via=result.via,
            remote_path=result.remote_path,
            local_path=result.local_path,
            files=result.files,
            total_bytes=result.total_bytes,
            dry_run=result.dry_run,
            listed_only=result.listed_only,
            status=status_info.status,
            job_id=status_info.job_id,
            command=result.command,
            warnings=result.warnings,
        )

    if ns.as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0

    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    if result.status:
        meta = f"job={result.job_id} status={result.status}" if result.job_id else f"status={result.status}"
        print(f"Status: {meta}")

    if result.listed_only:
        print(f"Remote ({result.via}): {result.remote_path} — {len(result.files)} file(s), {_format_bytes(result.total_bytes)}")
        for entry in result.files:
            print(f"  {entry.path} ({_format_bytes(entry.size)})")
        return 0

    if result.dry_run:
        print(f"[dry-run] via={result.via} remote={result.remote_path} -> local={result.local_path}")
        if result.command:
            if len(results) > 1:
                for cmd in result.command:
                    print("Command:", cmd)
            else:
                print("Command:", " ".join(result.command))
        if result.files:
            print(f"Would pull {len(result.files)} file(s) ({_format_bytes(result.total_bytes)}):")
            for entry in result.files:
                print(f"  {entry.path} ({_format_bytes(entry.size)})")
        return 0

    print(
        f"Pulled {len(result.files)} file(s) ({_format_bytes(result.total_bytes)}) "
        f"via {result.via}: {result.remote_path} -> {result.local_path}"
    )
    return 0


def _cmd_push(ns: argparse.Namespace) -> int:
    _, config_data, _ = load_config_file(ns.config_path)
    art_target = resolve_artifact_target(
        cli=_artifact_overrides_from_ns(ns),
        config_data=config_data,
    )
    local_path = Path(ns.local_path).expanduser()
    if art_target.via == "http":
        client = HttpArtifactClient(
            art_target.artifact_url,
            token=art_target.artifact_token,
            timeout=art_target.timeout,
            no_verify_ssl=art_target.no_verify_ssl,
        )
        result = client.push(
            local_path,
            ns.remote_path,
            include=ns.include,
            exclude=ns.exclude,
            dry_run=bool(ns.dry_run),
            use_archive=not bool(ns.no_archive),
        )
    else:
        result = push_via_ssh(
            local_path,
            ns.remote_path,
            host=art_target.ssh_host,
            user=art_target.ssh_user,
            port=art_target.ssh_port,
            key=art_target.ssh_key,
            tool=art_target.ssh_tool,
            include=ns.include,
            exclude=ns.exclude,
            dry_run=bool(ns.dry_run),
        )

    if ns.as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0

    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    if result.dry_run:
        print(f"[dry-run] via={result.via} local={result.local_path} -> remote={result.remote_path}")
        if result.command:
            print("Command:", " ".join(result.command))
        if result.files:
            print(f"Would push {len(result.files)} file(s) ({_format_bytes(result.total_bytes)}):")
            for entry in result.files:
                print(f"  {entry.path} ({_format_bytes(entry.size)})")
        return 0

    print(
        f"Pushed {len(result.files)} file(s) ({_format_bytes(result.total_bytes)}) "
        f"via {result.via}: {result.local_path} -> {result.remote_path}"
    )
    return 0


def _cmd_status(ns: argparse.Namespace) -> int:
    _, config_data, _ = load_config_file(ns.config_path)
    art_target = resolve_artifact_target(
        cli=_artifact_overrides_from_ns(ns),
        config_data=config_data,
    )
    disks = list(ns.disks or ())
    job_dirs = list(ns.job_dirs or ())

    if art_target.via == "http":
        client = HttpArtifactClient(
            art_target.artifact_url,
            token=art_target.artifact_token,
            timeout=art_target.timeout,
            no_verify_ssl=art_target.no_verify_ssl,
        )
        report = client.status(disk_paths=disks)
        via_label = f"http:{art_target.artifact_url}"
    else:
        report = status_via_ssh(
            host=art_target.ssh_host,
            user=art_target.ssh_user,
            port=art_target.ssh_port,
            key=art_target.ssh_key,
            disk_paths=disks,
            job_dirs=job_dirs,
            timeout=art_target.timeout,
        )
        target_s = f"{art_target.ssh_user}@{art_target.ssh_host}" if art_target.ssh_user else art_target.ssh_host
        via_label = f"ssh:{target_s}"

    if ns.as_json:
        print(json.dumps({**report, "via": via_label}, indent=2, ensure_ascii=False))
        return 0

    print(format_status_report(report, via=via_label))
    return 0


def _cmd_serve_artifacts(ns: argparse.Namespace) -> int:
    bind = (ns.bind or os.environ.get("LEVIN_ARTIFACTS_BIND") or DEFAULT_ARTIFACT_BIND).strip()
    raw_port = ns.port if ns.port is not None else os.environ.get("LEVIN_ARTIFACTS_PORT", "").strip()
    if raw_port == "" or raw_port is None:
        port = DEFAULT_ARTIFACT_PORT
    else:
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ConfigError(f"Invalid artifact server port: {raw_port!r}") from exc
        if not (1 <= port <= 65535):
            raise ConfigError(f"Artifact server port must be between 1 and 65535, got {port}")

    raw_roots: list[str] = list(ns.allow_roots or [])
    env_roots = os.environ.get("LEVIN_ARTIFACTS_ALLOW_ROOTS", "").strip()
    if not raw_roots and env_roots:
        raw_roots.append(env_roots)
    allowed_roots = parse_allowed_roots(raw_roots)

    env_allow_write = os.environ.get("LEVIN_ARTIFACTS_ALLOW_WRITE", "").strip().lower() in {"1", "true", "yes", "on"}
    allow_write = bool(ns.allow_write or env_allow_write)

    raw_upload_roots: list[str] = list(ns.upload_roots or [])
    env_upload_roots = os.environ.get("LEVIN_ARTIFACTS_UPLOAD_ROOTS", "").strip()
    if not raw_upload_roots and env_upload_roots:
        raw_upload_roots.append(env_upload_roots)
    upload_roots = parse_allowed_roots(raw_upload_roots)

    raw_status_paths: list[str] = list(ns.status_paths or [])
    env_status_paths = os.environ.get("LEVIN_ARTIFACTS_STATUS_PATHS", "").strip()
    if not raw_status_paths and env_status_paths:
        raw_status_paths.append(env_status_paths)
    status_paths = parse_allowed_roots(raw_status_paths)

    raw_job_dirs: list[str] = list(ns.job_dirs or [])
    env_job_dirs = os.environ.get("LEVIN_ARTIFACTS_JOB_DIRS", "").strip()
    if not raw_job_dirs and env_job_dirs:
        raw_job_dirs.append(env_job_dirs)
    job_dirs = parse_allowed_roots(raw_job_dirs)

    max_upload_bytes = ns.max_upload_bytes
    if max_upload_bytes is None:
        env_max_up = os.environ.get("LEVIN_ARTIFACTS_MAX_UPLOAD_BYTES", "").strip()
        if env_max_up:
            try:
                max_upload_bytes = int(env_max_up)
            except ValueError as exc:
                raise ConfigError(f"Invalid LEVIN_ARTIFACTS_MAX_UPLOAD_BYTES: {env_max_up!r}") from exc

    auth_token: str | None = None
    if ns.token is not None:
        if not ns.token:
            raise ConfigError("--token must not be empty")
        auth_token = ns.token
    elif ns.token_env is not None:
        auth_token = os.environ.get(ns.token_env)
        if not auth_token:
            raise ConfigError(f"Environment variable {ns.token_env!r} specified by --token-env is not set or empty")
    else:
        auth_token = os.environ.get("LEVIN_ARTIFACTS_AUTH_TOKEN") or os.environ.get("MCP_PROXY_AUTH_TOKEN") or None

    allowed_hosts: list[str] = list(ns.allowed_hosts or [])
    env_hosts = os.environ.get("LEVIN_ARTIFACTS_ALLOWED_HOSTS", "").strip()
    if not allowed_hosts and env_hosts:
        allowed_hosts.extend(h.strip() for h in env_hosts.split(",") if h.strip())

    config = ArtifactServerConfig(
        allowed_roots=allowed_roots,
        bind=bind,
        port=port,
        auth_token=auth_token,
        allowed_hosts=tuple(allowed_hosts),
        allow_unauthenticated=bool(ns.allow_unauthenticated),
        allow_write=allow_write,
        upload_roots=upload_roots,
        max_list_entries=ns.max_list_entries,
        max_archive_bytes=ns.max_archive_bytes,
        max_upload_bytes=max_upload_bytes,
        status_paths=status_paths,
        job_dirs=job_dirs,
    )
    server = create_artifact_server(config)
    roots_str = ", ".join(str(r) for r in allowed_roots)
    auth_mode = "bearer" if auth_token else "NONE"
    write_mode = f"rw[{', '.join(str(r) for r in upload_roots)}]" if allow_write else "ro"
    print(
        f"Serving Levin artifacts & status on http://{bind}:{port} (auth={auth_mode}, mode={write_mode}, roots=[{roots_str}])",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_config(ns: argparse.Namespace) -> int:
    action = ns.config_action
    if action == "path":
        path, _ = resolve_config_path(ns.config_path)
        print(path)
        return 0

    if action == "show":
        path, data, exists = load_config_file(ns.config_path)
        sample = resolve_target("proteinmpnn", cli=CLIOverrides(config_path=ns.config_path), config_data=data)
        art = resolve_artifact_target(cli=ArtifactCLIOverrides(config_path=ns.config_path), config_data=data)
        print(f"Config path: {path} ({'exists' if exists else 'not created'})")
        print(f"Effective host: {sample.host}")
        print(f"Effective timeout: {sample.timeout}s")
        print(f"Effective no_verify_ssl: {sample.no_verify_ssl}")
        print(f"Effective token source: {sample.token_source or 'none'}")
        print(f"Effective fetch_via: {art.via} ({art.via_source})")
        print(f"Effective ssh target: {f'{art.ssh_user}@' if art.ssh_user else ''}{art.ssh_host}" + (f":{art.ssh_port}" if art.ssh_port else ""))
        print(f"Effective artifact_url: {art.artifact_url}")
        print(f"Effective artifact token source: {art.artifact_token_source or 'none'}")
        if exists:
            print("\n--- config.toml ---")
            print(redact_toml_secrets(path.read_text(encoding="utf-8")).rstrip())
        return 0

    if action == "init":
        path, _ = resolve_config_path(ns.config_path)
        if path.exists() and not ns.force:
            raise ConfigError(f"Config file already exists: {path} (use --force to overwrite)")
        path.parent.mkdir(parents=True, exist_ok=True)
        content = format_default_config(
            host=ns.host,
            scheme=ns.scheme,
            token_env=ns.token_env,
            timeout=ns.timeout,
        )
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path}")
        return 0

    raise ConfigError(f"Unknown config action: {action}")


def _cmd_colab(ns: argparse.Namespace) -> int:
    action = ns.colab_action or "status"
    if action == "status":
        return show_status()
    if action == "stop":
        return stop_session(session=None if ns.stop_all else ns.session, stop_all=ns.stop_all)
    if action == "tunnel":
        return run_tunnel(session=ns.session, port=ns.port, ssh_key=ns.ssh_key)
    if action == "upload-models":
        return upload_models_to_colab(
            plugin=ns.plugin,
            session=ns.session,
            ssh_key=ns.ssh_key,
            model_files=tuple(ns.model_files or ()),
            model_dir=ns.model_dir,
            model_archive=ns.model_archive,
            model_subdir=ns.model_subdir,
        )
    if action == "deploy":
        config = ColabDeployConfig(
            session=ns.session,
            gpu=ns.gpu,
            plugin=ns.plugin,
            port=ns.port,
            ssh_key=ns.ssh_key,
            release_archive=ns.release_archive,
            cache_key=ns.cache_key,
            runtime_spec_hash=ns.runtime_spec_hash,
            release_hash=ns.release_hash,
            plugin_version=ns.plugin_version,
            workspace_dir=ns.workspace_dir,
            create_session=not ns.no_create,
            download_models=not ns.skip_models,
            model_files=tuple(ns.model_files or ()),
            model_dir=ns.model_dir,
            model_archive=ns.model_archive,
            model_subdir=ns.model_subdir,
        )
        return deploy_to_colab(config)
    raise ColabError(f"Unknown colab action: {action}")


def _cmd_autodl(ns: argparse.Namespace) -> int:
    action = ns.autodl_action or "status"
    if action in ("status", "list"):
        if action == "list":
            client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
            instances = client.list_instances()
            if ns.as_json:
                print(json.dumps(instances, ensure_ascii=False, indent=2))
                return 0
            if not instances:
                print("No Pro instances found.")
                return 0
            print(f"{'INSTANCE_UUID':20s} {'STATUS':12s} {'GPU':16s} {'NAME'}")
            print("-" * 72)
            for item in instances:
                uid = str(item.get("instance_uuid") or item.get("uuid") or "")
                st = str(item.get("status") or "")
                gpu = str(item.get("gpu_spec_uuid") or item.get("gpu_name") or "")
                name = str(item.get("instance_name") or item.get("name") or "")
                print(f"{uid:20s} {st:12s} {gpu:16s} {name}")
            return 0
        return show_balance_and_status(token_env=ns.token_env, api_base=ns.api_base, as_json=ns.as_json)
    if action == "specs":
        return show_reference_specs(as_json=ns.as_json)
    if action == "images":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        images = client.list_private_images()
        if ns.as_json:
            print(json.dumps(images, ensure_ascii=False, indent=2))
            return 0
        if not images:
            print("No private images found.")
            return 0
        print(f"{'IMAGE_UUID':24s} {'NAME'}")
        print("-" * 60)
        for item in images:
            uid = str(item.get("image_uuid") or item.get("uuid") or "")
            name = str(item.get("image_name") or item.get("name") or "")
            print(f"{uid:24s} {name}")
        return 0
    if action == "create":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        uid = client.create_instance(
            gpu_spec_uuid=ns.gpu_spec,
            image_uuid=ns.image_uuid,
            cuda_v_from=ns.cuda_from,
            application_uuid=ns.app_uuid,
            application_version=ns.app_version,
            req_gpu_amount=ns.gpu_amount,
            expand_system_disk_by_gb=ns.expand_disk,
            data_center_list=list(ns.data_centers or []) or None,
            instance_name=ns.name,
            start_command=ns.start_command,
        )
        print(uid)
        return 0
    if action == "start":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        client.power_on(ns.instance_uuid, payload=ns.payload, start_command=ns.start_command)
        print(f"Started {ns.instance_uuid}")
        return 0
    if action == "stop":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        client.power_off(ns.instance_uuid)
        print(f"Stopped {ns.instance_uuid}")
        return 0
    if action == "release":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        if ns.stop_first:
            client.power_off(ns.instance_uuid)
        client.release(ns.instance_uuid)
        print(f"Released {ns.instance_uuid}")
        return 0
    if action == "ssh-info":
        client = AutoDLClient(resolve_autodl_token(ns.token_env), api_base=ns.api_base)
        info = client.get_ssh_info(ns.instance_uuid)
        if ns.as_json:
            print(json.dumps(info.to_dict(include_password=ns.show_password), ensure_ascii=False, indent=2))
        else:
            print(info.ssh_command or f"ssh -p {info.port} {info.user}@{info.host}")
            if ns.show_password and info.root_password:
                print(f"password: {info.root_password}")
        return 0
    if action == "tunnel":
        ports = tuple(ns.ports) if ns.ports else (8203,)
        return run_autodl_tunnel(
            ports=ports,
            instance_uuid=ns.instance_uuid,
            ssh_host=ns.ssh_host,
            ssh_port=ns.ssh_port,
            ssh_user=ns.ssh_user,
            ssh_key=ns.ssh_key,
            token_env=ns.token_env,
            api_base=ns.api_base,
        )
    if action == "deploy":
        config = AutoDLDeployConfig(
            plugin=ns.plugin,
            port=ns.port,
            release_archive=ns.release_archive,
            instance_uuid=ns.instance_uuid,
            ssh_host=ns.ssh_host,
            ssh_port=ns.ssh_port,
            ssh_user=ns.ssh_user,
            ssh_key=ns.ssh_key,
            env_root=ns.env_root,
            model_cache_root=ns.model_cache_root,
            workspace_dir=ns.workspace_dir,
            cache_key=ns.cache_key,
            runtime_spec_hash=ns.runtime_spec_hash,
            release_hash=ns.release_hash,
            plugin_version=ns.plugin_version,
            download_models=not ns.skip_models,
            model_files=tuple(ns.model_files or ()),
            model_dir=ns.model_dir,
            model_archive=ns.model_archive,
            model_subdir=ns.model_subdir,
            pypi_index=ns.pypi_index,
            hf_endpoint=ns.hf_endpoint,
            system_site_packages=ns.system_site_packages,
            token_env=ns.token_env,
            api_base=ns.api_base,
        )
        return deploy_to_autodl(config)
    raise AutoDLError(f"Unknown autodl action: {action}")


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Discover custom plugins if a config file is present so shorthand works for them too.
    known_plugins = set(PLUGIN_BY_NAME)
    explicit_cfg: str | None = None
    for idx, token in enumerate(raw_argv):
        if token == "--config" and idx + 1 < len(raw_argv):
            explicit_cfg = raw_argv[idx + 1]
            break
        if token.startswith("--config="):
            explicit_cfg = token.split("=", 1)[1]
            break
    try:
        _, cfg_data, _ = load_config_file(explicit_cfg)
        for spec in all_plugin_specs(cfg_data):
            known_plugins.add(spec.name)
    except ConfigError:
        pass

    normalized = normalize_argv(raw_argv, known_plugins=known_plugins)
    parser = build_parser()
    if not normalized:
        parser.print_help()
        return 0

    ns = parser.parse_args(normalized)
    if not ns.command:
        parser.print_help()
        return 0

    try:
        if ns.command == "serve":
            return _cmd_serve(ns)
        if ns.command == "list":
            return _cmd_list(ns)
        if ns.command == "check":
            return _cmd_check(ns)
        if ns.command == "tools":
            return _cmd_tools(ns)
        if ns.command == "call":
            return _cmd_call(ns)
        if ns.command == "pull":
            return _cmd_pull(ns)
        if ns.command == "push":
            return _cmd_push(ns)
        if ns.command == "status":
            return _cmd_status(ns)
        if ns.command == "serve-artifacts":
            return _cmd_serve_artifacts(ns)
        if ns.command == "snippet":
            return _cmd_snippet(ns)
        if ns.command == "config":
            return _cmd_config(ns)
        if ns.command == "colab":
            return _cmd_colab(ns)
        if ns.command == "autodl":
            return _cmd_autodl(ns)
        parser.print_help()
        return 2
    except (ConfigError, UnknownPluginError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (MCPError, BridgeError, ArtifactError, ColabError, AutoDLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
