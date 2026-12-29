"""Command-line interface for levin-mcp."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import __version__
from .bridge import BridgeError, exec_bridge
from .config import (
    CLIOverrides,
    ConfigError,
    DEFAULT_HOST,
    DEFAULT_SCHEME,
    DEFAULT_TIMEOUT,
    ResolvedTarget,
    all_plugin_specs,
    format_default_config,
    load_config_file,
    redact_toml_secrets,
    resolve_config_path,
    resolve_target,
)
from .plugins import PLUGIN_BY_NAME, UnknownPluginError
from .rpc import MCPError, MCPHttpClient, extract_tool_payload

SUBCOMMANDS = {"run", "list", "check", "tools", "call", "snippet", "config"}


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
    """Support shorthand ``levin-mcp <plugin> [flags]`` by dispatching to ``run``."""
    args = list(argv)
    if not args:
        return args
    first = args[0]
    if first.startswith("-") or first in SUBCOMMANDS:
        return args
    plugins = known_plugins if known_plugins is not None else set(PLUGIN_BY_NAME)
    if first in plugins:
        return ["run", *args]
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
            "Shorthand: 'levin-mcp <plugin> [flags]' is equivalent to 'levin-mcp run <plugin> [flags]'."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="<command|plugin>")

    # run
    p_run = subparsers.add_parser(
        "run",
        help="Bridge a remote Levin MCP plugin over Streamable HTTP to local stdio via mcp-proxy",
    )
    p_run.add_argument("plugin", help="Plugin ID (e.g. proteinmpnn, alphafold3)")
    _add_connection_args(p_run, include_port_url=True, include_timeout=False)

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


def _cmd_run(ns: argparse.Namespace) -> int:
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
    """Build MCP client server entries using ``levin-mcp run <plugin>``."""
    servers: dict[str, dict[str, Any]] = {}
    for plugin in plugin_names:
        args = ["run", plugin]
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


def _cmd_config(ns: argparse.Namespace) -> int:
    action = ns.config_action
    if action == "path":
        path, _ = resolve_config_path(ns.config_path)
        print(path)
        return 0

    if action == "show":
        path, data, exists = load_config_file(ns.config_path)
        sample = resolve_target("proteinmpnn", cli=CLIOverrides(config_path=ns.config_path), config_data=data)
        print(f"Config path: {path} ({'exists' if exists else 'not created'})")
        print(f"Effective host: {sample.host}")
        print(f"Effective timeout: {sample.timeout}s")
        print(f"Effective no_verify_ssl: {sample.no_verify_ssl}")
        print(f"Effective token source: {sample.token_source or 'none'}")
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
        if ns.command == "run":
            return _cmd_run(ns)
        if ns.command == "list":
            return _cmd_list(ns)
        if ns.command == "check":
            return _cmd_check(ns)
        if ns.command == "tools":
            return _cmd_tools(ns)
        if ns.command == "call":
            return _cmd_call(ns)
        if ns.command == "snippet":
            return _cmd_snippet(ns)
        if ns.command == "config":
            return _cmd_config(ns)
        parser.print_help()
        return 2
    except (ConfigError, UnknownPluginError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (MCPError, BridgeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
