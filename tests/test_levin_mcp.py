"""Unit tests for levin_mcp and deployment artifacts."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from levin_mcp.bridge import PROXY_ENV_VARS, build_proxy_argv, clean_proxy_env
from levin_mcp.cli import (
    build_snippet_entries,
    evaluate_plugin_check,
    main as cli_main,
    normalize_argv,
    render_snippet_toml,
)
from levin_mcp.config import (
    CLIOverrides,
    ConfigError,
    DEFAULT_HOST,
    load_config_file,
    redact_toml_secrets,
    resolve_target,
)
from levin_mcp.plugins import (
    PLUGINS,
    PLUGIN_BY_NAME,
    UnknownPluginError,
    get_plugin,
    is_known_plugin,
)
from levin_mcp.rpc import (
    MCPHttpClient,
    MCPRpcError,
    MCPTransportError,
    extract_tool_payload,
    parse_mcp_response,
    parse_sse_messages,
)


def _load_generate_env_module():
    script_path = REPO_ROOT / "deploy" / "generate-env.py"
    spec = importlib.util.spec_from_file_location("generate_env", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class PluginRegistryTests(unittest.TestCase):
    def test_twelve_plugins_with_contiguous_ports_8201_to_8212(self) -> None:
        self.assertEqual(len(PLUGINS), 12)
        ports = [p.port for p in PLUGINS]
        self.assertEqual(ports, list(range(8201, 8213)))
        self.assertEqual(len(set(p.name for p in PLUGINS)), 12)

    def test_entry_path_exceptions(self) -> None:
        self.assertEqual(get_plugin("pyrosetta").entry, "mcp/pyrosetta/server.py")
        self.assertEqual(get_plugin("molprobity").entry, "mcp/molprobity/server.py")
        for plugin in PLUGINS:
            if plugin.name not in {"pyrosetta", "molprobity"}:
                self.assertEqual(plugin.entry, "mcp/runner/server.py", plugin.name)

    def test_lookup_and_unknown_plugin(self) -> None:
        self.assertTrue(is_known_plugin("proteinmpnn"))
        self.assertFalse(is_known_plugin("not-a-plugin"))
        self.assertEqual(PLUGIN_BY_NAME["alphafold3"].port, 8210)
        with self.assertRaises(UnknownPluginError):
            get_plugin("does-not-exist")


class ConfigPrecedenceTests(unittest.TestCase):
    def test_default_resolution(self) -> None:
        target = resolve_target("proteinmpnn", env={}, config_data={})
        self.assertEqual(target.host, DEFAULT_HOST)
        self.assertEqual(target.port, 8201)
        self.assertEqual(target.url, "http://127.0.0.1:8201/mcp")
        self.assertIsNone(target.token)
        self.assertFalse(target.no_verify_ssl)

    def test_precedence_cli_over_env_over_config_over_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.toml"
            cfg_path.write_text(
                '\n'.join(
                    [
                        'host = "10.0.0.10"',
                        'token_env = "CFG_TOKEN"',
                        'timeout = 45',
                        '',
                        '[plugins.proteinmpnn]',
                        'host = "10.0.0.20"',
                        'port = 9201',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            env = {
                "LEVIN_MCP_CONFIG": str(cfg_path),
                "CFG_TOKEN": "from-config-env",
            }
            # Config applies (plugin override beats global)
            t1 = resolve_target("proteinmpnn", env=env)
            self.assertEqual(t1.url, "http://10.0.0.20:9201/mcp")
            self.assertEqual(t1.token, "from-config-env")
            self.assertEqual(t1.timeout, 45.0)

            # Env overrides config
            env2 = {
                **env,
                "LEVIN_MCP_HOST": "10.0.0.30",
                "LEVIN_MCP_TOKEN_ENV": "ENV_TOKEN",
                "ENV_TOKEN": "from-env-var",
            }
            t2 = resolve_target("proteinmpnn", env=env2)
            self.assertEqual(t2.url, "http://10.0.0.30:9201/mcp")
            self.assertEqual(t2.token, "from-env-var")

            # LEVIN_MCP_TOKEN overrides LEVIN_MCP_TOKEN_ENV
            env3 = {**env2, "LEVIN_MCP_TOKEN": "direct-env-token"}
            t3 = resolve_target("proteinmpnn", env=env3)
            self.assertEqual(t3.token, "direct-env-token")

            # CLI overrides env and config
            t4 = resolve_target(
                "proteinmpnn",
                cli=CLIOverrides(
                    host="10.0.0.40",
                    port=8301,
                    token="cli-token",
                    no_verify_ssl=True,
                    timeout=12.5,
                ),
                env=env3,
            )
            self.assertEqual(t4.url, "http://10.0.0.40:8301/mcp")
            self.assertEqual(t4.token, "cli-token")
            self.assertTrue(t4.no_verify_ssl)
            self.assertEqual(t4.timeout, 12.5)

            # CLI --url overrides everything for endpoint
            t5 = resolve_target(
                "proteinmpnn",
                cli=CLIOverrides(url="https://example.internal:8443/custom/mcp"),
                env=env3,
            )
            self.assertEqual(t5.url, "https://example.internal:8443/custom/mcp")
            self.assertEqual(t5.host, "example.internal")
            self.assertEqual(t5.port, 8443)

    def test_missing_explicit_config_raises(self) -> None:
        with self.assertRaises(ConfigError):
            load_config_file("/nonexistent/path/to/levin-config.toml", env={})

    def test_missing_token_env_raises(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_target(
                "proteinmpnn",
                cli=CLIOverrides(token_env="UNSET_SECRET_VAR"),
                env={},
                config_data={},
            )

    def test_redact_toml_secrets(self) -> None:
        raw = 'host = "127.0.0.1"\ntoken = "super-secret-value"\ntoken_env = "SAFE_VAR"\n'
        redacted = redact_toml_secrets(raw)
        self.assertNotIn("super-secret-value", redacted)
        self.assertIn('token = "<redacted>"', redacted)
        self.assertIn('token_env = "SAFE_VAR"', redacted)


class RpcParsingAndClientTests(unittest.TestCase):
    def test_parse_json_response(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode()
        msg = parse_mcp_response(200, "application/json", body, request_id=1)
        assert msg is not None
        self.assertEqual(msg["result"]["ok"], True)

    def test_parse_sse_multi_event_response(self) -> None:
        sse = (
            ": keep-alive\n\n"
            "event: message\n"
            'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}\n\n'
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":7,\n'
            'data:  "result":{"tools":[{"name":"health"}]}}\n\n'
        )
        msgs = parse_sse_messages(sse)
        self.assertEqual(len(msgs), 2)
        chosen = parse_mcp_response(200, "text/event-stream; charset=utf-8", sse.encode(), request_id=7)
        assert chosen is not None
        self.assertEqual(chosen["id"], 7)
        self.assertEqual(chosen["result"]["tools"][0]["name"], "health")

    def test_parse_202_empty_notification_ack(self) -> None:
        self.assertIsNone(parse_mcp_response(202, "", b"", request_id=None))

    def test_extract_tool_payload(self) -> None:
        structured, err = extract_tool_payload({"structuredContent": {"ok": True, "runtime_ready": True}})
        self.assertEqual(structured, {"ok": True, "runtime_ready": True})
        self.assertFalse(err)

        parsed_text, err2 = extract_tool_payload(
            {"content": [{"type": "text", "text": '{"ok": true, "ready": true}'}]}
        )
        self.assertEqual(parsed_text, {"ok": True, "ready": True})
        self.assertFalse(err2)

        plain_err, is_err = extract_tool_payload(
            {"isError": True, "content": [{"type": "text", "text": "boom"}]}
        )
        self.assertEqual(plain_err, "boom")
        self.assertTrue(is_err)

    def test_http_client_streamable_sse_and_bearer_auth(self) -> None:
        seen_headers: list[dict[str, str]] = []
        seen_methods: list[str] = []

        class MockMCPHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req.get("method")
                seen_methods.append(method)

                if self.headers.get("Authorization") != "Bearer test-token":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"Unauthorized")
                    return

                if method == "initialize":
                    body = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req["id"],
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "serverInfo": {"name": "mock-runner", "version": "1.2.3"},
                            },
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "sess-abc123")
                    self.end_headers()
                    self.wfile.write(body)
                elif method == "notifications/initialized":
                    self.send_response(202)
                    self.end_headers()
                elif method == "tools/list":
                    sse = (
                        "event: message\n"
                        + "data: "
                        + json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {"tools": [{"name": "health"}, {"name": "preflight"}]},
                            }
                        )
                        + "\n\n"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse)
                elif method == "tools/call":
                    tool_name = req["params"]["name"]
                    if tool_name == "fail_rpc":
                        body = json.dumps(
                            {"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32602, "message": "bad args"}}
                        ).encode()
                    else:
                        body = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {"structuredContent": {"ok": True, "runtime_ready": True}},
                            }
                        ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            def do_DELETE(self) -> None:
                seen_methods.append("DELETE")
                self.send_response(204)
                self.end_headers()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockMCPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/mcp"
            with MCPHttpClient(url, token="test-token") as client:
                init = client.initialize()
                self.assertEqual(init["serverInfo"]["version"], "1.2.3")
                self.assertEqual(client.session_id, "sess-abc123")
                tools = client.list_tools()
                self.assertEqual([t["name"] for t in tools], ["health", "preflight"])
                res = client.call_tool("preflight")
                payload, is_err = extract_tool_payload(res)
                self.assertFalse(is_err)
                self.assertTrue(payload["runtime_ready"])
                with self.assertRaises(MCPRpcError):
                    client.call_tool("fail_rpc")

            # Verify session header propagation on calls after initialize
            self.assertEqual(seen_headers[1].get("mcp-session-id"), "sess-abc123")
            self.assertIn("DELETE", seen_methods)

            # Verify 401 raises MCPTransportError with auth hint
            with MCPHttpClient(url, token="wrong") as bad_client:
                with self.assertRaises(MCPTransportError) as ctx:
                    bad_client.initialize()
                self.assertEqual(ctx.exception.status, 401)
                self.assertIn("Bearer", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()


class BridgeAndCliTests(unittest.TestCase):
    def test_build_proxy_argv(self) -> None:
        self.assertEqual(
            build_proxy_argv("http://127.0.0.1:8201/mcp"),
            ["mcp-proxy", "--transport", "streamablehttp", "http://127.0.0.1:8201/mcp"],
        )
        self.assertEqual(
            build_proxy_argv(
                "https://mcp.example.local:8210/mcp",
                token="tok123",
                no_verify_ssl=True,
                proxy_bin="/opt/bin/mcp-proxy",
            ),
            [
                "/opt/bin/mcp-proxy",
                "--transport",
                "streamablehttp",
                "-H",
                "Authorization",
                "Bearer tok123",
                "--no-verify-ssl",
                "https://mcp.example.local:8210/mcp",
            ],
        )

    def test_clean_proxy_env_strips_proxies_by_default(self) -> None:
        raw = {
            "PATH": "/usr/bin",
            "HTTP_PROXY": "http://127.0.0.1:7897",
            "HTTPS_PROXY": "http://127.0.0.1:7897",
            "ALL_PROXY": "socks5://127.0.0.1:7897",
            "all_proxy": "socks5://127.0.0.1:7897",
            "NO_PROXY": "localhost,127.0.0.1,::1,[::1]",
            "no_proxy": "localhost,127.0.0.1,::1,[::1]",
        }
        cleaned = clean_proxy_env(raw)
        self.assertEqual(cleaned["PATH"], "/usr/bin")
        for key in PROXY_ENV_VARS:
            self.assertNotIn(key, cleaned)

        kept = clean_proxy_env(raw, trust_env=True)
        self.assertEqual(kept["ALL_PROXY"], "socks5://127.0.0.1:7897")

    def test_shorthand_normalize_argv(self) -> None:
        self.assertEqual(
            normalize_argv(["proteinmpnn", "--host", "127.0.0.1"]),
            ["serve", "proteinmpnn", "--host", "127.0.0.1"],
        )
        self.assertEqual(
            normalize_argv(["check", "proteinmpnn"]),
            ["check", "proteinmpnn"],
        )
        self.assertEqual(normalize_argv(["--version"]), ["--version"])

    def test_snippet_generation(self) -> None:
        entries = build_snippet_entries(
            ["proteinmpnn", "alphafold3"],
            host="192.0.2.1",
            token_env="MCP_PROXY_AUTH_TOKEN",
        )
        self.assertEqual(
            entries["levin-proteinmpnn"]["args"],
            ["serve", "proteinmpnn", "--host", "192.0.2.1", "--token-env", "MCP_PROXY_AUTH_TOKEN"],
        )
        toml_out = render_snippet_toml(entries)
        self.assertIn('[mcp_servers."levin-alphafold3"]', toml_out)
        self.assertIn('command = "levin-mcp"', toml_out)

    def test_evaluate_plugin_check_pass_and_fail_cases(self) -> None:
        target = resolve_target("proteinmpnn", env={}, config_data={})
        ok_res = evaluate_plugin_check(
            target,
            init_result={"serverInfo": {"version": "0.2.24"}},
            tools=[{"name": "health"}, {"name": "preflight"}, {"name": "model_readiness"}],
            health_result={"structuredContent": {"ok": True}},
            preflight_result={"structuredContent": {"ok": True, "runtime_ready": True, "model_ready": True}},
            model_readiness_result={"structuredContent": {"ok": True, "ready": True}},
        )
        self.assertTrue(ok_res.passed)
        self.assertTrue(ok_res.runtime_ready)
        self.assertTrue(ok_res.model_ready)
        self.assertTrue(ok_res.model_readiness_ok)

        bad_rt = evaluate_plugin_check(
            target,
            init_result={"serverInfo": {"version": "0.2.24"}},
            tools=[{"name": "health"}, {"name": "preflight"}],
            health_result={"structuredContent": {"ok": True}},
            preflight_result={"structuredContent": {"ok": True, "runtime_ready": False}},
        )
        self.assertFalse(bad_rt.passed)
        self.assertTrue(any("runtime_ready" in e for e in (bad_rt.errors or [])))

    def test_config_init_and_no_overwrite_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.toml"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["config", "init", "--host", "10.0.0.5", "--config", str(cfg)])
            self.assertEqual(rc, 0)
            self.assertTrue(cfg.is_file())
            self.assertIn('host = "10.0.0.5"', cfg.read_text(encoding="utf-8"))

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc2 = cli_main(["config", "init", "--host", "10.0.0.6", "--config", str(cfg)])
            self.assertEqual(rc2, 2)
            self.assertIn("--force", err.getvalue())

            with contextlib.redirect_stdout(io.StringIO()):
                rc3 = cli_main(["config", "init", "--host", "10.0.0.6", "--force", "--config", str(cfg)])
            self.assertEqual(rc3, 0)
            self.assertIn('host = "10.0.0.6"', cfg.read_text(encoding="utf-8"))


class DeploymentArtifactsTests(unittest.TestCase):
    def test_systemd_template_security_and_pass_environment(self) -> None:
        unit_path = REPO_ROOT / "deploy" / "systemd" / "levin-mcp-http@.service"
        text = unit_path.read_text(encoding="utf-8")
        self.assertIn("--pass-environment", text)
        self.assertIn("--transport streamablehttp", text)
        self.assertIn("UnsetEnvironment=", text)
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            self.assertIn(var, text)
        # Ensure no machine-specific home path or Tailscale CGNAT IP leaked
        self.assertIsNone(re.search(r"/home/[a-zA-Z0-9._-]+", text))
        self.assertIsNone(re.search(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b", text))

    def test_generate_env_script_dry_run_and_write(self) -> None:
        mod = _load_generate_env_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            envs = home / ".levin" / "plugins" / "envs"
            models = home / ".levin" / "plugins" / "models"
            out_dir = root / "out"

            for pid, entry, ver in (
                ("proteinmpnn", "mcp/runner/server.py", "0.2.24"),
                ("pyrosetta", "mcp/pyrosetta/server.py", "0.4.30"),
            ):
                spec_dir = envs / pid / "cache-k" / "spec12345678"
                rel_dir = spec_dir / "releases" / "hash0001"
                (rel_dir / Path(entry).parent).mkdir(parents=True, exist_ok=True)
                (rel_dir / entry).write_text("# server\n", encoding="utf-8")
                (spec_dir / "venv" / "bin").mkdir(parents=True, exist_ok=True)
                (spec_dir / "venv" / "bin" / "python").write_text("", encoding="utf-8")
                (spec_dir / "runtime-data").mkdir(parents=True, exist_ok=True)
                (spec_dir / ".levin-runtime.json").write_text(
                    json.dumps(
                        {
                            "pluginId": pid,
                            "bundleVersion": ver,
                            "envPath": str(spec_dir / "venv"),
                            "releaseRoot": str(rel_dir),
                            "status": "ready",
                            "updatedAt": 1000,
                        }
                    ),
                    encoding="utf-8",
                )

            # Dry-run must NOT create output files
            with contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main(
                    [
                        "--envs-dir",
                        str(envs),
                        "--models-dir",
                        str(models),
                        "--output-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())

            # --write creates both env files with accurate entry and port
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = mod.main(
                    [
                        "--envs-dir",
                        str(envs),
                        "--models-dir",
                        str(models),
                        "--output-dir",
                        str(out_dir),
                        "--write",
                    ]
                )
            self.assertEqual(rc2, 0)
            pm_env = (out_dir / "proteinmpnn.env").read_text(encoding="utf-8")
            pr_env = (out_dir / "pyrosetta.env").read_text(encoding="utf-8")
            self.assertIn("MCP_PROXY_PORT=8201", pm_env)
            self.assertIn("MCP_ENTRY=mcp/runner/server.py", pm_env)
            self.assertIn("MCP_PROXY_PORT=8204", pr_env)
            self.assertIn("MCP_ENTRY=mcp/pyrosetta/server.py", pr_env)


if __name__ == "__main__":
    unittest.main()
