"""Unit tests for levin_mcp.colab and ``levin-mcp colab`` CLI wiring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levin_mcp import cli
from levin_mcp.colab import ColabDeployConfig, build_remote_install_script, build_ssh_tunnel_command


class ColabHelpersTests(unittest.TestCase):
    def test_build_ssh_tunnel_command_uses_single_force_proxy(self) -> None:
        cmd = build_ssh_tunnel_command(
            session="levin-protenix",
            port=8203,
            ssh_key="/tmp/test_key",
            force=True,
        )
        self.assertEqual(cmd[:2], ["ssh", "-N"])
        self.assertIn("8203:127.0.0.1:8203", cmd)
        self.assertIn("ServerAliveInterval=30", cmd)
        proxy_opt = next(item for item in cmd if item.startswith("ProxyCommand="))
        self.assertIn("colab ssh --proxy-mode --force -s levin-protenix -i /tmp/test_key.pub", proxy_opt)
        self.assertEqual(cmd[-1], "root@colab-levin-protenix")

    def test_build_remote_install_script_preserves_env_and_strips_proxy(self) -> None:
        cfg = ColabDeployConfig(
            session="levin-protenix",
            gpu="G4",
            plugin="protenix-v2",
            release_archive="/tmp/protenix-v2-release.tar.gz",
        )
        script = build_remote_install_script(cfg)
        self.assertIn("subprocess.run", script)
        self.assertIn("--pass-environment", script)
        self.assertIn("env -u HTTP_PROXY -u HTTPS_PROXY", script)
        self.assertIn("MCP_PROXY_PORT=8203", script)
        self.assertIn("setup_runtime.py", script)
        self.assertIn("--allowed-host 127.0.0.1:*", script)

    def test_cli_normalize_keeps_colab_subcommand(self) -> None:
        self.assertEqual(cli.normalize_argv(["colab", "status"]), ["colab", "status"])

    def test_cli_colab_deploy_dispatches_config(self) -> None:
        with mock.patch.object(cli, "deploy_to_colab", return_value=0) as mocked:
            rc = cli.main(
                [
                    "colab",
                    "deploy",
                    "protenix-v2",
                    "--session",
                    "my-sess",
                    "--gpu",
                    "G4",
                    "--release-archive",
                    "/tmp/protenix-v2-release.tar.gz",
                    "--no-create",
                    "--skip-models",
                ]
            )
        self.assertEqual(rc, 0)
        mocked.assert_called_once()
        cfg = mocked.call_args.args[0]
        self.assertEqual(cfg.session, "my-sess")
        self.assertEqual(cfg.gpu, "G4")
        self.assertEqual(cfg.resolved_port(), 8203)
        self.assertFalse(cfg.create_session)
        self.assertFalse(cfg.download_models)


if __name__ == "__main__":
    unittest.main()
