"""Unit tests for levin_mcp.colab and ``levin-mcp colab`` CLI wiring."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levin_mcp import cli
from levin_mcp.colab import (
    ColabDeployConfig,
    ColabError,
    build_remote_install_script,
    build_ssh_exec_command,
    build_ssh_tunnel_command,
    inspect_release_archive,
    model_cache_remote_path,
)


def _make_release_tarball(
    path: Path,
    *,
    release_hash: str = "abc123def456",
    plugin_id: str = "alphafold3",
    version: str = "0.3.74",
    runtime_key: str = "runner",
    cache_key: str = "runner-hf4",
    python_version: str = "3.12",
    packages: list[str] | None = None,
    steps: list[dict] | None = None,
) -> Path:
    manifest = {
        "name": plugin_id,
        "version": version,
        "levin": {
            "runtimes": {
                runtime_key: {
                    "cacheKey": cache_key,
                    "python": python_version,
                    "install": {
                        "packages": packages if packages is not None else ["torch==2.8.0"],
                        "steps": steps if steps is not None else [],
                    },
                }
            }
        },
    }
    raw = json.dumps(manifest).encode("utf-8")
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo(f"{release_hash}/.levin-plugin/plugin.json")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    return path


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

    def test_build_ssh_exec_command_wraps_remote_command(self) -> None:
        cmd = build_ssh_exec_command(
            session="levin-af3",
            remote_cmd="sha256sum /tmp/a",
            ssh_key="/tmp/test_key",
        )
        self.assertEqual(cmd[-2:], ["root@colab-levin-af3", "sha256sum /tmp/a"])

    def test_inspect_release_archive_reads_manifest_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tar_path = _make_release_tarball(
                Path(td) / "molprobity.tar.gz",
                release_hash="ec1cc373f1e7",
                plugin_id="molprobity",
                version="0.1.29",
                runtime_key="molprobity",
                cache_key="molprobity-cctbx",
                python_version="3.11",
                packages=["cctbx-base==2025.11"],
            )
            meta = inspect_release_archive(tar_path, expected_plugin="molprobity")
            self.assertEqual(meta.plugin_id, "molprobity")
            self.assertEqual(meta.version, "0.1.29")
            self.assertEqual(meta.release_hash, "ec1cc373f1e7")
            self.assertEqual(meta.runtime_key, "molprobity")
            self.assertEqual(meta.cache_key, "molprobity-cctbx")
            self.assertEqual(meta.python_version, "3.11")
            self.assertEqual(meta.package_count, 1)
            with self.assertRaises(ColabError):
                inspect_release_archive(tar_path, expected_plugin="alphafold3")

    def test_model_cache_remote_path_rejects_traversal(self) -> None:
        self.assertEqual(
            model_cache_remote_path("alphafold3"),
            "$HOME/.levin/plugins/models/alphafold3/.cache",
        )
        self.assertEqual(
            model_cache_remote_path("protenix-v2", "checkpoint"),
            "$HOME/.levin/plugins/models/protenix-v2/.cache/checkpoint",
        )
        with self.assertRaises(ColabError):
            model_cache_remote_path("alphafold3", "../escape")

    def test_build_remote_install_script_is_generic_and_strips_proxy(self) -> None:
        cfg = ColabDeployConfig(
            session="levin-mol",
            gpu="T4",
            plugin="molprobity",
            release_archive="/tmp/molprobity-release.tar.gz",
        )
        script = build_remote_install_script(cfg)
        self.assertIn("set -euo pipefail", script)
        self.assertIn("PYTHONUNBUFFERED=1", script)
        self.assertIn("--pass-environment", script)
        self.assertIn("env -u HTTP_PROXY -u HTTPS_PROXY", script)
        self.assertIn("MCP_PROXY_PORT=8209", script)
        self.assertIn("mcp/molprobity/server.py", script)
        self.assertIn("next(iter(runtimes.items()))", script)
        self.assertIn("--allowed-host 127.0.0.1:*", script)
        self.assertIn("nvidia-smi --query-gpu=name,memory.total,compute_cap", script.replace('", "', " "))
        self.assertIn("CUDA Version:", script)
        self.assertIn("sm_120", script)

    def test_format_download_progress_includes_bytes_speed_eta_and_file(self) -> None:
        from levin_mcp.colab import format_download_progress

        line = format_download_progress(
            3,
            {
                "status": "running",
                "progress_percent": 45.25,
                "downloaded_bytes": 1024 * 1024 * 512,
                "total_bytes": 1024 * 1024 * 1024,
                "bytes_per_second": 1024 * 1024 * 16,
                "eta_seconds": 32.4,
                "current_file": "checkpoint/protenix-v2.pt",
            },
        )
        self.assertIn("[3] download_models status=running", line)
        self.assertIn("45.2%", line)
        self.assertIn("512.00 MiB/1.00 GiB", line)
        self.assertIn("16.00 MiB/s", line)
        self.assertIn("ETA 32s", line)
        self.assertIn("file=checkpoint/protenix-v2.pt", line)

    def test_download_models_via_mcp_unpacks_tuple_payload(self) -> None:
        from levin_mcp import colab

        fake_client = mock.MagicMock()
        fake_client.list_tools.return_value = [{"name": "download_models"}, {"name": "download_models_status"}]
        fake_client.call_tool.side_effect = [
            {"structuredContent": {"job_id": "job-1"}},
            {"structuredContent": {"status": "completed", "ready": True}},
        ]
        with mock.patch.object(colab, "MCPHttpClient", return_value=fake_client):
            result = colab._download_models_via_mcp(8201, "/content/levin-work", poll_interval_s=0.0)
        self.assertEqual(result, {"status": "completed", "ready": True})

    def test_stream_file_via_ssh_verifies_sha256_without_closed_file_error(self) -> None:
        import hashlib
        from levin_mcp import colab

        with tempfile.TemporaryDirectory() as td:
            local_file = Path(td) / "af3.bin.zst"
            payload = b"hello-af3-weights"
            local_file.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            fake_proc = mock.MagicMock()
            fake_proc.stdin = io.BytesIO()
            fake_proc.stdout = io.BytesIO(f"{digest}  /root/af3.bin.zst\n{len(payload)}\n".encode("utf-8"))
            fake_proc.stderr = io.BytesIO(b"")
            fake_proc.returncode = 0
            fake_proc.wait.return_value = 0

            with mock.patch.object(colab.subprocess, "Popen", return_value=fake_proc):
                colab._stream_file_via_ssh(
                    session="levin-af3",
                    ssh_key=Path("/tmp/key"),
                    local_file=local_file,
                    remote_dir_expr="$HOME/.levin/plugins/models/alphafold3/.cache",
                    remote_name="af3.bin.zst",
                    extract_tar=False,
                )
            self.assertTrue(fake_proc.stdin.closed)

    def test_cli_normalize_keeps_colab_subcommand(self) -> None:
        self.assertEqual(cli.normalize_argv(["colab", "status"]), ["colab", "status"])

    def test_cli_colab_deploy_dispatches_model_upload_options(self) -> None:
        with mock.patch.object(cli, "deploy_to_colab", return_value=0) as mocked:
            rc = cli.main(
                [
                    "colab",
                    "deploy",
                    "alphafold3",
                    "--session",
                    "my-af3",
                    "--gpu",
                    "G4",
                    "--release-archive",
                    "/tmp/alphafold3-release.tar.gz",
                    "--model-file",
                    "/tmp/af3.bin.zst",
                    "--model-subdir",
                    "params",
                    "--no-create",
                    "--skip-models",
                ]
            )
        self.assertEqual(rc, 0)
        mocked.assert_called_once()
        cfg = mocked.call_args.args[0]
        self.assertEqual(cfg.session, "my-af3")
        self.assertEqual(cfg.plugin, "alphafold3")
        self.assertEqual(cfg.resolved_port(), 8210)
        self.assertEqual(cfg.model_files, ("/tmp/af3.bin.zst",))
        self.assertEqual(cfg.model_subdir, "params")
        self.assertFalse(cfg.create_session)
        self.assertFalse(cfg.download_models)

    def test_cli_colab_upload_models_dispatches(self) -> None:
        with mock.patch.object(cli, "upload_models_to_colab", return_value=0) as mocked:
            rc = cli.main(
                [
                    "colab",
                    "upload-models",
                    "alphafold3",
                    "-s",
                    "my-af3",
                    "--model-file",
                    "/tmp/af3.bin.zst",
                ]
            )
        self.assertEqual(rc, 0)
        mocked.assert_called_once_with(
            plugin="alphafold3",
            session="my-af3",
            ssh_key="~/.ssh/google_colab",
            model_files=("/tmp/af3.bin.zst",),
            model_dir="",
            model_archive="",
            model_subdir="",
        )


if __name__ == "__main__":
    unittest.main()
