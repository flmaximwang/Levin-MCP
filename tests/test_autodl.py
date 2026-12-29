"""Unit tests for levin_mcp.autodl and ``levin-mcp autodl`` CLI wiring."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levin_mcp import cli
from levin_mcp.autodl import (
    AutoDLClient,
    AutoDLDeployConfig,
    AutoDLError,
    AutoDLSSHInfo,
    DEFAULT_AUTODL_ENV_ROOT,
    DEFAULT_AUTODL_MODEL_CACHE_ROOT,
    build_autodl_tunnel_command,
    parse_ssh_command,
    resolve_autodl_token,
)
from levin_mcp.colab import build_remote_install_script, ColabDeployConfig


class AutoDLHelpersTests(unittest.TestCase):
    def test_parse_ssh_command(self) -> None:
        host, port, user = parse_ssh_command("ssh -p 34222 root@connect.westb.seetacloud.com")
        self.assertEqual((host, port, user), ("connect.westb.seetacloud.com", 34222, "root"))

    def test_parse_ssh_command_default_port(self) -> None:
        host, port, user = parse_ssh_command("ssh alice@example.com")
        self.assertEqual((host, port, user), ("example.com", 22, "alice"))

    def test_resolve_autodl_token_missing_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(AutoDLError):
                resolve_autodl_token("AUTODL_TOKEN")

    def test_client_balance_converts_milli_cny(self) -> None:
        client = AutoDLClient("tok")
        with mock.patch.object(
            client,
            "_post",
            return_value={
                "code": "Success",
                "data": {"assets": 12345, "accumulate": 67000, "voucher_balance": 2000},
            },
        ) as mocked:
            bal = client.get_balance()
        mocked.assert_called_once_with("/api/v1/dev/wallet/balance")
        self.assertAlmostEqual(bal["assets_cny"], 12.345)
        self.assertAlmostEqual(bal["accumulate_cny"], 67.0)
        self.assertAlmostEqual(bal["voucher_balance_cny"], 2.0)

    def test_client_get_ssh_info_redacts_by_default(self) -> None:
        client = AutoDLClient("tok")
        with mock.patch.object(
            client,
            "get_snapshot",
            return_value={
                "status": "running",
                "ssh_command": "ssh -p 25123 root@connect.bjb1.seetacloud.com",
                "proxy_host": "connect.bjb1.seetacloud.com",
                "root_password": "secret-password",
            },
        ):
            info = client.get_ssh_info("pro-abc")
        self.assertEqual(info.port, 25123)
        self.assertEqual(info.host, "connect.bjb1.seetacloud.com")
        self.assertNotIn("root_password", info.to_dict(include_password=False))
        self.assertEqual(info.to_dict(include_password=True)["root_password"], "secret-password")

    def test_build_autodl_tunnel_command_supports_multi_ports(self) -> None:
        target = AutoDLSSHInfo(host="connect.westb.seetacloud.com", port=34222, user="root")
        cmd = build_autodl_tunnel_command(target, ports=(8201, 8203), ssh_key="~/.ssh/id_ed25519")
        self.assertIn("-p", cmd)
        self.assertIn("34222", cmd)
        self.assertIn("8201:127.0.0.1:8201", cmd)
        self.assertIn("8203:127.0.0.1:8203", cmd)
        self.assertEqual(cmd[-1], "root@connect.westb.seetacloud.com")

    def test_remote_install_script_respects_autodl_data_disk_roots(self) -> None:
        cfg = ColabDeployConfig(plugin="protenix-v2", workspace_dir="/root/autodl-tmp/levin-work")
        script = build_remote_install_script(
            cfg,
            env_root=DEFAULT_AUTODL_ENV_ROOT,
            model_cache_root=DEFAULT_AUTODL_MODEL_CACHE_ROOT,
            archive_remote_path="/root/autodl-tmp/levin-envs/.staging/protenix-v2-release.tar.gz",
            uv_cache_dir="/root/autodl-tmp/levin-envs/.uv-cache",
            pypi_index="https://pypi.tuna.tsinghua.edu.cn/simple",
            hf_endpoint="https://hf-mirror.com",
            uv_python_downloads="never",
            system_site_packages=True,
        )
        self.assertIn('PLUGIN_BASE="/root/autodl-tmp/levin-envs/', script)
        self.assertIn('MODEL_CACHE="/root/autodl-tmp/levin-models/', script)
        self.assertIn("/root/autodl-tmp/levin-envs/.staging/protenix-v2-release.tar.gz", script)
        self.assertIn("export UV_CACHE_DIR=/root/autodl-tmp/levin-envs/.uv-cache", script)
        self.assertIn("export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple", script)
        self.assertIn("export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple", script)
        self.assertIn("export UV_PYTHON_DOWNLOADS=never", script)
        self.assertIn("export HF_ENDPOINT=https://hf-mirror.com", script)
        self.assertIn("uv venv --system-site-packages --python", script)
        self.assertIn("if ! command -v uv >/dev/null 2>&1; then", script)
        self.assertIn("python3 -m pip install --no-cache-dir -U uv", script)
        self.assertIn("curl --noproxy '*'", script)
        self.assertNotIn("network_turbo", script)

    def test_cli_normalize_keeps_autodl_subcommand(self) -> None:
        self.assertEqual(cli.normalize_argv(["autodl", "status"]), ["autodl", "status"])

    def test_cli_autodl_deploy_dispatches_defaults_on_data_disk(self) -> None:
        with mock.patch.object(cli, "deploy_to_autodl", return_value=0) as mocked:
            rc = cli.main(
                [
                    "autodl",
                    "deploy",
                    "alphafold3",
                    "--instance",
                    "pro-123",
                    "--release-archive",
                    "/tmp/alphafold3-release.tar.gz",
                    "--model-file",
                    "/tmp/af3.bin.zst",
                    "--skip-models",
                ]
            )
        self.assertEqual(rc, 0)
        mocked.assert_called_once()
        cfg = mocked.call_args.args[0]
        self.assertIsInstance(cfg, AutoDLDeployConfig)
        self.assertEqual(cfg.plugin, "alphafold3")
        self.assertEqual(cfg.instance_uuid, "pro-123")
        self.assertEqual(cfg.env_root, "/root/autodl-tmp/levin-envs")
        self.assertEqual(cfg.model_cache_root, "/root/autodl-tmp/levin-models")
        self.assertEqual(cfg.model_files, ("/tmp/af3.bin.zst",))
        self.assertFalse(cfg.download_models)

    def test_client_create_instance_sends_image_uuid_and_cuda_from(self) -> None:
        client = AutoDLClient("tok")
        with mock.patch.object(client, "_post", return_value={"code": "Success", "data": "pro-img"}) as mocked:
            uid = client.create_instance(
                gpu_spec_uuid="pro6000-p",
                image_uuid="base-image-ec1e9vdbd3",
                cuda_v_from=128,
                instance_name="levin-protenix-p1000",
            )
        self.assertEqual(uid, "pro-img")
        mocked.assert_called_once_with(
            "/api/v1/dev/instance/pro/create",
            {
                "req_gpu_amount": 1,
                "expand_system_disk_by_gb": 0,
                "gpu_spec_uuid": "pro6000-p",
                "image_uuid": "base-image-ec1e9vdbd3",
                "cuda_v_from": 128,
                "instance_name": "levin-protenix-p1000",
            },
        )
        with self.assertRaises(AutoDLError):
            client.create_instance(gpu_spec_uuid="pro6000-p")

    def test_client_get_snapshot_uses_get_query_param(self) -> None:
        client = AutoDLClient("tok")
        with mock.patch.object(
            client,
            "_request",
            return_value={"code": "Success", "data": {"status": "running"}},
        ) as mocked:
            snap = client.get_snapshot("pro-abc")
        mocked.assert_called_once_with("GET", "/api/v1/dev/instance/pro/snapshot?instance_uuid=pro-abc")
        self.assertEqual(snap["status"], "running")

    def test_cli_autodl_specs_outputs_verified_base_image(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli.main(["autodl", "specs", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        img_ids = {item["image_uuid"] for item in data["base_images"]}
        spec_ids = {item["gpu_spec_uuid"] for item in data["gpu_specs"]}
        self.assertIn("base-image-ec1e9vdbd3", img_ids)
        self.assertIn("pro6000-p", spec_ids)

    def test_cli_autodl_create_and_power_ops(self) -> None:
        fake_client = mock.MagicMock()
        fake_client.create_instance.return_value = "pro-new"
        fake_client.list_private_images.return_value = [{"image_uuid": "image-123", "image_name": "levin-base"}]
        with mock.patch.object(cli, "resolve_autodl_token", return_value="tok"), mock.patch.object(
            cli, "AutoDLClient", return_value=fake_client
        ):
            self.assertEqual(cli.main(["autodl", "images"]), 0)
            self.assertEqual(
                cli.main(
                    [
                        "autodl",
                        "create",
                        "--gpu-spec",
                        "pro6000-p",
                        "--image",
                        "base-image-ec1e9vdbd3",
                        "--cuda-from",
                        "128",
                        "--dc",
                        "westDC3",
                    ]
                ),
                0,
            )
            self.assertEqual(cli.main(["autodl", "start", "pro-new"]), 0)
            self.assertEqual(cli.main(["autodl", "stop", "pro-new"]), 0)
            self.assertEqual(cli.main(["autodl", "release", "pro-new", "--stop-first"]), 0)
        fake_client.list_private_images.assert_called_once()
        fake_client.create_instance.assert_called_once_with(
            gpu_spec_uuid="pro6000-p",
            image_uuid="base-image-ec1e9vdbd3",
            cuda_v_from=128,
            application_uuid="",
            application_version="latest",
            req_gpu_amount=1,
            expand_system_disk_by_gb=0,
            data_center_list=["westDC3"],
            instance_name="",
            start_command="",
        )
        fake_client.power_on.assert_called_once_with("pro-new", payload="gpu", start_command="")
        self.assertEqual(fake_client.power_off.call_count, 2)
        fake_client.release.assert_called_once_with("pro-new")


if __name__ == "__main__":
    unittest.main()
