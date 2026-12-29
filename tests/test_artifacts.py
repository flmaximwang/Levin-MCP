"""Unit and integration tests for pull, push, status, and HTTP artifact server."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from levin_mcp.artifacts import (
    ArtifactError,
    ArtifactSecurityError,
    ArtifactServerConfig,
    HttpArtifactClient,
    _extract_tar_safely,
    _parse_nvidia_smi_gpus,
    _parse_nvidia_smi_procs,
    _parse_rsync_list_output,
    _REMOTE_LIST_FILES_PROBE,
    _REMOTE_STATUS_PROBE,
    _scan_active_jobs,
    build_rsync_argv,
    build_rsync_push_argv,
    build_scp_argv,
    build_scp_push_argv,
    build_ssh_status_argv,
    create_artifact_server,
    extract_status_info,
    fetch_via_ssh,
    format_status_report,
    has_glob,
    matches_filters,
    push_via_ssh,
    safe_local_relpath,
    split_remote_glob,
    status_via_ssh,
    validate_remote_path,
)
from levin_mcp.cli import main as cli_main
from levin_mcp.config import (
    ArtifactCLIOverrides,
    redact_toml_secrets,
    resolve_artifact_target,
)


class ArtifactConfigTests(unittest.TestCase):
    def test_auto_transport_defaults_to_ssh_and_switches_to_http_when_configured(self) -> None:
        t_ssh = resolve_artifact_target(env={}, config_data={"host": "10.0.0.5", "ssh_user": "bio"})
        self.assertEqual(t_ssh.via, "ssh")
        self.assertEqual(t_ssh.ssh_host, "10.0.0.5")
        self.assertEqual(t_ssh.ssh_user, "bio")
        self.assertEqual(t_ssh.artifact_url, "http://10.0.0.5:8220")

        t_http = resolve_artifact_target(
            env={},
            config_data={
                "host": "10.0.0.5",
                "artifact_url": "http://10.0.0.5:9220/",
                "token": "shared-tok",
            },
        )
        self.assertEqual(t_http.via, "http")
        self.assertEqual(t_http.artifact_url, "http://10.0.0.5:9220")
        self.assertEqual(t_http.artifact_token, "shared-tok")

        t_override = resolve_artifact_target(
            cli=ArtifactCLIOverrides(
                via="ssh",
                artifact_token_env="ART_TOK",
                ssh_host="jump.internal",
                ssh_port=2222,
            ),
            env={"ART_TOK": "art-secret"},
            config_data={"artifact_url": "http://10.0.0.5:9220", "token": "shared-tok"},
        )
        self.assertEqual(t_override.via, "ssh")
        self.assertEqual(t_override.artifact_token, "art-secret")
        self.assertEqual(t_override.ssh_host, "jump.internal")
        self.assertEqual(t_override.ssh_port, 2222)

    def test_redact_artifact_token(self) -> None:
        raw = 'artifact_token = "super-secret"\nartifact_token_env = "SAFE_ENV"\ntoken = "mcp-secret"\n'
        redacted = redact_toml_secrets(raw)
        self.assertNotIn("super-secret", redacted)
        self.assertNotIn("mcp-secret", redacted)
        self.assertIn('artifact_token = "<redacted>"', redacted)
        self.assertIn('token = "<redacted>"', redacted)
        self.assertIn('artifact_token_env = "SAFE_ENV"', redacted)


class PathSafetyAndStatusTests(unittest.TestCase):
    def test_validate_remote_path_and_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            allowed = base / "allowed"
            outside = base / "outside"
            (allowed / "job1").mkdir(parents=True)
            outside.mkdir(parents=True)
            (outside / "secret.txt").write_text("nope", encoding="utf-8")
            link = allowed / "escape_link"
            link.symlink_to(outside / "secret.txt")

            resolved, root = validate_remote_path(str(allowed / "job1"), [allowed])
            self.assertEqual(resolved, (allowed / "job1").resolve())
            self.assertEqual(root, allowed.resolve())

            with self.assertRaises(ArtifactSecurityError):
                validate_remote_path("relative/path", [allowed])
            with self.assertRaises(ArtifactSecurityError):
                validate_remote_path(str(allowed / ".." / "outside" / "secret.txt"), [allowed])
            with self.assertRaises(ArtifactSecurityError):
                validate_remote_path(str(link), [allowed])

    def test_safe_local_relpath(self) -> None:
        self.assertEqual(safe_local_relpath("sub/model.cif").as_posix(), "sub/model.cif")
        self.assertEqual(safe_local_relpath("./model.cif").as_posix(), "model.cif")
        for bad in ("", "/etc/passwd", "../evil", "a/../../b", "C:/Windows/System32", "a\x00b"):
            with self.assertRaises(ArtifactSecurityError, msg=f"Should reject {bad!r}"):
                safe_local_relpath(bad)

    def test_extract_tar_safely_rejects_traversal_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "out"

            buf_traversal = io.BytesIO()
            with tarfile.open(fileobj=buf_traversal, mode="w:gz") as tf:
                info = tarfile.TarInfo(name="../evil.txt")
                data = b"pwn"
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            buf_traversal.seek(0)
            with self.assertRaises(ArtifactSecurityError):
                _extract_tar_safely(buf_traversal, dest)

            buf_sym = io.BytesIO()
            with tarfile.open(fileobj=buf_sym, mode="w:gz") as tf:
                info = tarfile.TarInfo(name="link.txt")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            buf_sym.seek(0)
            with self.assertRaises(ArtifactSecurityError):
                _extract_tar_safely(buf_sym, dest)

    def test_extract_status_info(self) -> None:
        s1 = extract_status_info({"job_id": "j-1", "status": "completed", "output_dir": "/srv/out/j-1"})
        self.assertEqual(s1.output_dir, "/srv/out/j-1")
        self.assertEqual(s1.job_id, "j-1")
        self.assertEqual(s1.status, "completed")
        self.assertFalse(s1.is_incomplete_or_failed)

        s2 = extract_status_info({"result": {"state": "running", "outputDir": "/srv/out/j-2"}})
        self.assertEqual(s2.output_dir, "/srv/out/j-2")
        self.assertTrue(s2.is_incomplete_or_failed)

        with self.assertRaises(ArtifactError):
            extract_status_info({"status": "completed"})

    def test_matches_filters(self) -> None:
        self.assertTrue(matches_filters("sub/model.cif", include=["*.cif"]))
        self.assertFalse(matches_filters("sub/summary.json", include=["*.cif"]))
        self.assertFalse(matches_filters("logs/run.log", exclude=["*.log"]))
        self.assertTrue(matches_filters("sub/model.cif", include=["*.cif", "*.json"], exclude=["debug*.json"]))

    def test_parse_nvidia_smi_and_format_status(self) -> None:
        gpus = _parse_nvidia_smi_gpus(
            "0, NVIDIA GeForce RTX 4090 D, 19456, 24564, 5108, 92, 65, 71, 310.5, 425.0\n"
        )
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 4090 D")
        self.assertAlmostEqual(gpus[0]["memory_used_percent"], 79.2, places=1)
        self.assertEqual(gpus[0]["utilization_gpu_percent"], 92.0)

        procs = _parse_nvidia_smi_procs("12345, python, 18200\n")
        self.assertEqual(procs, [{"pid": 12345, "process_name": "python", "used_memory_mb": 18200.0}])

        report = {
            "hostname": "gpu-box",
            "gpus": gpus,
            "cpu": {"cores": 32, "load_1m": 4.2, "load_5m": 3.1, "load_15m": 2.0},
            "memory": {
                "total_bytes": 128 * 1024**3,
                "used_bytes": 40 * 1024**3,
                "available_bytes": 88 * 1024**3,
                "used_percent": 31.3,
            },
            "disks": [
                {
                    "path": "/",
                    "total_bytes": 1000 * 1024**3,
                    "used_bytes": 400 * 1024**3,
                    "free_bytes": 600 * 1024**3,
                    "used_percent": 40.0,
                }
            ],
            "active_jobs": [
                {"plugin": "alphafold3", "job_id": "af3-run-9", "status": "running", "output_dir": "/srv/out/af3-run-9"}
            ],
            "running_processes": [
                {"pid": 12345, "cpu_percent": 98.0, "mem_percent": 12.0, "elapsed": "04:12", "gpu_memory_mb": 18200.0, "command": "python mcp/runner/server.py"}
            ],
            "warnings": ["GPU 0 low free VRAM: 5108 MB free"],
        }
        rendered = format_status_report(report, via="http:http://127.0.0.1:8220")
        self.assertIn("RTX 4090 D", rendered)
        self.assertIn("af3-run-9", rendered)
        self.assertIn("VRAM=18200MB", rendered)
        self.assertIn("low free VRAM", rendered)

    def test_scan_active_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "runtime"
            jdir.mkdir(parents=True)
            (jdir / "job_active.json").write_text(
                json.dumps({"plugin": "bioemu2", "job_id": "b-1", "status": "running", "output_dir": "/srv/out/b-1"}),
                encoding="utf-8",
            )
            (jdir / "job_done.json").write_text(
                json.dumps({"plugin": "bioemu2", "job_id": "b-0", "status": "completed"}),
                encoding="utf-8",
            )
            jobs = _scan_active_jobs([jdir])
            self.assertEqual([j["job_id"] for j in jobs], ["b-1"])
            self.assertEqual(jobs[0]["plugin"], "bioemu2")


class HttpArtifactServerAndClientTests(unittest.TestCase):
    def test_server_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ArtifactError):
                create_artifact_server(ArtifactServerConfig(allowed_roots=(Path(td),), bind="0.0.0.0", port=0))
            # allow_write without upload_roots must fail fast
            with self.assertRaises(ArtifactError):
                create_artifact_server(
                    ArtifactServerConfig(allowed_roots=(Path(td),), bind="127.0.0.1", port=0, allow_write=True)
                )

    def test_end_to_end_pull_status_and_readonly_write_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "outputs"
            outside = Path(td) / "outside"
            job_dir = root / "af3-job-42"
            (job_dir / "models").mkdir(parents=True)
            outside.mkdir(parents=True)
            (outside / "secret.txt").write_text("top-secret", encoding="utf-8")
            (job_dir / "summary_confidence.json").write_text('{"iptm": 0.88}', encoding="utf-8")
            (job_dir / "models" / "ranked_0.cif").write_text("data_model\n", encoding="utf-8")
            (job_dir / "run.log").write_text("ok\n", encoding="utf-8")
            (job_dir / "evil_link.txt").symlink_to(outside / "secret.txt")
            (job_dir / "active.json").write_text(
                json.dumps({"plugin": "alphafold3", "job_id": "af3-live-1", "status": "running"}),
                encoding="utf-8",
            )

            art_server = create_artifact_server(
                ArtifactServerConfig(
                    allowed_roots=(root,),
                    bind="127.0.0.1",
                    port=0,
                    auth_token="art-tok-123",
                    allowed_hosts=("127.0.0.1:*", "localhost:*"),
                    job_dirs=(root,),
                )
            )
            art_port = art_server.server_address[1]
            threading.Thread(target=art_server.serve_forever, daemon=True).start()

            class MockMCPHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    method = req.get("method")
                    if method == "initialize":
                        body = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {
                                    "protocolVersion": "2025-11-25",
                                    "serverInfo": {"name": "alphafold3", "version": "1.0.0"},
                                },
                            }
                        ).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)
                    elif method == "notifications/initialized":
                        self.send_response(202)
                        self.end_headers()
                    elif method == "tools/call":
                        args_in = req["params"].get("arguments", {})
                        body = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {
                                    "structuredContent": {
                                        "job_id": args_in.get("job_id"),
                                        "status": "completed",
                                        "output_dir": str(job_dir),
                                    }
                                },
                            }
                        ).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)

            mcp_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockMCPHandler)
            mcp_port = mcp_server.server_address[1]
            threading.Thread(target=mcp_server.serve_forever, daemon=True).start()

            try:
                base_url = f"http://127.0.0.1:{art_port}"
                client = HttpArtifactClient(base_url, token="art-tok-123")
                health = client.health()
                self.assertTrue(health["ok"])
                self.assertFalse(health["write_enabled"])

                # Auth failures
                with self.assertRaises(ArtifactError) as ctx_401:
                    HttpArtifactClient(base_url).list_files(str(job_dir))
                self.assertEqual(ctx_401.exception.status, 401)
                with self.assertRaises(ArtifactError) as ctx_403:
                    HttpArtifactClient(base_url, token="wrong").list_files(str(job_dir))
                self.assertEqual(ctx_403.exception.status, 403)

                # Status endpoint via CLI
                st_buf = io.StringIO()
                with contextlib.redirect_stdout(st_buf):
                    rc_st = cli_main(
                        [
                            "status",
                            "--via",
                            "http",
                            "--artifact-url",
                            base_url,
                            "--artifact-token",
                            "art-tok-123",
                            "--json",
                        ]
                    )
                self.assertEqual(rc_st, 0)
                st_data = json.loads(st_buf.getvalue())
                self.assertTrue(st_data["ok"])
                self.assertIn("cpu", st_data)
                self.assertIn("memory", st_data)
                self.assertEqual([j["job_id"] for j in st_data["active_jobs"]], ["af3-live-1"])

                # Outside root rejected + symlink skipped
                with self.assertRaises(ArtifactError) as ctx_escape:
                    client.list_files(str(outside))
                self.assertEqual(ctx_escape.exception.status, 403)
                files, is_file, skipped, truncated = client.list_files(str(job_dir))
                self.assertFalse(is_file)
                self.assertFalse(truncated)
                self.assertEqual(skipped, 1)
                self.assertIn("summary_confidence.json", [f.path for f in files])

                # Read-only server rejects PUT/POST with 405
                for meth in ("PUT", "POST"):
                    req = urllib.request.Request(
                        f"{base_url}/v1/file?path={root}/x",
                        method=meth,
                        headers={"Authorization": "Bearer art-tok-123"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_405:
                        urllib.request.urlopen(req)
                    self.assertEqual(ctx_405.exception.code, 405)

                # CLI: pull via plugin + job_id (predict_structure_status -> /v1/archive)
                cli_dest = Path(td) / "cli-out"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "pull",
                            "alphafold3",
                            "af3-job-42",
                            "--url",
                            f"http://127.0.0.1:{mcp_port}/mcp",
                            "--via",
                            "http",
                            "--artifact-url",
                            base_url,
                            "--artifact-token",
                            "art-tok-123",
                            "-o",
                            str(cli_dest),
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["ok"])
                self.assertEqual(parsed["job_id"], "af3-job-42")
                self.assertTrue((cli_dest / "summary_confidence.json").is_file())
                self.assertTrue((cli_dest / "models" / "ranked_0.cif").is_file())
                self.assertFalse((cli_dest / "evil_link.txt").exists())

                # CLI: pull --from-json --print-path with raw MCP envelope
                status_file = Path(td) / "status.json"
                status_file.write_text(
                    json.dumps(
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps({"status": "completed", "output_dir": str(job_dir)}),
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli_main(["pull", "--from-json", str(status_file), "--print-path"])
                self.assertEqual(rc2, 0)
                self.assertEqual(buf2.getvalue().strip(), str(job_dir))
            finally:
                art_server.shutdown()
                art_server.server_close()
                mcp_server.shutdown()
                mcp_server.server_close()

    def test_http_push_with_allow_write_and_upload_roots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            read_root = Path(td) / "outputs"
            upload_root = Path(td) / "workspaces"
            local_ws = Path(td) / "local-ws"
            read_root.mkdir()
            upload_root.mkdir()
            (local_ws / "seqs").mkdir(parents=True)
            (local_ws / "input.cif").write_text("data_in\n", encoding="utf-8")
            (local_ws / "seqs" / "a.fasta").write_text(">a\nACDE\n", encoding="utf-8")

            server = create_artifact_server(
                ArtifactServerConfig(
                    allowed_roots=(read_root,),
                    upload_roots=(upload_root,),
                    allow_write=True,
                    max_upload_bytes=1024,
                    bind="127.0.0.1",
                    port=0,
                    auth_token="rw-tok",
                )
            )
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                client = HttpArtifactClient(base_url, token="rw-tok")
                self.assertTrue(client.health()["write_enabled"])

                # Uploading outside upload_root (even inside read_root!) is blocked
                with self.assertRaises(ArtifactError) as ctx_403:
                    client.push(local_ws / "input.cif", str(read_root / "nope.cif"))
                self.assertEqual(ctx_403.exception.status, 403)

                # CLI push single file
                remote_file = upload_root / "job-1" / "input.cif"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "push",
                            str(local_ws / "input.cif"),
                            str(remote_file),
                            "--via",
                            "http",
                            "--artifact-url",
                            base_url,
                            "--artifact-token",
                            "rw-tok",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(remote_file.read_text(encoding="utf-8"), "data_in\n")

                # CLI push directory via POST /v1/archive
                remote_dir = upload_root / "job-2"
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli_main(
                        [
                            "push",
                            str(local_ws),
                            str(remote_dir),
                            "--via",
                            "http",
                            "--artifact-url",
                            base_url,
                            "--artifact-token",
                            "rw-tok",
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                self.assertTrue((remote_dir / "input.cif").is_file())
                self.assertTrue((remote_dir / "seqs" / "a.fasta").is_file())

                # Oversized upload rejected with 413
                big = Path(td) / "big.bin"
                big.write_bytes(b"x" * 2048)
                with self.assertRaises(ArtifactError) as ctx_413:
                    client.push(big, str(upload_root / "big.bin"))
                self.assertEqual(ctx_413.exception.status, 413)
            finally:
                server.shutdown()
                server.server_close()


class SshTransferAndStatusTests(unittest.TestCase):
    def test_build_rsync_and_scp_argv_pull_and_push(self) -> None:
        r_pull = build_rsync_argv(
            "/srv/outputs/job 1",
            "./out/",
            host="10.0.0.5",
            user="bio",
            port=2222,
            key="/tmp/id_ed25519",
            include=["*.cif"],
            exclude=["tmp_*"],
            dry_run=True,
        )
        self.assertEqual(r_pull[:3], ["rsync", "-az", "--dry-run"])
        self.assertIn("ssh -p 2222 -i /tmp/id_ed25519", r_pull)
        self.assertEqual(r_pull[-2], "bio@10.0.0.5:'/srv/outputs/job 1/'")

        r_push = build_rsync_push_argv(
            "./ws",
            "/srv/workspaces/job 1",
            host="10.0.0.5",
            user="bio",
            port=2222,
            key="/tmp/id_ed25519",
            exclude=["*.tmp"],
            dry_run=True,
            is_dir=True,
        )
        self.assertEqual(r_push[-2], "./ws/")
        self.assertEqual(r_push[-1], "bio@10.0.0.5:'/srv/workspaces/job 1/'")

        s_pull = build_scp_argv("/srv/out/job1", "./out", host="10.0.0.5", user="bio", port=2222)
        self.assertEqual(s_pull, ["scp", "-r", "-P", "2222", "bio@10.0.0.5:/srv/out/job1", "./out"])
        s_push = build_scp_push_argv("./ws", "/srv/ws/job1", host="10.0.0.5", user="bio", port=2222)
        self.assertEqual(s_push, ["scp", "-r", "-P", "2222", "./ws", "bio@10.0.0.5:/srv/ws/job1"])

    def test_remote_status_probe_runs_locally_and_returns_valid_json(self) -> None:
        # Execute the exact probe script sent over SSH against the local interpreter
        proc = subprocess.run(
            [sys.executable, "-"],
            input=_REMOTE_STATUS_PROBE,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertIn("cpu", data)
        self.assertIn("memory", data)
        self.assertIn("disks", data)
        self.assertIn("active_jobs", data)
        self.assertIn("running_processes", data)

    def test_status_via_ssh_and_push_via_ssh_dry_run(self) -> None:
        argv = build_ssh_status_argv(host="10.0.0.5", user="bio", port=2222, disk_paths=["/data"])
        self.assertEqual(argv[:4], ["ssh", "-p", "2222", "bio@10.0.0.5"])
        self.assertIn("python3 -", argv[-1])

        fake_report = {"ok": True, "hostname": "gpu01", "gpus": [], "cpu": {"cores": 8}, "memory": {}, "disks": [], "active_jobs": [], "running_processes": [], "warnings": []}
        with mock.patch(
            "levin_mcp.artifacts.subprocess.run",
            return_value=subprocess.CompletedProcess(argv, 0, json.dumps(fake_report), ""),
        ):
            res = status_via_ssh(host="10.0.0.5", user="bio", port=2222)
        self.assertEqual(res["hostname"], "gpu01")

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "in.cif"
            f.write_text("data_x\n", encoding="utf-8")
            with mock.patch("levin_mcp.artifacts.choose_ssh_tool", return_value="rsync"):
                dry = push_via_ssh(f, "/srv/ws/in.cif", host="10.0.0.5", user="bio", dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.via, "ssh:rsync")
            self.assertEqual(dry.total_bytes, 7)

    def test_parse_rsync_list_output(self) -> None:
        sample = "\n".join(
            [
                "drwxr-xr-x          4,096 2026/12/29 10:00:00 .",
                "-rw-r--r--          1,234 2026/12/29 10:00:01 summary.json",
                "drwxr-xr-x          4,096 2026/12/29 10:00:00 models",
                "-rw-r--r--         56,789 2026/12/29 10:00:02 models/ranked_0.cif",
            ]
        )
        entries = _parse_rsync_list_output(sample)
        self.assertEqual([(e.path, e.size) for e in entries], [("summary.json", 1234), ("models/ranked_0.cif", 56789)])

    def test_fetch_via_ssh_scp_staged_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "dest"
            with mock.patch("levin_mcp.artifacts.choose_ssh_tool", return_value="scp"):
                def fake_scp(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                    staged = Path(argv[-1])
                    (staged / "models").mkdir(parents=True)
                    (staged / "models" / "a.cif").write_text("cif", encoding="utf-8")
                    (staged / "meta.json").write_text("{}", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, "", "")

                with mock.patch("levin_mcp.artifacts.subprocess.run", side_effect=fake_scp):
                    res = fetch_via_ssh("/srv/out/job1", dest, host="10.0.0.5", user="bio")
                self.assertEqual(res.via, "ssh:scp")
                self.assertTrue((dest / "meta.json").is_file())
                self.assertTrue((dest / "models" / "a.cif").is_file())

    def test_artifact_systemd_template(self) -> None:
        unit = (REPO_ROOT / "deploy" / "systemd" / "levin-mcp-artifacts.service").read_text(encoding="utf-8")
        self.assertIn("levin-mcp serve-artifacts", unit)
        self.assertIn("UnsetEnvironment=", unit)
        self.assertIn("artifacts.env", unit)

    def test_split_remote_glob_and_rsync_glob_argv(self) -> None:
        self.assertTrue(has_glob("/srv/out/*.cif"))
        self.assertFalse(has_glob("/srv/out/job-1"))
        self.assertEqual(split_remote_glob("/srv/out/*.cif"), ("/srv/out", "*.cif"))
        self.assertEqual(split_remote_glob("/srv/out/models/*.cif"), ("/srv/out/models", "*.cif"))
        self.assertEqual(split_remote_glob("/srv/out/job-*/*.json"), ("/srv/out", "job-*/*.json"))
        self.assertEqual(split_remote_glob("/srv/out/job-*"), ("/srv/out", "job-*"))
        self.assertEqual(split_remote_glob("*.cif"), (".", "*.cif"))

        argv = build_rsync_argv(
            "/srv/out",
            "./jobs/",
            host="10.0.0.5",
            user="bio",
            glob_pattern="job-*",
            exclude=["*.log"],
        )
        self.assertIn("--prune-empty-dirs", argv)
        # --exclude MUST appear before --include so excludes take precedence in rsync
        self.assertLess(argv.index("--exclude"), argv.index("--include"))
        self.assertEqual(argv[-3], "--exclude=*")

        # Real local rsync filter verification (no SSH needed)
        if shutil.which("rsync"):
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "src"
                (src / "job-1").mkdir(parents=True)
                (src / "job-2").mkdir(parents=True)
                (src / "other").mkdir(parents=True)
                (src / "top.cif").write_text("top", encoding="utf-8")
                (src / "top.txt").write_text("txt", encoding="utf-8")
                (src / "job-1" / "model.cif").write_text("m1", encoding="utf-8")
                (src / "job-1" / "debug.log").write_text("log", encoding="utf-8")
                (src / "job-2" / "summary.json").write_text("{}", encoding="utf-8")
                (src / "other" / "skip.cif").write_text("skip", encoding="utf-8")

                # 1) Top-level glob: *.cif (must NOT pull job-1/model.cif or other/skip.cif)
                dst1 = Path(td) / "dst1"
                dst1.mkdir()
                cmd1 = build_rsync_argv(str(src), f"{dst1}/", host="h", glob_pattern="*.cif")
                # Replace remote host:path with local path for direct rsync verification
                cmd1[-2] = f"{src}/"
                r1 = subprocess.run(cmd1, capture_output=True, text=True, check=False)
                self.assertEqual(r1.returncode, 0, r1.stderr)
                self.assertTrue((dst1 / "top.cif").is_file())
                self.assertFalse((dst1 / "top.txt").exists())
                self.assertFalse((dst1 / "job-1").exists())

                # 2) Directory glob + exclude: job-* excluding *.log
                dst2 = Path(td) / "dst2"
                dst2.mkdir()
                cmd2 = build_rsync_argv(str(src), f"{dst2}/", host="h", glob_pattern="job-*", exclude=["*.log"])
                cmd2[-2] = f"{src}/"
                r2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
                self.assertEqual(r2.returncode, 0, r2.stderr)
                self.assertTrue((dst2 / "job-1" / "model.cif").is_file())
                self.assertTrue((dst2 / "job-2" / "summary.json").is_file())
                self.assertFalse((dst2 / "job-1" / "debug.log").exists())
                self.assertFalse((dst2 / "other").exists())

    def test_remote_list_files_probe_and_scp_glob_pull(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            (src / "job-1").mkdir(parents=True)
            (src / "job-2").mkdir(parents=True)
            (src / "other").mkdir(parents=True)
            (src / "top.cif").write_text("top", encoding="utf-8")
            (src / "job-1" / "a.cif").write_text("a1", encoding="utf-8")
            (src / "job-1" / "b.log").write_text("lg", encoding="utf-8")
            (src / "job-2" / "c.json").write_text("{}", encoding="utf-8")
            (src / "other" / "skip.cif").write_text("sk", encoding="utf-8")

            # Run _REMOTE_LIST_FILES_PROBE locally for glob "job-*" excluding *.log
            env = {
                **os.environ,
                "LEVIN_LIST_CFG": json.dumps(
                    {
                        "path": f"{src}/job-*",
                        "include": [],
                        "exclude": ["*.log"],
                        "base_dir": str(src),
                    }
                ),
            }
            proc = subprocess.run(
                [sys.executable, "-"],
                input=_REMOTE_LIST_FILES_PROBE,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            rels = sorted(item["path"] for item in payload["files"])
            self.assertEqual(rels, ["job-1/a.cif", "job-2/c.json"])

            # Verify scp glob pull preserves relative paths via mocked list_via_ssh + subprocess
            dest = Path(td) / "scp-out"
            from levin_mcp.artifacts import RemoteFileEntry

            matched_entries = [
                (RemoteFileEntry(path="job-1/a.cif", size=2), f"{src}/job-1/a.cif"),
                (RemoteFileEntry(path="job-2/c.json", size=2), f"{src}/job-2/c.json"),
            ]
            with (
                mock.patch("levin_mcp.artifacts.choose_ssh_tool", return_value="scp"),
                mock.patch("levin_mcp.artifacts.list_via_ssh", return_value=matched_entries),
                mock.patch(
                    "levin_mcp.artifacts.subprocess.run",
                    side_effect=lambda argv, **kw: (
                        Path(argv[-1]).write_text("ok", encoding="utf-8") and None
                        or subprocess.CompletedProcess(argv, 0, "", "")
                    ),
                ),
            ):
                res = fetch_via_ssh(f"{src}/job-*", dest, host="10.0.0.5", user="bio", exclude=["*.log"])
            self.assertEqual(res.via, "ssh:scp")
            self.assertTrue((dest / "job-1" / "a.cif").is_file())
            self.assertTrue((dest / "job-2" / "c.json").is_file())

    def test_cli_pull_multiple_paths_and_repeatable_file(self) -> None:
        with mock.patch("levin_mcp.artifacts.choose_ssh_tool", return_value="rsync"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "pull",
                        "/srv/out/*.cif",
                        "/srv/out/*.json",
                        "-o",
                        "./local-out",
                        "--host",
                        "10.0.0.5",
                        "--ssh-user",
                        "bio",
                        "--dry-run",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(len(data["command"]), 2)
            self.assertIn("*.cif", data["command"][0])
            self.assertIn("*.json", data["command"][1])

            status_buf = io.StringIO()
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "status.json"
                sf.write_text(json.dumps({"output_dir": "/srv/out/job-9"}), encoding="utf-8")
                with contextlib.redirect_stdout(status_buf):
                    rc2 = cli_main(
                        [
                            "pull",
                            "--from-json",
                            str(sf),
                            "--file",
                            "model.cif",
                            "--file",
                            "summary_confidence.json",
                            "--print-path",
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                p2 = json.loads(status_buf.getvalue())
                self.assertEqual(
                    p2["remote_path"],
                    ["/srv/out/job-9/model.cif", "/srv/out/job-9/summary_confidence.json"],
                )


if __name__ == "__main__":
    unittest.main()
