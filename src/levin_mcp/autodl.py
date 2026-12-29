"""AutoDL official OpenAPI client and native SSH deployment helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .colab import (
    ColabDeployConfig,
    ColabError,
    STREAM_CHUNK_BYTES,
    _download_models_via_mcp,
    _require_binaries,
    _validate_local_model_inputs,
    _validate_relative_subdir,
    _wait_for_proxy,
    build_remote_install_script,
    inspect_release_archive,
)
from .plugins import get_plugin
from .rpc import MCPError

DEFAULT_AUTODL_API_BASE = "https://api.autodl.com"
DEFAULT_AUTODL_TOKEN_ENV = "AUTODL_TOKEN"
DEFAULT_AUTODL_ENV_ROOT = "/root/autodl-tmp/levin-envs"
DEFAULT_AUTODL_MODEL_CACHE_ROOT = "/root/autodl-tmp/levin-models"
DEFAULT_AUTODL_WORKSPACE_DIR = "/root/autodl-tmp/levin-work"
DEFAULT_AUTODL_SSH_USER = "root"
DEFAULT_AUTODL_SSH_PORT = 22
DEFAULT_AUTODL_PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEFAULT_AUTODL_HF_ENDPOINT = "https://hf-mirror.com"

# Verified entries from AutoDL official Pro/deployment OpenAPI docs.
# AutoDL does not expose a public-image or GPU-spec listing endpoint on api.autodl.com.
AUTODL_BASE_IMAGES: tuple[dict[str, Any], ...] = (
    {
        "image_uuid": "base-image-ec1e9vdbd3",
        "framework": "PyTorch",
        "label": "cuda12.8-cudnn-devel-ubuntu22.04-py312-torch2.8.0",
        "cuda_v_from": 128,
        "recommended": True,
    },
    {
        "image_uuid": "base-image-l2t43iu6uk",
        "framework": "PyTorch",
        "label": "cuda11.8-cudnn8-devel-ubuntu20.04-py38-torch2.0.0",
        "cuda_v_from": 118,
        "recommended": False,
    },
    {
        "image_uuid": "base-image-l2843iu23k",
        "framework": "TensorRT",
        "label": "cuda11.8-cudnn8-devel-ubuntu20.04-py38-trt8.5.1",
        "cuda_v_from": 118,
        "recommended": False,
    },
    {
        "image_uuid": "base-image-mbr2n4urrc",
        "framework": "Miniconda",
        "label": "cuda11.6-cudnn8-devel-ubuntu20.04-py38",
        "cuda_v_from": 116,
        "recommended": False,
    },
    {
        "image_uuid": "base-image-l374uiucui",
        "framework": "PyTorch",
        "label": "cuda11.3-cudnn8-devel-ubuntu20.04-py38-torch1.11.0",
        "cuda_v_from": 113,
        "recommended": False,
    },
    {
        "image_uuid": "base-image-u9r24vthlk",
        "framework": "PyTorch",
        "label": "cuda11.3-cudnn8-devel-ubuntu20.04-py38-torch1.10.0",
        "cuda_v_from": 113,
        "recommended": False,
    },
    {
        "image_uuid": "base-image-12be412037",
        "framework": "PyTorch",
        "label": "cuda11.1-cudnn8-devel-ubuntu18.04-py38-torch1.9.0",
        "cuda_v_from": 111,
        "recommended": False,
    },
)

AUTODL_GPU_SPECS: tuple[dict[str, str], ...] = (
    {"gpu_spec_uuid": "pro6000-p", "model": "PRO6000-96G", "tier": "性能型 (RTX PRO 6000 96 GB)"},
    {"gpu_spec_uuid": "h800", "model": "H800-80G", "tier": "通用型"},
    {"gpu_spec_uuid": "5090-p", "model": "5090-32G", "tier": "性能型 (RTX 5090 32 GB)"},
    {"gpu_spec_uuid": "v-48g", "model": "4090-48G", "tier": "通用型"},
    {"gpu_spec_uuid": "4090D", "model": "4090D", "tier": "通用型"},
    {"gpu_spec_uuid": "v-32g-p", "model": "4080(S)-32G", "tier": "性能型"},
    {"gpu_spec_uuid": "v-48g-350w", "model": "3090-48G", "tier": "通用型"},
)


def show_reference_specs(*, as_json: bool = False) -> int:
    """Print built-in reference tables of verified AutoDL base images and GPU specs."""
    if as_json:
        print(
            json.dumps(
                {"gpu_specs": list(AUTODL_GPU_SPECS), "base_images": list(AUTODL_BASE_IMAGES)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print("GPU specs (gpu_spec_uuid):")
    print(f"  {'GPU_SPEC_UUID':16s} {'MODEL':14s} {'TIER'}")
    print("  " + "-" * 58)
    for spec in AUTODL_GPU_SPECS:
        print(f"  {spec['gpu_spec_uuid']:16s} {spec['model']:14s} {spec['tier']}")
    print("\nPublic base images (image_uuid):")
    print(f"  {'IMAGE_UUID':24s} {'CUDA':5s} {'FRAMEWORK':10s} {'TAG'}")
    print("  " + "-" * 92)
    for img in AUTODL_BASE_IMAGES:
        mark = " *" if img["recommended"] else ""
        print(f"  {img['image_uuid']:24s} {img['cuda_v_from']:<5d} {img['framework']:10s} {img['label']}{mark}")
    print("\n* Recommended default base image for Levin-MCP.")
    print("Note: AutoDL OpenAPI has no public-image or GPU-spec list endpoint; verify newer IDs in AutoDL docs/console.")
    return 0


class AutoDLError(RuntimeError):
    """Raised when an AutoDL OpenAPI or SSH deployment operation fails."""


@dataclass(frozen=True)
class AutoDLSSHInfo:
    """Resolved SSH target for an AutoDL instance."""

    host: str
    port: int = DEFAULT_AUTODL_SSH_PORT
    user: str = DEFAULT_AUTODL_SSH_USER
    ssh_command: str = ""
    root_password: str | None = None
    instance_uuid: str = ""
    status: str = ""

    def to_dict(self, *, include_password: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "instance_uuid": self.instance_uuid,
            "status": self.status,
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "ssh_command": self.ssh_command or f"ssh -p {self.port} {self.user}@{self.host}",
        }
        if include_password and self.root_password is not None:
            payload["root_password"] = self.root_password
        return payload


@dataclass(frozen=True)
class AutoDLDeployConfig:
    """Parameters for deploying a Levin MCP plugin onto an AutoDL container over native SSH.

    Defaults place venvs, model caches, and job outputs on ``/root/autodl-tmp`` so the
    container root filesystem / private image stays well under AutoDL's free 30 GB limit.
    """

    plugin: str
    port: int | None = None
    release_archive: str = ""
    instance_uuid: str = ""
    ssh_host: str = ""
    ssh_port: int | None = None
    ssh_user: str = DEFAULT_AUTODL_SSH_USER
    ssh_key: str = ""
    env_root: str = DEFAULT_AUTODL_ENV_ROOT
    model_cache_root: str = DEFAULT_AUTODL_MODEL_CACHE_ROOT
    workspace_dir: str = DEFAULT_AUTODL_WORKSPACE_DIR
    cache_key: str = ""
    runtime_spec_hash: str = ""
    release_hash: str = ""
    plugin_version: str = ""
    download_models: bool = True
    model_files: tuple[str, ...] = ()
    model_dir: str = ""
    model_archive: str = ""
    model_subdir: str = ""
    pypi_index: str = DEFAULT_AUTODL_PYPI_INDEX
    hf_endpoint: str = DEFAULT_AUTODL_HF_ENDPOINT
    system_site_packages: bool = False
    token_env: str = DEFAULT_AUTODL_TOKEN_ENV
    api_base: str = DEFAULT_AUTODL_API_BASE

    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        return get_plugin(self.plugin).port

    def resolved_entry(self) -> str:
        return get_plugin(self.plugin).entry

    def has_local_models(self) -> bool:
        return bool(self.model_files or self.model_dir or self.model_archive)


def resolve_autodl_token(token_env: str = DEFAULT_AUTODL_TOKEN_ENV) -> str:
    """Read the AutoDL developer token from an environment variable."""
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise AutoDLError(
            f"AutoDL developer token env var {token_env!r} is not set. "
            f"Get it from AutoDL Console -> Settings -> Developer Token, then run: export {token_env}='<token>'"
        )
    return token


def parse_ssh_command(ssh_command: str) -> tuple[str, int, str]:
    """Parse ``ssh -p <port> <user>@<host>`` into ``(host, port, user)``."""
    try:
        parts = shlex.split(ssh_command)
    except ValueError as exc:
        raise AutoDLError(f"Unable to parse AutoDL ssh_command {ssh_command!r}: {exc}") from exc
    port = DEFAULT_AUTODL_SSH_PORT
    target = ""
    idx = 0
    while idx < len(parts):
        tok = parts[idx]
        if tok == "-p" and idx + 1 < len(parts):
            try:
                port = int(parts[idx + 1])
            except ValueError as exc:
                raise AutoDLError(f"Invalid port in ssh_command: {parts[idx + 1]!r}") from exc
            idx += 2
            continue
        if tok == "ssh" or tok.startswith("-"):
            idx += 1
            continue
        target = tok
        idx += 1
    if not target:
        raise AutoDLError(f"No user@host found in AutoDL ssh_command: {ssh_command!r}")
    if "@" in target:
        user, host = target.split("@", 1)
    else:
        user, host = DEFAULT_AUTODL_SSH_USER, target
    return host, port, user


class AutoDLClient:
    """Minimal stdlib client for AutoDL's official OpenAPI (``https://api.autodl.com``)."""

    def __init__(
        self,
        token: str,
        *,
        api_base: str = DEFAULT_AUTODL_API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.api_base}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": self.token,
            "User-Agent": "levin-mcp-autodl/1.0",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            raise AutoDLError(f"AutoDL API HTTP {exc.code} for {path}: {err_body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AutoDLError(f"AutoDL API request failed for {path}: {exc}") from exc

        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise AutoDLError(f"AutoDL API returned invalid JSON for {path}: {raw[:200]}") from exc
        if not isinstance(payload, dict):
            raise AutoDLError(f"AutoDL API returned unexpected payload for {path}: {payload!r}")
        if payload.get("code") not in (None, "Success", 0):
            raise AutoDLError(f"AutoDL API error ({payload.get('code')}): {payload.get('msg') or payload}")
        return payload

    def _post(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("POST", path, body or {})

    def get_balance(self) -> dict[str, Any]:
        """Call ``POST /api/v1/dev/wallet/balance`` (values divided by 1000 -> CNY)."""
        data = self._post("/api/v1/dev/wallet/balance").get("data") or {}
        assets = float(data.get("assets", 0)) / 1000.0
        accumulate = float(data.get("accumulate", 0)) / 1000.0
        voucher = float(data.get("voucher_balance", 0)) / 1000.0
        return {
            "assets_cny": assets,
            "accumulate_cny": accumulate,
            "voucher_balance_cny": voucher,
            "raw": data,
        }

    def list_instances(self, *, page_index: int = 1, page_size: int = 20) -> list[dict[str, Any]]:
        """Call ``POST /api/v1/dev/instance/pro/list``."""
        resp = self._post(
            "/api/v1/dev/instance/pro/list",
            {"page_index": page_index, "page_size": page_size},
        )
        data = resp.get("data")
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            for key in ("list", "items", "instances"):
                val = data.get(key)
                if isinstance(val, list):
                    return [item for item in val if isinstance(item, dict)]
        return []

    def list_private_images(self, *, page_index: int = 1, page_size: int = 20) -> list[dict[str, Any]]:
        """Call ``POST /api/v1/dev/image/private/list``."""
        resp = self._post(
            "/api/v1/dev/image/private/list",
            {"page_index": page_index, "page_size": page_size},
        )
        data = resp.get("data")
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            for key in ("list", "items", "images"):
                val = data.get(key)
                if isinstance(val, list):
                    return [item for item in val if isinstance(item, dict)]
        return []

    def get_snapshot(self, instance_uuid: str) -> dict[str, Any]:
        """Call ``GET /api/v1/dev/instance/pro/snapshot?instance_uuid=...``."""
        query = urllib.parse.urlencode({"instance_uuid": instance_uuid})
        resp = self._request("GET", f"/api/v1/dev/instance/pro/snapshot?{query}")
        data = resp.get("data")
        return data if isinstance(data, dict) else {}

    def get_ssh_info(self, instance_uuid: str) -> AutoDLSSHInfo:
        """Resolve SSH connection details for a running Pro instance."""
        snap = self.get_snapshot(instance_uuid)
        ssh_cmd = str(snap.get("ssh_command") or "").strip()
        host = str(snap.get("proxy_host") or "").strip()
        port_raw = snap.get("ssh_port")
        port = int(port_raw) if port_raw not in (None, "") else DEFAULT_AUTODL_SSH_PORT
        user = DEFAULT_AUTODL_SSH_USER
        if ssh_cmd:
            parsed_host, parsed_port, parsed_user = parse_ssh_command(ssh_cmd)
            host = host or parsed_host
            if port_raw in (None, ""):
                port = parsed_port
            user = parsed_user
        if not host:
            raise AutoDLError(
                f"Instance {instance_uuid!r} did not return SSH connection details "
                f"(status={snap.get('status')!r}). Ensure the instance is running."
            )
        return AutoDLSSHInfo(
            host=host,
            port=port,
            user=user,
            ssh_command=ssh_cmd,
            root_password=snap.get("root_password"),
            instance_uuid=instance_uuid,
            status=str(snap.get("status") or ""),
        )

    def create_instance(
        self,
        *,
        gpu_spec_uuid: str,
        image_uuid: str = "",
        cuda_v_from: int = 128,
        application_uuid: str = "",
        application_version: str = "latest",
        req_gpu_amount: int = 1,
        expand_system_disk_by_gb: int = 0,
        data_center_list: list[str] | None = None,
        instance_name: str = "",
        start_command: str = "",
    ) -> str:
        """Call ``POST /api/v1/dev/instance/pro/create`` and return the new ``instance_uuid``.

        AutoDL container Pro API expects ``image_uuid`` + ``cuda_v_from`` (e.g. ``128`` for
        CUDA >= 12.8). ``application_uuid`` + ``application_version`` are retained only for
        ``autodl.art`` application-instance payloads.
        """
        if bool(image_uuid) == bool(application_uuid):
            raise AutoDLError("Specify exactly one of image_uuid or application_uuid.")
        body: dict[str, Any] = {
            "req_gpu_amount": req_gpu_amount,
            "expand_system_disk_by_gb": expand_system_disk_by_gb,
            "gpu_spec_uuid": gpu_spec_uuid,
        }
        if image_uuid:
            body["image_uuid"] = image_uuid
            body["cuda_v_from"] = cuda_v_from
        else:
            body["application_uuid"] = application_uuid
            body["application_version"] = application_version
        if data_center_list:
            body["data_center_list"] = data_center_list
        if instance_name:
            body["instance_name"] = instance_name
        if start_command:
            body["start_command"] = start_command
        resp = self._post("/api/v1/dev/instance/pro/create", body)
        instance_uuid = str(resp.get("data") or "").strip()
        if not instance_uuid:
            raise AutoDLError(f"AutoDL create did not return an instance_uuid: {resp}")
        return instance_uuid

    def power_on(self, instance_uuid: str, *, payload: str = "gpu", start_command: str = "") -> None:
        """Call ``POST /api/v1/dev/instance/pro/power_on``."""
        body: dict[str, Any] = {"instance_uuid": instance_uuid, "payload": payload}
        if start_command:
            body["start_command"] = start_command
        self._post("/api/v1/dev/instance/pro/power_on", body)

    def power_off(self, instance_uuid: str) -> None:
        """Call ``POST /api/v1/dev/instance/pro/power_off``."""
        self._post("/api/v1/dev/instance/pro/power_off", {"instance_uuid": instance_uuid})

    def release(self, instance_uuid: str) -> None:
        """Call ``POST /api/v1/dev/instance/pro/release`` (instance must be powered off first)."""
        self._post("/api/v1/dev/instance/pro/release", {"instance_uuid": instance_uuid})


def _ssh_args(target: AutoDLSSHInfo, *, ssh_key: str = "") -> list[str]:
    cmd = [
        "ssh",
        "-p",
        str(target.port),
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if ssh_key:
        cmd.extend(["-i", str(Path(ssh_key).expanduser())])
    return cmd


def build_autodl_ssh_exec_command(
    target: AutoDLSSHInfo,
    remote_cmd: str,
    *,
    ssh_key: str = "",
) -> list[str]:
    return [*_ssh_args(target, ssh_key=ssh_key), f"{target.user}@{target.host}", remote_cmd]


def build_autodl_tunnel_command(
    target: AutoDLSSHInfo,
    *,
    ports: tuple[int, ...],
    ssh_key: str = "",
) -> list[str]:
    cmd = [*_ssh_args(target, ssh_key=ssh_key), "-N", "-o", "ExitOnForwardFailure=yes"]
    for port in ports:
        cmd.extend(["-L", f"{port}:127.0.0.1:{port}"])
    cmd.append(f"{target.user}@{target.host}")
    return cmd


def _resolve_target(
    *,
    instance_uuid: str = "",
    ssh_host: str = "",
    ssh_port: int | None = None,
    ssh_user: str = DEFAULT_AUTODL_SSH_USER,
    token_env: str = DEFAULT_AUTODL_TOKEN_ENV,
    api_base: str = DEFAULT_AUTODL_API_BASE,
) -> AutoDLSSHInfo:
    if ssh_host:
        return AutoDLSSHInfo(
            host=ssh_host,
            port=ssh_port if ssh_port is not None else DEFAULT_AUTODL_SSH_PORT,
            user=ssh_user,
            instance_uuid=instance_uuid,
        )
    if instance_uuid:
        client = AutoDLClient(resolve_autodl_token(token_env), api_base=api_base)
        return client.get_ssh_info(instance_uuid)
    raise AutoDLError("Specify either --instance <pro-uuid> or --ssh-host <host>.")


def _stream_file_to_autodl(
    target: AutoDLSSHInfo,
    *,
    ssh_key: str,
    local_file: Path,
    remote_dir: str,
    remote_name: str,
    extract_tar: bool = False,
) -> None:
    total_bytes = local_file.stat().st_size
    dir_q = shlex.quote(remote_dir)
    dest_q = shlex.quote(f"{remote_dir}/{remote_name}")
    tmp_q = shlex.quote(f"{remote_dir}/{remote_name}.part")
    if extract_tar:
        remote_cmd = f"set -euo pipefail; mkdir -p {dir_q}; tar -xf - -C {dir_q}; ls -lh {dir_q}"
    else:
        remote_cmd = (
            f"set -euo pipefail; mkdir -p {dir_q}; cat > {tmp_q}; mv -f {tmp_q} {dest_q}; "
            f"sha256sum {dest_q}; stat -c%s {dest_q}"
        )
    ssh_cmd = build_autodl_ssh_exec_command(target, remote_cmd, ssh_key=ssh_key)
    label = "Extracting archive" if extract_tar else f"Uploading {remote_name}"
    print(f"{label} ({total_bytes / (1024 * 1024):.1f} MiB) -> {target.host}:{remote_dir}...", flush=True)
    proc = subprocess.Popen(ssh_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sent = 0
    last_report = time.monotonic()
    local_sha = hashlib.sha256() if not extract_tar else None
    assert proc.stdin is not None
    try:
        with local_file.open("rb") as handle:
            while True:
                chunk = handle.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                proc.stdin.write(chunk)
                sent += len(chunk)
                if local_sha is not None:
                    local_sha.update(chunk)
                now = time.monotonic()
                if now - last_report >= 5.0 or sent == total_bytes:
                    pct = (sent / total_bytes * 100.0) if total_bytes else 100.0
                    print(f"  {sent / (1024 * 1024):.1f}/{total_bytes / (1024 * 1024):.1f} MiB ({pct:.1f}%)", flush=True)
                    last_report = now
        proc.stdin.flush()
        proc.stdin.close()
    except BrokenPipeError:
        try:
            proc.stdin.close()
        except OSError:
            pass
    out_bytes = proc.stdout.read() if proc.stdout is not None else b""
    err_bytes = proc.stderr.read() if proc.stderr is not None else b""
    proc.wait()
    stdout = out_bytes.decode("utf-8", errors="replace").strip()
    stderr = err_bytes.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise AutoDLError(f"AutoDL SSH upload failed (exit {proc.returncode}): {stderr or stdout}")
    if local_sha is not None:
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if lines:
            remote_sha = lines[0].split()[0]
            expected_sha = local_sha.hexdigest()
            if remote_sha != expected_sha:
                raise AutoDLError(
                    f"Uploaded SHA-256 mismatch for {local_file.name}: local={expected_sha} remote={remote_sha}"
                )
            print(f"  verified sha256={remote_sha}", flush=True)
    elif stdout:
        print(stdout, flush=True)


def _stream_dir_to_autodl(
    target: AutoDLSSHInfo,
    *,
    ssh_key: str,
    local_dir: Path,
    remote_dir: str,
) -> None:
    dir_q = shlex.quote(remote_dir)
    remote_cmd = f"set -euo pipefail; mkdir -p {dir_q}; tar -xf - -C {dir_q}; ls -lh {dir_q}"
    ssh_cmd = build_autodl_ssh_exec_command(target, remote_cmd, ssh_key=ssh_key)
    tar_proc = subprocess.Popen(["tar", "-C", str(local_dir), "-cf", "-", "."], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert tar_proc.stdout is not None
    ssh_proc = subprocess.Popen(ssh_cmd, stdin=tar_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tar_proc.stdout.close()
    ssh_out, ssh_err = ssh_proc.communicate()
    tar_err = tar_proc.stderr.read() if tar_proc.stderr is not None else b""
    tar_rc = tar_proc.wait()
    if tar_rc != 0:
        raise AutoDLError(f"Local tar failed (exit {tar_rc}): {tar_err.decode('utf-8', errors='replace').strip()}")
    if ssh_proc.returncode != 0:
        raise AutoDLError(
            f"AutoDL SSH dir upload failed (exit {ssh_proc.returncode}): "
            f"{ssh_err.decode('utf-8', errors='replace').strip()}"
        )
    stdout = ssh_out.decode("utf-8", errors="replace").strip()
    if stdout:
        print(stdout, flush=True)


def show_balance_and_status(
    *,
    token_env: str = DEFAULT_AUTODL_TOKEN_ENV,
    api_base: str = DEFAULT_AUTODL_API_BASE,
    as_json: bool = False,
) -> int:
    client = AutoDLClient(resolve_autodl_token(token_env), api_base=api_base)
    bal = client.get_balance()
    instances = client.list_instances()
    if as_json:
        print(json.dumps({"balance": bal, "instances": instances}, ensure_ascii=False, indent=2))
        return 0
    print(
        f"Balance: CNY {bal['assets_cny']:.2f} | "
        f"Voucher: CNY {bal['voucher_balance_cny']:.2f} | "
        f"Accumulate: CNY {bal['accumulate_cny']:.2f}"
    )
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


def deploy_to_autodl(config: AutoDLDeployConfig) -> int:
    """Deploy a Levin MCP plugin onto an AutoDL instance using data-disk roots by default."""
    try:
        _require_binaries("ssh")
        port = config.resolved_port()
        config.resolved_entry()
        meta = inspect_release_archive(config.release_archive, expected_plugin=config.plugin)
        archive = Path(config.release_archive).expanduser()
        files, dir_path, archive_path, subdir = (
            _validate_local_model_inputs(
                model_files=config.model_files,
                model_dir=config.model_dir,
                model_archive=config.model_archive,
                model_subdir=config.model_subdir,
            )
            if config.has_local_models()
            else ([], None, None, "")
        )
    except ColabError as exc:
        raise AutoDLError(str(exc)) from exc

    target = _resolve_target(
        instance_uuid=config.instance_uuid,
        ssh_host=config.ssh_host,
        ssh_port=config.ssh_port,
        ssh_user=config.ssh_user,
        token_env=config.token_env,
        api_base=config.api_base,
    )

    remote_staging = f"{config.env_root.rstrip('/')}/.staging"
    remote_archive = f"{remote_staging}/{config.plugin}-release.tar.gz"
    print(f"[1/4] Streaming release archive ({meta.plugin_id} v{meta.version}) to {remote_archive}...", flush=True)
    _stream_file_to_autodl(
        target,
        ssh_key=config.ssh_key,
        local_file=archive,
        remote_dir=remote_staging,
        remote_name=f"{config.plugin}-release.tar.gz",
    )

    shared_cfg = ColabDeployConfig(
        plugin=config.plugin,
        port=port,
        release_archive=config.release_archive,
        cache_key=config.cache_key,
        runtime_spec_hash=config.runtime_spec_hash,
        release_hash=config.release_hash,
        plugin_version=config.plugin_version,
        workspace_dir=config.workspace_dir,
        create_session=False,
        download_models=config.download_models,
    )
    remote_script = build_remote_install_script(
        shared_cfg,
        meta=meta,
        env_root=config.env_root,
        model_cache_root=config.model_cache_root,
        archive_remote_path=remote_archive,
        uv_cache_dir=f"{config.env_root.rstrip('/')}/.uv-cache",
        pypi_index=config.pypi_index,
        hf_endpoint=config.hf_endpoint,
        uv_python_downloads="never",
        system_site_packages=config.system_site_packages,
    )
    print(f"[2/4] Installing runtime & starting mcp-proxy on {target.host}:{port}...", flush=True)
    install_cmd = build_autodl_ssh_exec_command(target, "bash -s", ssh_key=config.ssh_key)
    res = subprocess.run(install_cmd, input=remote_script, text=True, check=False)
    if res.returncode != 0:
        raise AutoDLError(f"AutoDL remote install failed (exit {res.returncode})")

    if files or dir_path is not None or archive_path is not None:
        base_model_dir = f"{config.model_cache_root.rstrip('/')}/{config.plugin}/.cache"
        rel = _validate_relative_subdir(subdir) if subdir else ""
        remote_model_dir = f"{base_model_dir}/{rel}" if rel else base_model_dir
        print(f"[3/4] Streaming local model assets into {remote_model_dir}...", flush=True)
        for fp in files:
            _stream_file_to_autodl(
                target,
                ssh_key=config.ssh_key,
                local_file=fp,
                remote_dir=remote_model_dir,
                remote_name=fp.name,
            )
        if archive_path is not None:
            _stream_file_to_autodl(
                target,
                ssh_key=config.ssh_key,
                local_file=archive_path,
                remote_dir=remote_model_dir,
                remote_name=archive_path.name,
                extract_tar=True,
            )
        if dir_path is not None:
            _stream_dir_to_autodl(
                target,
                ssh_key=config.ssh_key,
                local_dir=dir_path,
                remote_dir=remote_model_dir,
            )
    else:
        print("[3/4] No local model assets specified.", flush=True)

    print(f"[4/4] Opening SSH tunnel (127.0.0.1:{port} -> {target.host}:{port})...", flush=True)
    tunnel_cmd = build_autodl_tunnel_command(target, ports=(port,), ssh_key=config.ssh_key)
    tunnel_proc = subprocess.Popen(tunnel_cmd)
    try:
        _wait_for_proxy(port)
        if config.download_models:
            _download_models_via_mcp(port, config.workspace_dir)
    except (ColabError, MCPError) as exc:
        raise AutoDLError(f"Post-deploy verification failed: {exc}") from exc
    finally:
        tunnel_proc.terminate()
        try:
            tunnel_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            tunnel_proc.kill()

    target_flag = f"--instance {config.instance_uuid}" if config.instance_uuid else f"--ssh-host {target.host} --ssh-port {target.port}"
    print(
        f"Deployed {config.plugin} v{meta.version} on AutoDL ({target.host}).\n"
        f"  env_root:         {config.env_root}\n"
        f"  model_cache_root: {config.model_cache_root}\n"
        f"Start tunnel: levin-mcp autodl tunnel {target_flag} -p {port}\n"
        f"Check health: levin-mcp check {config.plugin} --host 127.0.0.1 --port {port}",
        flush=True,
    )
    return 0


def run_autodl_tunnel(
    *,
    ports: tuple[int, ...],
    instance_uuid: str = "",
    ssh_host: str = "",
    ssh_port: int | None = None,
    ssh_user: str = DEFAULT_AUTODL_SSH_USER,
    ssh_key: str = "",
    token_env: str = DEFAULT_AUTODL_TOKEN_ENV,
    api_base: str = DEFAULT_AUTODL_API_BASE,
) -> int:
    try:
        _require_binaries("ssh")
    except ColabError as exc:
        raise AutoDLError(str(exc)) from exc
    target = _resolve_target(
        instance_uuid=instance_uuid,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        token_env=token_env,
        api_base=api_base,
    )
    cmd = build_autodl_tunnel_command(target, ports=ports, ssh_key=ssh_key)
    port_list = ", ".join(str(p) for p in ports)
    print(f"Forwarding localhost ports [{port_list}] -> {target.user}@{target.host}:{target.port} (Ctrl+C to stop)...", flush=True)
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130
