"""Remote artifact fetching (SSH rsync/scp and read-only HTTP) and HTTP artifact server."""

from __future__ import annotations

import fnmatch
import glob as glob_mod
import hmac
import http.server
import io
import ipaddress
import json
import mimetypes
import os
import platform
import posixpath
import shlex
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from . import __version__
from .rpc import _build_opener

DEFAULT_ARTIFACT_BIND = "127.0.0.1"
DEFAULT_MAX_LIST_ENTRIES = 10_000
_CHUNK_SIZE = 64 * 1024
_STATUS_CONTAINER_KEYS = ("result", "data", "job", "status", "payload", "artifact", "artifacts")
_OUTPUT_DIR_KEYS = ("output_dir", "outputDir")
_JOB_ID_KEYS = ("job_id", "jobId", "id")
_STATUS_KEYS = ("status", "state", "job_status")
_ACTIVE_STATUSES = {"queued", "pending", "running", "in_progress", "starting", "submitted"}
_INCOMPLETE_STATUSES = _ACTIVE_STATUSES | {"failed", "error", "cancelled", "canceled"}
_LEVIN_PROC_MARKERS = (
    "levin-mcp-http",
    "mcp/runner/server.py",
    "mcp/pyrosetta/server.py",
    "mcp/molprobity/server.py",
    "alphafold",
    "protenix",
    "bioemu",
    "proteinmpnn",
    "ligandmpnn",
    "thermompnn",
    "proteinhunter",
    "pallatom",
    "opendde",
    "gromacs",
    "gmx_mpi",
    "gmx ",
    "boltz",
)


class ArtifactError(RuntimeError):
    """Base error for artifact server and client operations."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ArtifactSecurityError(ArtifactError):
    """Raised when a path escapes allowed roots or fails safety checks."""


@dataclass(frozen=True)
class StatusInfo:
    """Metadata extracted from a plugin status payload (e.g. predict_structure_status)."""

    output_dir: str
    status: str | None = None
    job_id: str | None = None
    files: tuple[str, ...] = ()

    @property
    def is_incomplete_or_failed(self) -> bool:
        return bool(self.status and self.status.strip().lower() in _INCOMPLETE_STATUSES)


@dataclass(frozen=True)
class RemoteFileEntry:
    """One file entry returned by artifact listing."""

    path: str
    size: int
    mtime: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "mtime": self.mtime,
        }


@dataclass(frozen=True)
class FetchResult:
    """Structured result of an artifact fetch or listing operation."""

    via: str
    remote_path: str
    local_path: str | None
    files: list[RemoteFileEntry] = field(default_factory=list)
    total_bytes: int = 0
    dry_run: bool = False
    listed_only: bool = False
    status: str | None = None
    job_id: str | None = None
    command: list[str] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": True,
            "via": self.via,
            "remote_path": self.remote_path,
            "local_path": self.local_path,
            "file_count": len(self.files),
            "total_bytes": self.total_bytes,
            "dry_run": self.dry_run,
            "listed_only": self.listed_only,
            "files": [f.to_dict() for f in self.files],
        }
        if self.status is not None:
            data["status"] = self.status
        if self.job_id is not None:
            data["job_id"] = self.job_id
        if self.command is not None:
            data["command"] = self.command
        if self.warnings:
            data["warnings"] = self.warnings
        return data


@dataclass(frozen=True)
class ArtifactServerConfig:
    """Configuration for the HTTP artifact & status server (read-only by default)."""

    allowed_roots: tuple[Path, ...]
    bind: str = DEFAULT_ARTIFACT_BIND
    port: int = 8220
    auth_token: str | None = None
    allowed_hosts: tuple[str, ...] = ()
    allow_unauthenticated: bool = False
    allow_write: bool = False
    upload_roots: tuple[Path, ...] = ()
    max_list_entries: int = DEFAULT_MAX_LIST_ENTRIES
    max_archive_bytes: int | None = None
    max_upload_bytes: int | None = None
    status_paths: tuple[Path, ...] = ()
    job_dirs: tuple[Path, ...] = ()


def _is_loopback_bind(bind: str) -> bool:
    clean = bind.strip().lower()
    if clean in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def parse_allowed_roots(raw_roots: Sequence[str] | str) -> tuple[Path, ...]:
    """Parse and resolve allowed root directories."""
    items: list[str] = []
    if isinstance(raw_roots, str):
        items.extend(part.strip() for part in raw_roots.split(os.pathsep))
    else:
        for entry in raw_roots:
            items.extend(part.strip() for part in entry.split(os.pathsep))

    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in items:
        if not item:
            continue
        p = Path(item).expanduser().resolve()
        if p not in seen:
            seen.add(p)
            resolved.append(p)
    return tuple(resolved)


def validate_remote_path(raw_path: str, allowed_roots: Sequence[Path]) -> tuple[Path, Path]:
    """Validate that ``raw_path`` is absolute and resolves inside one of ``allowed_roots``.

    Returns ``(resolved_target, matched_root)``.
    """
    if not raw_path or "\x00" in raw_path:
        raise ArtifactSecurityError("Invalid empty or NUL-containing path", status=400)
    candidate_raw = Path(raw_path)
    if not candidate_raw.is_absolute():
        raise ArtifactSecurityError(f"Path must be absolute: {raw_path!r}", status=400)

    resolved_roots = [r.resolve() for r in allowed_roots]
    if not resolved_roots:
        raise ArtifactSecurityError("No allowed artifact roots configured", status=403)

    resolved_target = candidate_raw.resolve()
    for root in resolved_roots:
        if resolved_target == root or root in resolved_target.parents:
            return resolved_target, root

    raise ArtifactSecurityError(
        f"Path is outside allowed artifact roots: {raw_path!r}",
        status=403,
    )


def safe_local_relpath(raw_rel: str) -> PurePosixPath:
    """Validate a relative POSIX path so extraction/downloads cannot escape dest_dir."""
    if not raw_rel or "\x00" in raw_rel:
        raise ArtifactSecurityError(f"Invalid relative artifact path: {raw_rel!r}")
    normalized = raw_rel.replace("\\", "/")
    if normalized.startswith("/"):
        raise ArtifactSecurityError(f"Absolute artifact path rejected: {raw_rel!r}")
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        raise ArtifactSecurityError(f"Drive-prefixed artifact path rejected: {raw_rel!r}")
    parts = [p for p in PurePosixPath(normalized).parts if p not in ("", ".")]
    if not parts:
        raise ArtifactSecurityError(f"Empty relative artifact path rejected: {raw_rel!r}")
    if any(p == ".." for p in parts):
        raise ArtifactSecurityError(f"Path traversal rejected in artifact path: {raw_rel!r}")
    return PurePosixPath(*parts)


def remote_basename(remote_path: str) -> str:
    """Return a safe local basename for a remote POSIX path."""
    cleaned = remote_path.rstrip("/")
    if not cleaned:
        return "artifacts"
    name = posixpath.basename(cleaned)
    if name in ("", ".", ".."):
        return "artifacts"
    return name


def matches_filters(
    rel_path: str,
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> bool:
    """Return True if ``rel_path`` passes include/exclude glob filters."""
    posix_rel = rel_path.replace("\\", "/").lstrip("/")
    name = posixpath.basename(posix_rel)
    if include:
        if not any(
            fnmatch.fnmatch(posix_rel, pat) or fnmatch.fnmatch(name, pat)
            for pat in include
        ):
            return False
    if exclude:
        if any(
            fnmatch.fnmatch(posix_rel, pat) or fnmatch.fnmatch(name, pat)
            for pat in exclude
        ):
            return False
    return True


def _extract_first_str(mapping: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_files_hint(mapping: Mapping[str, Any]) -> tuple[str, ...]:
    raw = mapping.get("files") or mapping.get("artifacts")
    if isinstance(raw, list):
        items: list[str] = []
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(entry.strip())
            elif isinstance(entry, Mapping):
                p = entry.get("path") or entry.get("name")
                if isinstance(p, str) and p.strip():
                    items.append(p.strip())
        return tuple(items)
    return ()


def extract_status_info(payload: Any) -> StatusInfo:
    """Extract remote ``output_dir`` and optional job metadata from a status payload.

    Searches top-level keys (``output_dir`` / ``outputDir``) and common nested
    containers (``result``, ``data``, ``job``, ``status``, ``payload``,
    ``artifact``, ``artifacts``).
    """
    if not isinstance(payload, Mapping):
        raise ArtifactError(
            f"Expected a JSON object for status payload, got {type(payload).__name__}"
        )

    queue: list[Mapping[str, Any]] = [payload]
    visited: set[int] = set()
    status_hint: str | None = None
    job_id_hint: str | None = None
    files_hint: tuple[str, ...] = ()

    while queue:
        current = queue.pop(0)
        obj_id = id(current)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        if status_hint is None:
            raw_status = _extract_first_str(current, _STATUS_KEYS)
            if raw_status:
                status_hint = raw_status
        if job_id_hint is None:
            raw_job_id = _extract_first_str(current, _JOB_ID_KEYS)
            if raw_job_id:
                job_id_hint = raw_job_id
        if not files_hint:
            files_hint = _extract_files_hint(current)

        output_dir = _extract_first_str(current, _OUTPUT_DIR_KEYS)
        if output_dir:
            if "\x00" in output_dir:
                raise ArtifactSecurityError("Remote output_dir contains NUL byte")
            return StatusInfo(
                output_dir=output_dir,
                status=status_hint,
                job_id=job_id_hint,
                files=files_hint,
            )

        for key in _STATUS_CONTAINER_KEYS:
            nested = current.get(key)
            if isinstance(nested, Mapping):
                queue.append(nested)

    raise ArtifactError(
        "Status payload does not contain a non-empty 'output_dir' (or 'outputDir') field"
    )


def _match_allowed_host(host_header: str | None, allowed_hosts: Sequence[str]) -> bool:
    if not allowed_hosts:
        return True
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("[") and "]" in raw:
        host_only = raw[1 : raw.index("]")]
    elif ":" in raw:
        host_only = raw.rsplit(":", 1)[0]
    else:
        host_only = raw

    for pattern in allowed_hosts:
        pat = pattern.strip().lower()
        if not pat:
            continue
        if pat.endswith(":*"):
            pat_host = pat[:-2].strip("[]")
            if pat_host == "*" or host_only == pat_host:
                return True
        elif pat == "*" or raw == pat or host_only == pat:
            return True
    return False


def _collect_entries(
    target: Path,
    *,
    max_entries: int = DEFAULT_MAX_LIST_ENTRIES,
) -> tuple[list[RemoteFileEntry], int, int, bool]:
    """Collect regular files under ``target`` without following symlinks."""
    if target.is_file():
        st = target.stat()
        entry = RemoteFileEntry(path=target.name, size=st.st_size, mtime=st.st_mtime)
        return [entry], st.st_size, 0, False

    entries: list[RemoteFileEntry] = []
    total_bytes = 0
    skipped_symlinks = 0
    truncated = False

    for root, dirs, files in os.walk(target, followlinks=False):
        root_path = Path(root)
        # Skip symlinked directories
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            dp = root_path / d
            if dp.is_symlink():
                skipped_symlinks += 1
            else:
                kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            fp = root_path / fname
            if fp.is_symlink():
                skipped_symlinks += 1
                continue
            try:
                st = fp.stat(follow_symlinks=False)
            except OSError:
                continue
            if not fp.is_file():
                continue
            if len(entries) >= max_entries:
                truncated = True
                return entries, total_bytes, skipped_symlinks, truncated
            rel = fp.relative_to(target).as_posix()
            entries.append(RemoteFileEntry(path=rel, size=st.st_size, mtime=st.st_mtime))
            total_bytes += st.st_size

    return entries, total_bytes, skipped_symlinks, truncated


def _parse_nvidia_smi_gpus(stdout: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue

        def _num(val: str) -> float | None:
            v = val.strip()
            if not v or v.lower() in {"[n/a]", "n/a", "[not supported]"}:
                return None
            try:
                return float(v)
            except ValueError:
                return None

        mem_used = _num(parts[2])
        mem_total = _num(parts[3])
        mem_free = _num(parts[4])
        if mem_free is None and mem_total is not None and mem_used is not None:
            mem_free = max(0.0, mem_total - mem_used)
        mem_pct = round((mem_used / mem_total) * 100.0, 1) if (mem_used is not None and mem_total) else None
        gpus.append(
            {
                "index": int(_num(parts[0]) or 0),
                "name": parts[1],
                "memory_used_mb": round(mem_used, 1) if mem_used is not None else None,
                "memory_total_mb": round(mem_total, 1) if mem_total is not None else None,
                "memory_free_mb": round(mem_free, 1) if mem_free is not None else None,
                "memory_used_percent": mem_pct,
                "utilization_gpu_percent": _num(parts[5]),
                "utilization_memory_percent": _num(parts[6]),
                "temperature_c": _num(parts[7]),
                "power_draw_w": _num(parts[8]) if len(parts) > 8 else None,
                "power_limit_w": _num(parts[9]) if len(parts) > 9 else None,
            }
        )
    return gpus


def _parse_nvidia_smi_procs(stdout: str) -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        try:
            mem_mb: float | None = float(parts[2])
        except ValueError:
            mem_mb = None
        procs.append({"pid": pid, "process_name": parts[1], "used_memory_mb": mem_mb})
    return procs


def _read_memory_info() -> dict[str, Any]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks and toks[0].isdigit():
                    values[key.strip()] = int(toks[0]) * 1024
        except OSError:
            values = {}
        total = values.get("MemTotal")
        avail = values.get("MemAvailable", values.get("MemFree"))
        if total is not None and avail is not None:
            used = max(0, total - avail)
            return {
                "total_bytes": total,
                "available_bytes": avail,
                "used_bytes": used,
                "used_percent": round((used / total) * 100.0, 1) if total else None,
            }
    # macOS fallback (best-effort)
    try:
        tot_out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3, check=False)
        vm_out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3, check=False)
        if tot_out.returncode == 0 and vm_out.returncode == 0:
            total = int(tot_out.stdout.strip())
            page_size = 4096
            pages: dict[str, int] = {}
            for line in vm_out.stdout.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            page_size = int(tok)
                            break
                elif ":" in line:
                    k, v = line.split(":", 1)
                    num = v.strip().rstrip(".")
                    if num.isdigit():
                        pages[k.strip()] = int(num)
            free_pages = pages.get("Pages free", 0) + pages.get("Pages speculative", 0) + pages.get("Pages inactive", 0)
            avail = min(total, free_pages * page_size)
            used = max(0, total - avail)
            return {
                "total_bytes": total,
                "available_bytes": avail,
                "used_bytes": used,
                "used_percent": round((used / total) * 100.0, 1) if total else None,
            }
    except Exception:
        pass
    return {"total_bytes": None, "available_bytes": None, "used_bytes": None, "used_percent": None}


def _collect_disks(paths: Sequence[Path]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen_real: set[tuple[int, int]] = set()
    candidates = list(paths) if paths else [Path("/"), Path.home()]
    for raw in candidates:
        p = raw.expanduser()
        target = p
        while not target.exists() and target != target.parent:
            target = target.parent
        try:
            st = os.stat(target)
            dev_key = (st.st_dev, st.st_ino)
            if str(p) == str(target) and dev_key in seen_real:
                continue
            usage = shutil.disk_usage(target)
        except OSError:
            continue
        if target != p and dev_key in seen_real:
            continue
        seen_real.add(dev_key)
        pct = round((usage.used / usage.total) * 100.0, 1) if usage.total else None
        result.append(
            {
                "path": str(p),
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "used_percent": pct,
            }
        )
    return result


def _collect_running_processes(gpu_procs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    gpu_mem_by_pid: dict[int, float | None] = {}
    for gp in gpu_procs:
        if isinstance(gp.get("pid"), int):
            gpu_mem_by_pid[gp["pid"]] = gp.get("used_memory_mb")

    found: list[dict[str, Any]] = []
    my_pid = os.getpid()
    try:
        proc = subprocess.run(
            ["ps", "-eo", "pid=,pcpu=,pmem=,etime=,args="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return found
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 4)
            if len(parts) < 5:
                continue
            try:
                pid = int(parts[0])
                cpu_pct = float(parts[1])
                mem_pct = float(parts[2])
            except ValueError:
                continue
            if pid == my_pid:
                continue
            etime = parts[3]
            cmd = parts[4]
            cmd_lower = cmd.lower()
            if "serve-artifacts" in cmd_lower:
                continue
            is_gpu = pid in gpu_mem_by_pid
            is_levin = any(marker in cmd_lower for marker in _LEVIN_PROC_MARKERS)
            if not (is_gpu or is_levin):
                continue
            found.append(
                {
                    "pid": pid,
                    "cpu_percent": cpu_pct,
                    "mem_percent": mem_pct,
                    "elapsed": etime,
                    "gpu_memory_mb": gpu_mem_by_pid.get(pid),
                    "command": cmd[:220],
                }
            )
    except Exception:
        return found
    return found


def _scan_active_jobs(job_dirs: Sequence[Path], *, max_files: int = 500, max_bytes: int = 256 * 1024) -> list[dict[str, Any]]:
    """Best-effort scan of recent JSON files for active (running/queued) MCP jobs."""
    jobs: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str]] = set()
    scanned = 0

    for root in job_dirs:
        if not root.is_dir():
            continue
        root_depth = len(root.parts)
        for cur, dirs, files in os.walk(root, followlinks=False):
            cur_path = Path(cur)
            if len(cur_path.parts) - root_depth >= 4:
                dirs[:] = []
            for fname in sorted(files):
                if not fname.endswith(".json"):
                    continue
                if scanned >= max_files:
                    return jobs
                fp = cur_path / fname
                try:
                    if fp.is_symlink():
                        continue
                    st = fp.stat(follow_symlinks=False)
                    if st.st_size == 0 or st.st_size > max_bytes:
                        continue
                    scanned += 1
                    data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, Mapping):
                    continue
                queue: list[Mapping[str, Any]] = [data]
                while queue:
                    node = queue.pop(0)
                    raw_status = _extract_first_str(node, _STATUS_KEYS)
                    raw_job_id = _extract_first_str(node, _JOB_ID_KEYS)
                    if raw_status and raw_job_id and raw_status.lower() in _ACTIVE_STATUSES:
                        plugin = _extract_first_str(node, ("plugin", "plugin_id", "pluginId"))
                        key = (plugin, raw_job_id)
                        if key not in seen:
                            seen.add(key)
                            jobs.append(
                                {
                                    "job_id": raw_job_id,
                                    "status": raw_status,
                                    "plugin": plugin,
                                    "output_dir": _extract_first_str(node, _OUTPUT_DIR_KEYS),
                                    "source_file": str(fp),
                                    "mtime": st.st_mtime,
                                }
                            )
                        break
                    for ck in _STATUS_CONTAINER_KEYS:
                        nested = node.get(ck)
                        if isinstance(nested, Mapping):
                            queue.append(nested)
    jobs.sort(key=lambda item: float(item.get("mtime") or 0), reverse=True)
    return jobs


def _discover_default_job_dirs(explicit_dirs: Sequence[Path]) -> list[Path]:
    dirs: list[Path] = [p.expanduser() for p in explicit_dirs]
    seen = set(dirs)
    envs_root = Path.home() / ".levin" / "plugins" / "envs"
    if envs_root.is_dir():
        for rt in sorted(envs_root.glob("*/*/*/runtime-data")):
            if rt.is_dir() and rt not in seen:
                seen.add(rt)
                dirs.append(rt)
    return dirs


def collect_server_status(
    *,
    disk_paths: Sequence[Path] = (),
    job_dirs: Sequence[Path] = (),
    include_default_job_dirs: bool = True,
) -> dict[str, Any]:
    """Collect host GPU, CPU, memory, disk, running MCP processes, and active jobs."""
    warnings: list[str] = []
    gpus: list[dict[str, Any]] = []
    gpu_procs: list[dict[str, Any]] = []

    if shutil.which("nvidia-smi"):
        try:
            g_proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if g_proc.returncode == 0:
                gpus = _parse_nvidia_smi_gpus(g_proc.stdout)
            else:
                warnings.append(f"nvidia-smi GPU query failed: {(g_proc.stderr or g_proc.stdout).strip()[:200]}")

            p_proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if p_proc.returncode == 0:
                gpu_procs = _parse_nvidia_smi_procs(p_proc.stdout)
        except Exception as exc:
            warnings.append(f"nvidia-smi error: {exc}")
    else:
        warnings.append("nvidia-smi not found on PATH; GPU metrics unavailable")

    for gpu in gpus:
        pct = gpu.get("memory_used_percent")
        free_mb = gpu.get("memory_free_mb")
        if (pct is not None and pct >= 80.0) or (free_mb is not None and free_mb < 6144):
            warnings.append(
                f"GPU {gpu['index']} ({gpu['name']}) low free VRAM: "
                f"{free_mb:.0f} MB free ({pct:.1f}% used)"
                if free_mb is not None and pct is not None
                else f"GPU {gpu['index']} high VRAM usage"
            )

    load_1m: float | None = None
    load_5m: float | None = None
    load_15m: float | None = None
    try:
        load_1m, load_5m, load_15m = (round(x, 2) for x in os.getloadavg())
    except (AttributeError, OSError):
        pass

    memory = _read_memory_info()
    if memory.get("used_percent") is not None and memory["used_percent"] >= 90.0:
        warnings.append(f"High memory usage: {memory['used_percent']:.1f}% used")

    disks = _collect_disks(disk_paths)
    for disk in disks:
        if disk.get("used_percent") is not None and disk["used_percent"] >= 90.0:
            warnings.append(f"High disk usage on {disk['path']}: {disk['used_percent']:.1f}% used")

    running_processes = _collect_running_processes(gpu_procs)
    scan_dirs = _discover_default_job_dirs(job_dirs) if include_default_job_dirs else list(job_dirs)
    active_jobs = _scan_active_jobs(scan_dirs)

    return {
        "ok": True,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "timestamp": time.time(),
        "gpus": gpus,
        "gpu_processes": gpu_procs,
        "cpu": {
            "cores": os.cpu_count(),
            "load_1m": load_1m,
            "load_5m": load_5m,
            "load_15m": load_15m,
        },
        "memory": memory,
        "disks": disks,
        "running_processes": running_processes,
        "active_jobs": active_jobs,
        "warnings": warnings,
    }


def _extract_tar_safely(stream: Any, dest_dir: Path, *, max_bytes: int | None = None) -> tuple[list[RemoteFileEntry], int]:
    """Extract a tar.gz stream into ``dest_dir``, rejecting unsafe entries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted: list[RemoteFileEntry] = []
    total_bytes = 0

    with tarfile.open(fileobj=stream, mode="r|gz") as tf:
        for member in tf:
            rel = safe_local_relpath(member.name)
            target = (dest_root / Path(*rel.parts)).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ArtifactSecurityError(f"Archive member escapes destination directory: {member.name!r}")

            if member.issym() or member.islnk():
                raise ArtifactSecurityError(f"Archive link member rejected: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ArtifactSecurityError(f"Unsupported archive member type for {member.name!r}")

            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            tmp_path = target.with_name(f".{target.name}.levin-part")
            written = 0
            try:
                with src, tmp_path.open("wb") as out:
                    while True:
                        chunk = src.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        written += len(chunk)
                        if max_bytes is not None and (total_bytes + written) > max_bytes:
                            raise ArtifactError(
                                f"Archive exceeds max_upload_bytes ({max_bytes} bytes)",
                                status=413,
                            )
                        out.write(chunk)
                os.replace(tmp_path, target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            extracted.append(RemoteFileEntry(path=rel.as_posix(), size=written, mtime=float(member.mtime)))
            total_bytes += written

    return extracted, total_bytes


class _LengthLimitedReader:
    """Read at most ``content_length`` bytes from an HTTP request body."""

    def __init__(self, rfile: Any, content_length: int) -> None:
        self._rfile = rfile
        self._remaining = max(0, content_length)

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        if size is None or size < 0:
            to_read = self._remaining
        else:
            to_read = min(size, self._remaining)
        data = self._rfile.read(to_read)
        self._remaining -= len(data)
        return data


def build_artifact_handler(config: ArtifactServerConfig) -> type[http.server.BaseHTTPRequestHandler]:
    """Create an HTTP request handler class for artifacts and server status."""

    class ArtifactRequestHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _check_host(self) -> bool:
            if not _match_allowed_host(self.headers.get("Host"), config.allowed_hosts):
                self._send_json(421, {"error": "Misdirected Request: Host header not allowed"})
                return False
            return True

        def _check_auth(self) -> bool:
            if not config.auth_token:
                return True
            header = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not header.startswith(prefix):
                self._send_json(401, {"error": "Unauthorized: Bearer token required"})
                return False
            supplied = header[len(prefix) :].strip()
            if not hmac.compare_digest(supplied.encode("utf-8"), config.auth_token.encode("utf-8")):
                self._send_json(403, {"error": "Forbidden: invalid Bearer token"})
                return False
            return True

        def _resolve_query_path(
            self,
            query: Mapping[str, list[str]],
            *,
            roots: Sequence[Path],
            must_exist: bool = True,
        ) -> tuple[Path, Path] | None:
            values = query.get("path")
            if not values or not values[0].strip():
                self._send_json(400, {"error": "Missing required query parameter 'path'"})
                return None
            raw_path = values[0].strip()
            try:
                resolved, root = validate_remote_path(raw_path, roots)
            except ArtifactSecurityError as exc:
                self._send_json(exc.status or 403, {"error": str(exc)})
                return None
            if must_exist and not resolved.exists():
                self._send_json(404, {"error": f"Path not found: {raw_path}"})
                return None
            return resolved, root

        def _parse_content_length(self) -> int | None:
            raw = self.headers.get("Content-Length")
            if raw is None:
                self._send_json(411, {"error": "Content-Length header is required for uploads"})
                return None
            try:
                length = int(raw.strip())
            except ValueError:
                self._send_json(400, {"error": f"Invalid Content-Length: {raw!r}"})
                return None
            if length < 0:
                self._send_json(400, {"error": "Content-Length must be non-negative"})
                return None
            if config.max_upload_bytes is not None and length > config.max_upload_bytes:
                self._send_json(
                    413,
                    {"error": f"Upload size ({length} bytes) exceeds max_upload_bytes ({config.max_upload_bytes} bytes)"},
                )
                return None
            return length

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

            if route == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "levin-mcp-artifacts",
                        "version": __version__,
                        "write_enabled": config.allow_write,
                    },
                )
                return

            if not self._check_auth():
                return

            if route == "/v1/status":
                extra_disks: list[Path] = []
                for p_str in query.get("disk", []):
                    if p_str.strip():
                        extra_disks.append(Path(p_str.strip()))
                disk_paths = list(extra_disks) if extra_disks else list(config.status_paths or (Path("/"), Path.home(), *config.allowed_roots))
                report = collect_server_status(disk_paths=disk_paths, job_dirs=config.job_dirs)
                self._send_json(200, report)
                return

            if route == "/v1/list":
                pair = self._resolve_query_path(query, roots=config.allowed_roots)
                if pair is None:
                    return
                target, _ = pair
                entries, total_bytes, skipped_symlinks, truncated = _collect_entries(
                    target, max_entries=config.max_list_entries
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "path": str(target),
                        "is_file": target.is_file(),
                        "files": [e.to_dict() for e in entries],
                        "total_bytes": total_bytes,
                        "skipped_symlinks": skipped_symlinks,
                        "truncated": truncated,
                    },
                )
                return

            if route == "/v1/file":
                pair = self._resolve_query_path(query, roots=config.allowed_roots)
                if pair is None:
                    return
                target, _ = pair
                if not target.is_file():
                    self._send_json(
                        400,
                        {"error": "Requested path is a directory; use /v1/archive or /v1/list"},
                    )
                    return
                try:
                    file_size = target.stat().st_size
                    fh = target.open("rb")
                except OSError as exc:
                    self._send_json(500, {"error": f"Failed to open file: {exc}"})
                    return

                ctype, _ = mimetypes.guess_type(target.name)
                safe_name = target.name.replace('"', "").replace("\r", "").replace("\n", "")
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(file_size))
                self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    with fh:
                        while True:
                            chunk = fh.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                finally:
                    self.close_connection = True
                return

            if route == "/v1/archive":
                pair = self._resolve_query_path(query, roots=config.allowed_roots)
                if pair is None:
                    return
                target, _ = pair
                entries, total_bytes, _, truncated = _collect_entries(
                    target, max_entries=config.max_list_entries
                )
                if truncated:
                    self._send_json(
                        413,
                        {"error": f"Directory exceeds max_list_entries ({config.max_list_entries})"},
                    )
                    return
                if config.max_archive_bytes is not None and total_bytes > config.max_archive_bytes:
                    self._send_json(
                        413,
                        {
                            "error": (
                                f"Archive uncompressed size ({total_bytes} bytes) exceeds limit "
                                f"({config.max_archive_bytes} bytes)"
                            )
                        },
                    )
                    return

                archive_name = f"{remote_basename(str(target))}.tar.gz".replace('"', "")
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.send_header("Content-Disposition", f'attachment; filename="{archive_name}"')
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    with tarfile.open(fileobj=self.wfile, mode="w|gz") as tf:
                        for entry in entries:
                            src = target if target.is_file() else (target / entry.path)
                            if src.is_symlink() or not src.is_file():
                                continue
                            tf.add(src, arcname=entry.path, recursive=False)
                finally:
                    self.close_connection = True
                return

            self._send_json(404, {"error": f"Unknown endpoint: {route}"})

        def do_PUT(self) -> None:  # noqa: N802
            if not config.allow_write:
                self._send_json(405, {"error": "Read-only artifact server: start with --allow-write to enable PUT uploads"})
                return
            if not self._check_host() or not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/v1/file":
                self._send_json(404, {"error": f"Unknown PUT endpoint: {parsed.path}"})
                return
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
            pair = self._resolve_query_path(query, roots=config.upload_roots, must_exist=False)
            if pair is None:
                return
            target, _ = pair
            if target.exists() and target.is_dir():
                self._send_json(400, {"error": "Target path is an existing directory; specify a file path"})
                return
            content_length = self._parse_content_length()
            if content_length is None:
                return

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f".{target.name}.levin-upload")
            written = 0
            reader = _LengthLimitedReader(self.rfile, content_length)
            try:
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = reader.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                os.replace(tmp_path, target)
            except OSError as exc:
                tmp_path.unlink(missing_ok=True)
                self._send_json(500, {"error": f"Failed to write file: {exc}"})
                return

            self._send_json(
                200,
                {
                    "ok": True,
                    "path": str(target),
                    "bytes": written,
                },
            )

        def do_POST(self) -> None:  # noqa: N802
            if not config.allow_write:
                self._send_json(405, {"error": "Read-only artifact server: start with --allow-write to enable POST uploads"})
                return
            if not self._check_host() or not self._check_auth():
                return
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/v1/archive":
                self._send_json(404, {"error": f"Unknown POST endpoint: {parsed.path}"})
                return
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
            pair = self._resolve_query_path(query, roots=config.upload_roots, must_exist=False)
            if pair is None:
                return
            target_dir, _ = pair
            if target_dir.exists() and target_dir.is_file():
                self._send_json(400, {"error": "Target path is an existing file; specify a directory path"})
                return
            content_length = self._parse_content_length()
            if content_length is None:
                return

            reader = _LengthLimitedReader(self.rfile, content_length)
            try:
                extracted, total_bytes = _extract_tar_safely(
                    reader,
                    target_dir,
                    max_bytes=config.max_upload_bytes,
                )
            except ArtifactError as exc:
                self._send_json(exc.status or 400, {"error": str(exc)})
                return
            except (tarfile.TarError, OSError) as exc:
                self._send_json(400, {"error": f"Invalid tar.gz upload archive: {exc}"})
                return

            self._send_json(
                200,
                {
                    "ok": True,
                    "path": str(target_dir),
                    "files": [e.to_dict() for e in extracted],
                    "total_bytes": total_bytes,
                },
            )

        def _method_not_allowed(self) -> None:
            self._send_json(405, {"error": "Method not allowed on artifact server"})

        do_PATCH = _method_not_allowed  # noqa: N815
        do_DELETE = _method_not_allowed  # noqa: N815

    return ArtifactRequestHandler


def create_artifact_server(config: ArtifactServerConfig) -> http.server.ThreadingHTTPServer:
    """Validate config and create a ready-to-serve ``ThreadingHTTPServer``."""
    if not config.allowed_roots:
        raise ArtifactError(
            "At least one allowed root directory is required (--allow-root or LEVIN_ARTIFACTS_ALLOW_ROOTS)"
        )
    if config.allow_write and not config.upload_roots:
        raise ArtifactError(
            "Enabling --allow-write requires explicit upload root(s) (--upload-root or LEVIN_ARTIFACTS_UPLOAD_ROOTS)"
        )
    if not _is_loopback_bind(config.bind) and not config.auth_token and not config.allow_unauthenticated:
        raise ArtifactError(
            f"Refusing to bind unauthenticated artifact server to non-loopback address {config.bind!r}. "
            "Set LEVIN_ARTIFACTS_AUTH_TOKEN / --token-env, bind to 127.0.0.1, or pass --allow-unauthenticated."
        )
    normalized_cfg = ArtifactServerConfig(
        allowed_roots=tuple(p.expanduser().resolve() for p in config.allowed_roots),
        bind=config.bind,
        port=config.port,
        auth_token=config.auth_token,
        allowed_hosts=tuple(h.strip() for h in config.allowed_hosts if h.strip()),
        allow_unauthenticated=config.allow_unauthenticated,
        allow_write=config.allow_write,
        upload_roots=tuple(p.expanduser().resolve() for p in config.upload_roots),
        max_list_entries=config.max_list_entries,
        max_archive_bytes=config.max_archive_bytes,
        max_upload_bytes=config.max_upload_bytes,
        status_paths=tuple(p.expanduser() for p in config.status_paths),
        job_dirs=tuple(p.expanduser() for p in config.job_dirs),
    )
    handler = build_artifact_handler(normalized_cfg)
    return http.server.ThreadingHTTPServer((normalized_cfg.bind, normalized_cfg.port), handler)


def _format_http_artifact_error(exc: urllib.error.HTTPError, url: str) -> ArtifactError:
    body = ""
    try:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        if raw.startswith("{"):
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping) and parsed.get("error"):
                body = str(parsed["error"])
            else:
                body = raw[:300]
        else:
            body = raw[:300]
    except Exception:
        pass
    hint = ""
    if exc.code in (401, 403) and not body:
        hint = " (Hint: pass --artifact-token-env or set LEVIN_ARTIFACTS_AUTH_TOKEN)"
    elif exc.code == 421:
        hint = " (Hint: server rejected Host header; add --allowed-host <host>:* on serve-artifacts)"
    detail = f"HTTP {exc.code} {exc.reason} for {url}{hint}"
    if body:
        detail = f"{detail}: {body}"
    return ArtifactError(detail, status=exc.code)


class HttpArtifactClient:
    """Client for the read-only HTTP artifact server."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 60.0,
        no_verify_ssl: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.no_verify_ssl = no_verify_ssl
        self._opener = _build_opener(no_verify_ssl=no_verify_ssl)

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _open(self, route: str, params: Mapping[str, str] | None = None):
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{self.base_url}{route}{query}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            return self._opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise _format_http_artifact_error(exc, url) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ArtifactError(f"Connection to artifact server {url} failed: {exc}") from exc

    def health(self) -> dict[str, Any]:
        with self._open("/health") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def status(self, *, disk_paths: Sequence[str] = ()) -> dict[str, Any]:
        """Query server GPU/CPU/memory/disk/process/job status from ``/v1/status``."""
        query = ""
        if disk_paths:
            query = "?" + urllib.parse.urlencode([("disk", p) for p in disk_paths])
        url = f"{self.base_url}/v1/status{query}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise _format_http_artifact_error(exc, url) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ArtifactError(f"Connection to artifact server {url} failed: {exc}") from exc

    def _send_upload(
        self,
        method: str,
        route: str,
        params: Mapping[str, str],
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{self.base_url}{route}{query}"
        headers = self._headers()
        headers["Content-Type"] = content_type
        headers["Content-Length"] = str(len(data))
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise _format_http_artifact_error(exc, url) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ArtifactError(f"Connection to artifact server {url} failed: {exc}") from exc

    def upload_file(self, local_path: Path, remote_path: str) -> RemoteFileEntry:
        """Upload a single local file via ``PUT /v1/file``."""
        payload = local_path.read_bytes()
        ctype, _ = mimetypes.guess_type(local_path.name)
        resp = self._send_upload(
            "PUT",
            "/v1/file",
            {"path": remote_path},
            payload,
            content_type=ctype or "application/octet-stream",
        )
        return RemoteFileEntry(
            path=str(resp.get("path", remote_path)),
            size=int(resp.get("bytes", len(payload))),
        )

    def push(
        self,
        local_path: Path,
        remote_path: str,
        *,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        dry_run: bool = False,
        use_archive: bool = True,
    ) -> FetchResult:
        """Upload a local file or directory to the remote HTTP artifact server."""
        src = local_path.expanduser()
        if not src.exists():
            raise ArtifactError(f"Local path not found: {src}")

        if src.is_file():
            target_remote = (
                posixpath.join(remote_path.rstrip("/"), src.name)
                if remote_path.endswith("/")
                else remote_path
            )
            st = src.stat()
            entry = RemoteFileEntry(path=src.name, size=st.st_size, mtime=st.st_mtime)
            if dry_run:
                return FetchResult(
                    via="http",
                    remote_path=target_remote,
                    local_path=str(src),
                    files=[entry],
                    total_bytes=entry.size,
                    dry_run=True,
                )
            self.upload_file(src, target_remote)
            return FetchResult(
                via="http",
                remote_path=target_remote,
                local_path=str(src),
                files=[entry],
                total_bytes=entry.size,
            )

        entries, total_bytes, skipped_symlinks, _ = _collect_entries(src)
        warnings: list[str] = []
        if skipped_symlinks:
            warnings.append(f"Skipped {skipped_symlinks} local symlink(s)")
        filtered = [e for e in entries if matches_filters(e.path, include=include, exclude=exclude)]
        total_filtered = sum(e.size for e in filtered)

        if dry_run:
            return FetchResult(
                via="http",
                remote_path=remote_path,
                local_path=str(src),
                files=filtered,
                total_bytes=total_filtered,
                dry_run=True,
                warnings=warnings,
            )

        if use_archive:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for entry in filtered:
                    fp = src / entry.path
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    tf.add(fp, arcname=entry.path, recursive=False)
            self._send_upload(
                "POST",
                "/v1/archive",
                {"path": remote_path},
                buf.getvalue(),
                content_type="application/gzip",
            )
            return FetchResult(
                via="http",
                remote_path=remote_path,
                local_path=str(src),
                files=filtered,
                total_bytes=total_filtered,
                warnings=warnings,
            )

        for entry in filtered:
            rel = safe_local_relpath(entry.path)
            dest_file = posixpath.join(remote_path.rstrip("/"), rel.as_posix())
            self.upload_file(src / entry.path, dest_file)
        return FetchResult(
            via="http",
            remote_path=remote_path,
            local_path=str(src),
            files=filtered,
            total_bytes=total_filtered,
            warnings=warnings,
        )

    def list_files(self, remote_path: str) -> tuple[list[RemoteFileEntry], bool, int, bool]:
        """Return ``(files, is_file, skipped_symlinks, truncated)``."""
        with self._open("/v1/list", {"path": remote_path}) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        entries = [
            RemoteFileEntry(
                path=str(item["path"]),
                size=int(item.get("size", 0)),
                mtime=float(item["mtime"]) if item.get("mtime") is not None else None,
            )
            for item in data.get("files", [])
            if isinstance(item, Mapping) and item.get("path")
        ]
        return (
            entries,
            bool(data.get("is_file", False)),
            int(data.get("skipped_symlinks", 0)),
            bool(data.get("truncated", False)),
        )

    def download_file(self, remote_path: str, local_path: Path) -> RemoteFileEntry:
        """Download a single remote file atomically to ``local_path``."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_name(f".{local_path.name}.levin-part")
        written = 0
        try:
            with self._open("/v1/file", {"path": remote_path}) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
            os.replace(tmp_path, local_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return RemoteFileEntry(path=local_path.name, size=written)

    def download_archive(self, remote_path: str, dest_dir: Path) -> tuple[list[RemoteFileEntry], int]:
        """Stream and safely extract ``/v1/archive`` into ``dest_dir``."""
        with self._open("/v1/archive", {"path": remote_path}) as resp:
            return _extract_tar_safely(resp, dest_dir)

    def fetch(
        self,
        remote_path: str,
        output: Path | None = None,
        *,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        dry_run: bool = False,
        list_only: bool = False,
        use_archive: bool = True,
    ) -> FetchResult:
        """List or download a remote file or directory from the HTTP artifact server."""
        entries, is_file, skipped_symlinks, truncated = self.list_files(remote_path)
        warnings: list[str] = []
        if skipped_symlinks:
            warnings.append(f"Skipped {skipped_symlinks} symlink(s) on server")
        if truncated:
            warnings.append("File listing was truncated by server max_list_entries limit")

        filtered = [e for e in entries if matches_filters(e.path, include=include, exclude=exclude)]
        total_bytes = sum(e.size for e in filtered)

        if list_only or dry_run:
            local_preview = str(output) if output is not None else remote_basename(remote_path)
            return FetchResult(
                via="http",
                remote_path=remote_path,
                local_path=None if list_only else local_preview,
                files=filtered,
                total_bytes=total_bytes,
                dry_run=dry_run,
                listed_only=list_only,
                warnings=warnings,
            )

        if is_file:
            target_file = _resolve_single_file_dest(output, remote_path)
            downloaded = self.download_file(remote_path, target_file)
            return FetchResult(
                via="http",
                remote_path=remote_path,
                local_path=str(target_file),
                files=[downloaded],
                total_bytes=downloaded.size,
                warnings=warnings,
            )

        dest_dir = output if output is not None else Path(remote_basename(remote_path))
        has_filters = bool(include or exclude)
        if use_archive and not has_filters and not truncated:
            extracted, arch_bytes = self.download_archive(remote_path, dest_dir)
            return FetchResult(
                via="http",
                remote_path=remote_path,
                local_path=str(dest_dir),
                files=extracted,
                total_bytes=arch_bytes,
                warnings=warnings,
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_root = dest_dir.resolve()
        downloaded_entries: list[RemoteFileEntry] = []
        downloaded_bytes = 0
        for entry in filtered:
            rel = safe_local_relpath(entry.path)
            local_file = (dest_root / Path(*rel.parts)).resolve()
            if local_file != dest_root and dest_root not in local_file.parents:
                raise ArtifactSecurityError(f"Refusing to write outside destination directory: {entry.path!r}")
            remote_file = posixpath.join(remote_path.rstrip("/"), rel.as_posix())
            self.download_file(remote_file, local_file)
            downloaded_entries.append(entry)
            downloaded_bytes += entry.size

        return FetchResult(
            via="http",
            remote_path=remote_path,
            local_path=str(dest_dir),
            files=downloaded_entries,
            total_bytes=downloaded_bytes,
            warnings=warnings,
        )


def _resolve_single_file_dest(output: Path | None, remote_path: str) -> Path:
    basename = remote_basename(remote_path)
    if output is None:
        return Path(basename)
    raw = str(output)
    if raw.endswith(os.sep) or (os.altsep and raw.endswith(os.altsep)) or output.is_dir():
        return output / basename
    return output


def _format_ssh_remote_host(host: str, user: str | None) -> str:
    clean_host = host.strip()
    if ":" in clean_host and not (clean_host.startswith("[") and clean_host.endswith("]")):
        clean_host = f"[{clean_host}]"
    return f"{user}@{clean_host}" if user else clean_host


def _build_ssh_options(*, port: int | None = None, key: str | None = None) -> list[str]:
    opts: list[str] = []
    if port is not None:
        opts.extend(["-p", str(port)])
    if key:
        opts.extend(["-i", key])
    return opts


def choose_ssh_tool(preferred: str = "auto") -> str:
    """Resolve ``auto`` | ``rsync`` | ``scp`` to an installed binary name."""
    pref = preferred.strip().lower()
    if pref == "rsync":
        if shutil.which("rsync"):
            return "rsync"
        raise ArtifactError("Requested SSH tool 'rsync' was not found on PATH")
    if pref == "scp":
        if shutil.which("scp"):
            return "scp"
        raise ArtifactError("Requested SSH tool 'scp' was not found on PATH")
    if shutil.which("rsync"):
        return "rsync"
    if shutil.which("scp"):
        return "scp"
    raise ArtifactError("Neither 'rsync' nor 'scp' was found on PATH for SSH artifact fetch")


def has_glob(raw_path: str) -> bool:
    """Return True if ``raw_path`` contains shell/POSIX glob wildcards."""
    return glob_mod.has_magic(raw_path)


def split_remote_glob(remote_path: str) -> tuple[str, str]:
    """Split a POSIX remote path containing glob wildcards into ``(base_dir, pattern)``.

    Examples:
      - ``"/srv/out/*.cif"`` -> ``("/srv/out", "*.cif")``
      - ``"/srv/out/models/*.cif"`` -> ``("/srv/out/models", "*.cif")``
      - ``"/srv/out/job-*/*.json"`` -> ``("/srv/out", "job-*/*.json")``
      - ``"/srv/out/job-*"`` -> ``("/srv/out", "job-*")``
    """
    cleaned = remote_path.rstrip("/")
    if not cleaned:
        return "/", "*"
    is_abs = cleaned.startswith("/")
    parts = [p for p in cleaned.split("/") if p]
    split_idx = len(parts)
    for idx, part in enumerate(parts):
        if has_glob(part):
            split_idx = idx
            break
    if split_idx == 0:
        base = "/" if is_abs else "."
    else:
        base = ("/" if is_abs else "") + "/".join(parts[:split_idx])
    pattern = "/".join(parts[split_idx:])
    return base, pattern


def _append_rsync_filters(
    argv: list[str],
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    glob_pattern: str | None = None,
) -> None:
    """Append rsync filter rules in correct first-match-wins order."""
    if glob_pattern:
        pat = glob_pattern.strip("/")
        argv.append("--prune-empty-dirs")
        if "/" in pat:
            # Nested glob like "job-*/*.cif" or "**/*.cif"
            argv.append("--include=*/")
            for ex in (exclude or ()):
                argv.extend(["--exclude", ex])
            argv.extend(["--include", pat])
            if include:
                for inc in include:
                    argv.extend(["--include", inc])
            argv.append("--exclude=*")
        else:
            # Single-segment glob like "*.cif" or "job-*"
            for ex in (exclude or ()):
                argv.extend(["--exclude", ex])
            if include:
                argv.append(f"--include={pat}/")
                for inc in include:
                    argv.extend(["--include", inc])
            else:
                argv.extend(["--include", pat, "--include", f"{pat}/", "--include", f"{pat}/**"])
            argv.append("--exclude=*")
        return

    if include:
        argv.append("--prune-empty-dirs")
        argv.append("--include=*/")
        for ex in (exclude or ()):
            argv.extend(["--exclude", ex])
        for inc in include:
            argv.extend(["--include", inc])
        argv.append("--exclude=*")
    elif exclude:
        for ex in exclude:
            argv.extend(["--exclude", ex])


def build_rsync_argv(
    remote_path: str,
    local_dest: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    glob_pattern: str | None = None,
    dry_run: bool = False,
    list_only: bool = False,
    trailing_slash: bool = True,
) -> list[str]:
    """Build argv for fetching artifacts via ``rsync`` over SSH."""
    argv = ["rsync", "-az"]
    if list_only:
        argv.append("--list-only")
    elif dry_run:
        argv.append("--dry-run")

    ssh_opts = _build_ssh_options(port=port, key=key)
    if ssh_opts:
        ssh_cmd = " ".join(["ssh", *(shlex.quote(o) for o in ssh_opts)])
        argv.extend(["-e", ssh_cmd])

    _append_rsync_filters(
        argv,
        include=include,
        exclude=exclude,
        glob_pattern=glob_pattern,
    )

    remote_spec = _format_ssh_remote_host(host, user)
    normalized_remote = remote_path.rstrip("/")
    if not normalized_remote and remote_path.startswith("/"):
        normalized_remote = "/"
    elif trailing_slash and normalized_remote:
        normalized_remote = f"{normalized_remote}/"
    argv.append(f"{remote_spec}:{shlex.quote(normalized_remote)}")
    if not list_only:
        argv.append(local_dest)
    return argv


def build_scp_argv(
    remote_path: str,
    local_dest: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    recursive: bool = True,
) -> list[str]:
    """Build argv for fetching artifacts via ``scp``."""
    argv = ["scp"]
    if recursive:
        argv.append("-r")
    if port is not None:
        argv.extend(["-P", str(port)])
    if key:
        argv.extend(["-i", key])
    remote_spec = _format_ssh_remote_host(host, user)
    argv.append(f"{remote_spec}:{remote_path}")
    argv.append(local_dest)
    return argv


def _parse_rsync_list_output(stdout: str) -> list[RemoteFileEntry]:
    """Parse ``rsync --list-only`` output lines into file entries."""
    entries: list[RemoteFileEntry] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        mode, size_raw, _, _, name = parts
        if mode.startswith("d") or name in (".", "./"):
            continue
        try:
            size = int(size_raw.replace(",", ""))
        except ValueError:
            size = 0
        entries.append(RemoteFileEntry(path=name, size=size))
    return entries


def _scan_local_dir(root: Path) -> tuple[list[RemoteFileEntry], int]:
    entries: list[RemoteFileEntry] = []
    total = 0
    if root.is_file():
        st = root.stat()
        return [RemoteFileEntry(path=root.name, size=st.st_size, mtime=st.st_mtime)], st.st_size
    if not root.is_dir():
        return [], 0
    for cur, _, files in os.walk(root):
        cur_p = Path(cur)
        for fname in sorted(files):
            fp = cur_p / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            st = fp.stat()
            entries.append(
                RemoteFileEntry(
                    path=fp.relative_to(root).as_posix(),
                    size=st.st_size,
                    mtime=st.st_mtime,
                )
            )
            total += st.st_size
    return entries, total


def _merge_tree(src_root: Path, dest_root: Path) -> None:
    """Move contents of ``src_root`` into ``dest_root`` (creating/overwriting files)."""
    dest_root.mkdir(parents=True, exist_ok=True)
    for item in src_root.iterdir():
        target = dest_root / item.name
        if item.is_dir() and not item.is_symlink():
            if target.exists() and target.is_dir() and not target.is_symlink():
                _merge_tree(item, target)
            else:
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                shutil.move(str(item), str(target))
        else:
            if target.exists():
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))


_REMOTE_LIST_FILES_PROBE = r"""
import fnmatch, glob, json, os, posixpath
from pathlib import Path

cfg = json.loads(os.environ.get("LEVIN_LIST_CFG", "{}"))
raw_path = cfg["path"]
includes = cfg.get("include") or []
excludes = cfg.get("exclude") or []
base_dir_override = cfg.get("base_dir")

def _match(rel):
    p = rel.replace("\\", "/").lstrip("/")
    name = posixpath.basename(p)
    if includes and not any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(name, pat) for pat in includes):
        return False
    if excludes and any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(name, pat) for pat in excludes):
        return False
    return True

def _add_file(fp, rel, out, seen):
    try:
        if fp.is_symlink():
            return
        st = fp.stat(follow_symlinks=False)
    except OSError:
        return
    if not fp.is_file():
        return
    if not _match(rel):
        return
    rp = str(fp)
    if rp in seen:
        return
    seen.add(rp)
    out.append({"path": rel, "remote_path": rp, "size": st.st_size, "mtime": st.st_mtime})

out = []
seen = set()
expanded = sorted(glob.glob(raw_path, recursive=True)) if glob.has_magic(raw_path) else [raw_path]
if not expanded:
    print(json.dumps({"ok": True, "files": [], "base_dir": base_dir_override}))
    raise SystemExit(0)

is_magic = glob.has_magic(raw_path)
base_path = Path(base_dir_override).expanduser() if base_dir_override else None
for item in expanded:
    p = Path(item).expanduser()
    if not p.exists():
        continue
    if p.is_file():
        if is_magic and base_path is not None:
            try:
                rel = p.relative_to(base_path).as_posix()
            except ValueError:
                rel = p.name
        else:
            rel = p.name
        _add_file(p, rel, out, seen)
    elif p.is_dir():
        rel_root = base_path if (is_magic and base_path is not None) else p
        for cur, dirs, files in os.walk(p, followlinks=False):
            cur_p = Path(cur)
            dirs[:] = sorted(d for d in dirs if not (cur_p / d).is_symlink())
            for fn in sorted(files):
                fp = cur_p / fn
                try:
                    rel = fp.relative_to(rel_root).as_posix()
                except ValueError:
                    rel = fp.name
                _add_file(fp, rel, out, seen)

print(json.dumps({"ok": True, "files": out, "base_dir": str(base_path) if base_path else None}))
"""


def list_via_ssh(
    remote_path: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    timeout: float = 30.0,
) -> list[tuple[RemoteFileEntry, str]]:
    """Expand a remote path, directory, or glob over SSH.

    Returns ``[(RemoteFileEntry(path=rel_path, size=..., mtime=...), abs_remote_path), ...]``.
    """
    if not shutil.which("ssh"):
        raise ArtifactError("'ssh' executable was not found on PATH")
    base_dir = split_remote_glob(remote_path)[0] if has_glob(remote_path) else None
    cfg_json = json.dumps(
        {
            "path": remote_path,
            "include": list(include or ()),
            "exclude": list(exclude or ()),
            "base_dir": base_dir,
        }
    )
    argv = [
        "ssh",
        *_build_ssh_options(port=port, key=key),
        _format_ssh_remote_host(host, user),
        f"LEVIN_LIST_CFG={shlex.quote(cfg_json)} python3 -",
    ]
    proc = subprocess.run(
        argv,
        input=_REMOTE_LIST_FILES_PROBE,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise ArtifactError(f"SSH remote file expansion failed (exit {proc.returncode}): {err}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"Failed to parse SSH file list JSON: {exc}") from exc
    items: list[tuple[RemoteFileEntry, str]] = []
    for raw in payload.get("files", []):
        if isinstance(raw, Mapping) and raw.get("path") and raw.get("remote_path"):
            items.append(
                (
                    RemoteFileEntry(
                        path=str(raw["path"]),
                        size=int(raw.get("size", 0)),
                        mtime=float(raw["mtime"]) if raw.get("mtime") is not None else None,
                    ),
                    str(raw["remote_path"]),
                )
            )
    return items


def fetch_via_ssh(
    remote_path: str,
    output: Path | None = None,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    tool: str = "auto",
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    dry_run: bool = False,
    list_only: bool = False,
    single_file: bool = False,
) -> FetchResult:
    """Fetch or list remote file(s), directory, or glob over SSH (``rsync`` or ``scp``)."""
    chosen = choose_ssh_tool(tool)
    is_glob = has_glob(remote_path)
    glob_base, glob_pattern = split_remote_glob(remote_path) if is_glob else (remote_path, None)
    default_name = remote_basename(glob_base if is_glob else remote_path)
    dest = output if output is not None else Path(default_name)

    if chosen == "rsync":
        use_file_dest = single_file and not is_glob
        local_arg = str(_resolve_single_file_dest(output, remote_path)) if use_file_dest else f"{str(dest).rstrip(os.sep)}/"
        if not list_only and not dry_run and not use_file_dest:
            dest.mkdir(parents=True, exist_ok=True)
        elif not list_only and not dry_run and use_file_dest:
            Path(local_arg).parent.mkdir(parents=True, exist_ok=True)

        rsync_remote = glob_base if is_glob else remote_path
        argv = build_rsync_argv(
            rsync_remote,
            local_arg,
            host=host,
            user=user,
            port=port,
            key=key,
            include=include,
            exclude=exclude,
            glob_pattern=glob_pattern,
            dry_run=dry_run,
            list_only=list_only,
            trailing_slash=(is_glob or not use_file_dest),
        )
        if dry_run and not list_only:
            return FetchResult(
                via="ssh:rsync",
                remote_path=remote_path,
                local_path=str(Path(local_arg)),
                dry_run=True,
                command=argv,
            )

        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise ArtifactError(f"rsync failed (exit {proc.returncode}): {err}")

        if list_only:
            entries = _parse_rsync_list_output(proc.stdout)
            return FetchResult(
                via="ssh:rsync",
                remote_path=remote_path,
                local_path=None,
                files=entries,
                total_bytes=sum(e.size for e in entries),
                listed_only=True,
                command=argv,
            )

        entries, total = _scan_local_dir(Path(local_arg) if use_file_dest else dest)
        return FetchResult(
            via="ssh:rsync",
            remote_path=remote_path,
            local_path=str(Path(local_arg) if use_file_dest else dest),
            files=entries,
            total_bytes=total,
            command=argv,
        )

    # scp path: supports globs, --include/--exclude, and --list via read-only SSH resolver
    if is_glob or include or exclude or list_only:
        matched = list_via_ssh(
            remote_path,
            host=host,
            user=user,
            port=port,
            key=key,
            include=include,
            exclude=exclude,
        )
        entries = [entry for entry, _ in matched]
        total_matched = sum(e.size for e in entries)
        if list_only or dry_run:
            return FetchResult(
                via="ssh:scp",
                remote_path=remote_path,
                local_path=None if list_only else str(dest),
                files=entries,
                total_bytes=total_matched,
                dry_run=dry_run,
                listed_only=list_only,
            )
        if not matched:
            return FetchResult(
                via="ssh:scp",
                remote_path=remote_path,
                local_path=str(dest),
                files=[],
                total_bytes=0,
                warnings=[f"No remote files matched: {remote_path}"],
            )
        dest.mkdir(parents=True, exist_ok=True)
        dest_root = dest.resolve()
        last_argv: list[str] | None = None
        for entry, abs_remote in matched:
            rel = safe_local_relpath(entry.path)
            local_file = (dest_root / Path(*rel.parts)).resolve()
            if local_file != dest_root and dest_root not in local_file.parents:
                raise ArtifactSecurityError(f"Refusing to write outside destination directory: {entry.path!r}")
            local_file.parent.mkdir(parents=True, exist_ok=True)
            argv = build_scp_argv(
                abs_remote,
                str(local_file),
                host=host,
                user=user,
                port=port,
                key=key,
                recursive=False,
            )
            last_argv = argv
            proc = subprocess.run(argv, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()
                raise ArtifactError(f"scp failed for {abs_remote} (exit {proc.returncode}): {err}")
        return FetchResult(
            via="ssh:scp",
            remote_path=remote_path,
            local_path=str(dest),
            files=entries,
            total_bytes=total_matched,
            command=last_argv,
        )

    if single_file:
        target_file = _resolve_single_file_dest(output, remote_path)
        argv = build_scp_argv(
            remote_path,
            str(target_file),
            host=host,
            user=user,
            port=port,
            key=key,
            recursive=False,
        )
        if dry_run:
            return FetchResult(
                via="ssh:scp",
                remote_path=remote_path,
                local_path=str(target_file),
                dry_run=True,
                command=argv,
            )
        target_file.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise ArtifactError(f"scp failed (exit {proc.returncode}): {err}")
        entries, total = _scan_local_dir(target_file)
        return FetchResult(
            via="ssh:scp",
            remote_path=remote_path,
            local_path=str(target_file),
            files=entries,
            total_bytes=total,
            command=argv,
        )

    # Directory fetch via scp uses a sibling staging directory so contents land
    # directly inside ``dest`` consistently with HTTP and rsync.
    preview_argv = build_scp_argv(
        remote_path,
        str(dest),
        host=host,
        user=user,
        port=port,
        key=key,
        recursive=True,
    )
    if dry_run:
        return FetchResult(
            via="ssh:scp",
            remote_path=remote_path,
            local_path=str(dest),
            dry_run=True,
            command=preview_argv,
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".levin-scp-", dir=str(dest.parent)) as tmp_dir:
        staged = Path(tmp_dir) / remote_basename(remote_path)
        argv = build_scp_argv(
            remote_path,
            str(staged),
            host=host,
            user=user,
            port=port,
            key=key,
            recursive=True,
        )
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise ArtifactError(f"scp failed (exit {proc.returncode}): {err}")
        if staged.is_dir():
            _merge_tree(staged, dest)
        elif staged.is_file():
            target_file = _resolve_single_file_dest(output, remote_path)
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged), str(target_file))
            entries, total = _scan_local_dir(target_file)
            return FetchResult(
                via="ssh:scp",
                remote_path=remote_path,
                local_path=str(target_file),
                files=entries,
                total_bytes=total,
                command=argv,
            )

    entries, total = _scan_local_dir(dest)
    return FetchResult(
        via="ssh:scp",
        remote_path=remote_path,
        local_path=str(dest),
        files=entries,
        total_bytes=total,
        command=preview_argv,
    )


def build_rsync_push_argv(
    local_path: str,
    remote_path: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    dry_run: bool = False,
    is_dir: bool = True,
) -> list[str]:
    """Build argv for uploading files/directories via ``rsync`` over SSH."""
    argv = ["rsync", "-az"]
    if dry_run:
        argv.append("--dry-run")

    ssh_opts = _build_ssh_options(port=port, key=key)
    if ssh_opts:
        ssh_cmd = " ".join(["ssh", *(shlex.quote(o) for o in ssh_opts)])
        argv.extend(["-e", ssh_cmd])

    _append_rsync_filters(argv, include=include, exclude=exclude)

    src_arg = f"{local_path.rstrip(os.sep)}/" if is_dir else local_path
    remote_spec = _format_ssh_remote_host(host, user)
    dst_clean = f"{remote_path.rstrip('/')}/" if is_dir else remote_path
    argv.append(src_arg)
    argv.append(f"{remote_spec}:{shlex.quote(dst_clean)}")
    return argv


def build_scp_push_argv(
    local_path: str,
    remote_path: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    recursive: bool = True,
) -> list[str]:
    """Build argv for uploading files/directories via ``scp``."""
    argv = ["scp"]
    if recursive:
        argv.append("-r")
    if port is not None:
        argv.extend(["-P", str(port)])
    if key:
        argv.extend(["-i", key])
    remote_spec = _format_ssh_remote_host(host, user)
    argv.append(local_path)
    argv.append(f"{remote_spec}:{remote_path}")
    return argv


def push_via_ssh(
    local_path: Path,
    remote_path: str,
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    tool: str = "auto",
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    dry_run: bool = False,
) -> FetchResult:
    """Upload a local file or directory to a remote server via ``rsync`` (preferred) or ``scp``."""
    src = local_path.expanduser()
    if not src.exists():
        raise ArtifactError(f"Local path not found: {src}")

    is_dir = src.is_dir()
    chosen = choose_ssh_tool(tool)
    if (include or exclude) and chosen != "rsync":
        raise ArtifactError(
            "--include/--exclude filters over SSH require 'rsync' (install rsync or use --via http)"
        )

    if is_dir:
        raw_entries, _, skipped, _ = _collect_entries(src)
        entries = [e for e in raw_entries if matches_filters(e.path, include=include, exclude=exclude)]
        warnings = [f"Skipped {skipped} local symlink(s)"] if skipped else []
    else:
        st = src.stat()
        entries = [RemoteFileEntry(path=src.name, size=st.st_size, mtime=st.st_mtime)]
        warnings = []
    total_bytes = sum(e.size for e in entries)

    if chosen == "rsync":
        argv = build_rsync_push_argv(
            str(src),
            remote_path,
            host=host,
            user=user,
            port=port,
            key=key,
            include=include,
            exclude=exclude,
            dry_run=dry_run,
            is_dir=is_dir,
        )
        if dry_run:
            return FetchResult(
                via="ssh:rsync",
                remote_path=remote_path,
                local_path=str(src),
                files=entries,
                total_bytes=total_bytes,
                dry_run=True,
                command=argv,
                warnings=warnings,
            )
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise ArtifactError(f"rsync push failed (exit {proc.returncode}): {err}")
        return FetchResult(
            via="ssh:rsync",
            remote_path=remote_path,
            local_path=str(src),
            files=entries,
            total_bytes=total_bytes,
            command=argv,
            warnings=warnings,
        )

    argv = build_scp_push_argv(
        str(src),
        remote_path,
        host=host,
        user=user,
        port=port,
        key=key,
        recursive=is_dir,
    )
    if dry_run:
        return FetchResult(
            via="ssh:scp",
            remote_path=remote_path,
            local_path=str(src),
            files=entries,
            total_bytes=total_bytes,
            dry_run=True,
            command=argv,
            warnings=warnings,
        )
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise ArtifactError(f"scp push failed (exit {proc.returncode}): {err}")
    return FetchResult(
        via="ssh:scp",
        remote_path=remote_path,
        local_path=str(src),
        files=entries,
        total_bytes=total_bytes,
        command=argv,
        warnings=warnings,
    )


_REMOTE_STATUS_PROBE = r"""
import json, os, platform, shutil, socket, subprocess, time
from pathlib import Path

cfg = json.loads(os.environ.get("LEVIN_STATUS_PROBE_CFG", "{}")) if os.environ.get("LEVIN_STATUS_PROBE_CFG") else {}
disk_paths = [Path(p) for p in cfg.get("disks", []) if p] or [Path("/"), Path.home()]
job_dirs = [Path(p) for p in cfg.get("job_dirs", []) if p]
active_states = {"queued", "pending", "running", "in_progress", "starting", "submitted"}
markers = ("levin-mcp-http", "mcp/runner/server.py", "mcp/pyrosetta/server.py", "mcp/molprobity/server.py",
           "alphafold", "protenix", "bioemu", "proteinmpnn", "ligandmpnn", "thermompnn", "proteinhunter",
           "pallatom", "opendde", "gromacs", "gmx_mpi", "gmx ", "boltz")
warnings = []
gpus = []
gpu_procs = []

def _num(v):
    s = (v or "").strip()
    if not s or s.lower() in {"[n/a]", "n/a", "[not supported]"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None

if shutil.which("nvidia-smi"):
    g = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=False
    )
    if g.returncode == 0:
        for line in g.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 8:
                continue
            mu, mt, mf = _num(parts[2]), _num(parts[3]), _num(parts[4])
            if mf is None and mt is not None and mu is not None:
                mf = max(0.0, mt - mu)
            mp = round((mu / mt) * 100.0, 1) if (mu is not None and mt) else None
            gpus.append({
                "index": int(_num(parts[0]) or 0), "name": parts[1],
                "memory_used_mb": round(mu, 1) if mu is not None else None,
                "memory_total_mb": round(mt, 1) if mt is not None else None,
                "memory_free_mb": round(mf, 1) if mf is not None else None,
                "memory_used_percent": mp,
                "utilization_gpu_percent": _num(parts[5]),
                "utilization_memory_percent": _num(parts[6]),
                "temperature_c": _num(parts[7]),
                "power_draw_w": _num(parts[8]) if len(parts) > 8 else None,
                "power_limit_w": _num(parts[9]) if len(parts) > 9 else None,
            })
            if (mp is not None and mp >= 80.0) or (mf is not None and mf < 6144):
                warnings.append(f"GPU {int(_num(parts[0]) or 0)} ({parts[1]}) low free VRAM: {mf:.0f} MB free ({mp:.1f}% used)" if mf is not None and mp is not None else f"GPU {parts[1]} high VRAM usage")
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=5, check=False)
    if p.returncode == 0:
        for line in p.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                gpu_procs.append({"pid": int(parts[0]), "process_name": parts[1], "used_memory_mb": _num(parts[2])})
else:
    warnings.append("nvidia-smi not found on PATH; GPU metrics unavailable")

mem = {"total_bytes": None, "available_bytes": None, "used_bytes": None, "used_percent": None}
mi = Path("/proc/meminfo")
if mi.is_file():
    vals = {}
    for line in mi.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, r = line.split(":", 1)
            toks = r.strip().split()
            if toks and toks[0].isdigit():
                vals[k.strip()] = int(toks[0]) * 1024
    tot, avail = vals.get("MemTotal"), vals.get("MemAvailable", vals.get("MemFree"))
    if tot is not None and avail is not None:
        used = max(0, tot - avail)
        mem = {"total_bytes": tot, "available_bytes": avail, "used_bytes": used, "used_percent": round(used / tot * 100.0, 1) if tot else None}
        if mem["used_percent"] is not None and mem["used_percent"] >= 90.0:
            warnings.append(f"High memory usage: {mem['used_percent']:.1f}% used")

disks, seen_dev = [], set()
for raw in disk_paths:
    t = raw.expanduser()
    while not t.exists() and t != t.parent:
        t = t.parent
    try:
        st = os.stat(t)
        key = (st.st_dev, st.st_ino)
        if key in seen_dev:
            continue
        seen_dev.add(key)
        u = shutil.disk_usage(t)
        pct = round(u.used / u.total * 100.0, 1) if u.total else None
        disks.append({"path": str(raw), "total_bytes": u.total, "used_bytes": u.used, "free_bytes": u.free, "used_percent": pct})
        if pct is not None and pct >= 90.0:
            warnings.append(f"High disk usage on {raw}: {pct:.1f}% used")
    except OSError:
        pass

gpu_mem_by_pid = {x["pid"]: x["used_memory_mb"] for x in gpu_procs}
rprocs = []
ps = subprocess.run(["ps", "-eo", "pid=,pcpu=,pmem=,etime=,args="], capture_output=True, text=True, timeout=5, check=False)
if ps.returncode == 0:
    for line in ps.stdout.splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid == os.getpid():
            continue
        cmd = parts[4]
        low = cmd.lower()
        if "serve-artifacts" in low:
            continue
        if pid in gpu_mem_by_pid or any(m in low for m in markers):
            rprocs.append({"pid": pid, "cpu_percent": float(parts[1]), "mem_percent": float(parts[2]), "elapsed": parts[3], "gpu_memory_mb": gpu_mem_by_pid.get(pid), "command": cmd[:220]})

envs_root = Path.home() / ".levin" / "plugins" / "envs"
if envs_root.is_dir():
    for rt in sorted(envs_root.glob("*/*/*/runtime-data")):
        if rt.is_dir() and rt not in job_dirs:
            job_dirs.append(rt)

jobs, seen_jobs, scanned = [], set(), 0
for root in job_dirs:
    if not root.is_dir():
        continue
    rdepth = len(root.parts)
    for cur, dirs, files in os.walk(root, followlinks=False):
        if len(Path(cur).parts) - rdepth >= 4:
            dirs[:] = []
        for fn in sorted(files):
            if not fn.endswith(".json") or scanned >= 500:
                continue
            fp = Path(cur) / fn
            try:
                if fp.is_symlink():
                    continue
                st = fp.stat(follow_symlinks=False)
                if st.st_size == 0 or st.st_size > 262144:
                    continue
                scanned += 1
                data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            q = [data]
            while q:
                n = q.pop(0)
                stt = next((n.get(k) for k in ("status", "state", "job_status") if isinstance(n.get(k), str) and n.get(k).strip()), None)
                jid = next((n.get(k) for k in ("job_id", "jobId", "id") if isinstance(n.get(k), str) and n.get(k).strip()), None)
                if stt and jid and stt.strip().lower() in active_states:
                    plug = next((n.get(k) for k in ("plugin", "plugin_id", "pluginId") if isinstance(n.get(k), str) and n.get(k).strip()), None)
                    k = (plug, jid.strip())
                    if k not in seen_jobs:
                        seen_jobs.add(k)
                        od = next((n.get(k2) for k2 in ("output_dir", "outputDir") if isinstance(n.get(k2), str) and n.get(k2).strip()), None)
                        jobs.append({"job_id": jid.strip(), "status": stt.strip(), "plugin": plug, "output_dir": od, "source_file": str(fp), "mtime": st.st_mtime})
                    break
                for ck in ("result", "data", "job", "status", "payload", "artifact", "artifacts"):
                    if isinstance(n.get(ck), dict):
                        q.append(n[ck])
jobs.sort(key=lambda x: float(x.get("mtime") or 0), reverse=True)

l1 = l5 = l15 = None
try:
    l1, l5, l15 = (round(x, 2) for x in os.getloadavg())
except Exception:
    pass

print(json.dumps({
    "ok": True,
    "hostname": socket.gethostname(),
    "platform": platform.platform(),
    "timestamp": time.time(),
    "gpus": gpus,
    "gpu_processes": gpu_procs,
    "cpu": {"cores": os.cpu_count(), "load_1m": l1, "load_5m": l5, "load_15m": l15},
    "memory": mem,
    "disks": disks,
    "running_processes": rprocs,
    "active_jobs": jobs,
    "warnings": warnings,
}))
"""


def build_ssh_status_argv(
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    disk_paths: Sequence[str] = (),
    job_dirs: Sequence[str] = (),
) -> list[str]:
    """Build argv for running the read-only status probe over SSH."""
    if not shutil.which("ssh"):
        raise ArtifactError("'ssh' executable was not found on PATH")
    argv = ["ssh", *_build_ssh_options(port=port, key=key), _format_ssh_remote_host(host, user)]
    cfg_json = json.dumps({"disks": list(disk_paths), "job_dirs": list(job_dirs)})
    argv.append(f"LEVIN_STATUS_PROBE_CFG={shlex.quote(cfg_json)} python3 -")
    return argv


def status_via_ssh(
    *,
    host: str,
    user: str | None = None,
    port: int | None = None,
    key: str | None = None,
    disk_paths: Sequence[str] = (),
    job_dirs: Sequence[str] = (),
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Run the read-only GPU/CPU/memory/disk/jobs status probe over SSH."""
    argv = build_ssh_status_argv(
        host=host,
        user=user,
        port=port,
        key=key,
        disk_paths=disk_paths,
        job_dirs=job_dirs,
    )
    proc = subprocess.run(
        argv,
        input=_REMOTE_STATUS_PROBE,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise ArtifactError(f"SSH status probe failed (exit {proc.returncode}): {err}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"Failed to parse SSH status JSON: {exc}; output={proc.stdout[:200]!r}") from exc


def format_status_report(report: Mapping[str, Any], *, via: str) -> str:
    """Render server status JSON into a compact, readable terminal report."""

    def _fmt_bytes_local(num: Any) -> str:
        if num is None:
            return "-"
        val = float(num)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if val < 1024 or unit == "TB":
                return f"{int(val)} {unit}" if unit == "B" else f"{val:.1f} {unit}"
            val /= 1024
        return f"{num} B"

    lines: list[str] = []
    hostname = report.get("hostname", "unknown")
    lines.append(f"Server: {hostname} (via {via})")

    # GPU
    gpus = report.get("gpus") or []
    if gpus:
        lines.append("\nGPU:")
        for g in gpus:
            used = g.get("memory_used_mb")
            total = g.get("memory_total_mb")
            free = g.get("memory_free_mb")
            pct = g.get("memory_used_percent")
            util = g.get("utilization_gpu_percent")
            temp = g.get("temperature_c")
            pdraw = g.get("power_draw_w")
            plim = g.get("power_limit_w")
            vram_s = (
                f"{used / 1024:.1f}/{total / 1024:.1f} GB ({free / 1024:.1f} GB free, {pct:.1f}%)"
                if used is not None and total is not None and free is not None and pct is not None
                else "n/a"
            )
            extra = []
            if util is not None:
                extra.append(f"util {util:.0f}%")
            if temp is not None:
                extra.append(f"{temp:.0f}°C")
            if pdraw is not None and plim is not None:
                extra.append(f"{pdraw:.0f}/{plim:.0f}W")
            lines.append(
                f"  [{g.get('index', 0)}] {g.get('name', 'GPU')}  VRAM: {vram_s}"
                + (f"  {'  '.join(extra)}" if extra else "")
            )
    else:
        lines.append("\nGPU: unavailable")

    # CPU & Memory
    cpu = report.get("cpu") or {}
    mem = report.get("memory") or {}
    load_s = (
        f"{cpu.get('load_1m')}, {cpu.get('load_5m')}, {cpu.get('load_15m')}"
        if cpu.get("load_1m") is not None
        else "-"
    )
    mem_s = (
        f"{_fmt_bytes_local(mem.get('used_bytes'))}/{_fmt_bytes_local(mem.get('total_bytes'))} "
        f"({_fmt_bytes_local(mem.get('available_bytes'))} free, {mem.get('used_percent'):.1f}%)"
        if mem.get("total_bytes") is not None and mem.get("used_percent") is not None
        else "-"
    )
    lines.append(f"\nCPU: {cpu.get('cores') or '-'} cores  load: {load_s}")
    lines.append(f"RAM: {mem_s}")

    # Disks
    disks = report.get("disks") or []
    if disks:
        lines.append("\nDisk:")
        for d in disks:
            pct = f"{d['used_percent']:.1f}%" if d.get("used_percent") is not None else "-"
            lines.append(
                f"  {d.get('path')}: {_fmt_bytes_local(d.get('free_bytes'))} free / "
                f"{_fmt_bytes_local(d.get('total_bytes'))} ({pct} used)"
            )

    # Active jobs
    jobs = report.get("active_jobs") or []
    lines.append(f"\nActive jobs ({len(jobs)}):")
    if jobs:
        for j in jobs:
            plug = f"[{j['plugin']}] " if j.get("plugin") else ""
            od = f" -> {j['output_dir']}" if j.get("output_dir") else ""
            lines.append(f"  {plug}{j.get('job_id')}  status={j.get('status')}{od}")
    else:
        lines.append("  (none detected in runtime-data/job dirs)")

    # Running processes
    rprocs = report.get("running_processes") or []
    lines.append(f"\nRunning Levin/GPU processes ({len(rprocs)}):")
    if rprocs:
        for p in rprocs:
            vram = f"  VRAM={p['gpu_memory_mb']:.0f}MB" if p.get("gpu_memory_mb") is not None else ""
            lines.append(
                f"  PID {p.get('pid'):<7} cpu={p.get('cpu_percent', 0):.1f}% mem={p.get('mem_percent', 0):.1f}% "
                f"elapsed={p.get('elapsed', '-')}{vram}  {p.get('command', '')}"
            )
    else:
        lines.append("  (none)")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("\nWarnings:")
        for w in warnings:
            lines.append(f"  ! {w}")

    return "\n".join(lines)
