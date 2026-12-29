#!/usr/bin/env python3
"""Scan ~/.levin/plugins/envs and generate systemd EnvironmentFile (.env) files.

Read-only by default (dry-run). Pass ``--write`` to actually write files into
``~/.config/levin-mcp-http/`` (and ``--force`` to overwrite existing files).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PORTS: dict[str, int] = {
    "proteinmpnn": 8201,
    "ligandmpnn": 8202,
    "protenix-v2": 8203,
    "pyrosetta": 8204,
    "gromacs": 8205,
    "opendde-preview": 8206,
    "proteinhunter": 8207,
    "thermompnn": 8208,
    "molprobity": 8209,
    "alphafold3": 8210,
    "pallatom-ligand": 8211,
    "bioemu2": 8212,
}

ENTRY_OVERRIDES: dict[str, str] = {
    "pyrosetta": "mcp/pyrosetta/server.py",
    "molprobity": "mcp/molprobity/server.py",
}
DEFAULT_ENTRY = "mcp/runner/server.py"


@dataclass(frozen=True)
class DiscoveredPlugin:
    plugin_id: str
    version: str
    release_root: Path
    runtime_data_dir: Path
    python_bin: Path
    model_cache_dir: Path
    mcp_entry: str
    port: int
    updated_at: int
    metadata_file: Path
    warnings: tuple[str, ...] = ()


def _expand_path(raw: str, *, home_dir: Path) -> Path:
    if raw == "~":
        return home_dir
    if raw.startswith("~/"):
        return home_dir / raw[2:]
    return Path(raw)


def _detect_entry(plugin_id: str, release_root: Path) -> str:
    preferred = ENTRY_OVERRIDES.get(plugin_id, DEFAULT_ENTRY)
    if (release_root / preferred).is_file():
        return preferred
    alt = f"mcp/{plugin_id}/server.py"
    if (release_root / alt).is_file():
        return alt
    return preferred


def scan_installed_plugins(
    envs_dir: Path,
    *,
    models_dir: Path,
    home_dir: Path | None = None,
    base_extra_port: int = 8213,
) -> list[DiscoveredPlugin]:
    """Scan ``envs_dir`` for ready ``.levin-runtime.json`` deployments."""
    resolved_home = Path.home() if home_dir is None else home_dir
    if not envs_dir.is_dir():
        return []

    latest_by_plugin: dict[str, tuple[int, Path, dict[str, Any]]] = {}
    for meta_path in sorted(envs_dir.glob("*/*/*/.levin-runtime.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("status") != "ready":
            continue
        plugin_id = str(data.get("pluginId") or meta_path.parents[2].name).strip()
        if not plugin_id:
            continue
        ts = int(data.get("updatedAt") or data.get("createdAt") or 0)
        prev = latest_by_plugin.get(plugin_id)
        if prev is None or ts >= prev[0]:
            latest_by_plugin[plugin_id] = (ts, meta_path, data)

    used_ports = set(DEFAULT_PORTS.values())
    next_port = base_extra_port

    discovered: list[DiscoveredPlugin] = []
    for plugin_id in sorted(
        latest_by_plugin,
        key=lambda pid: (DEFAULT_PORTS.get(pid, 999999), pid),
    ):
        ts, meta_path, data = latest_by_plugin[plugin_id]
        spec_dir = meta_path.parent

        raw_release = data.get("releaseRoot")
        if isinstance(raw_release, str) and raw_release.strip():
            release_root = _expand_path(raw_release.strip(), home_dir=resolved_home)
        else:
            bundle_hash = str(data.get("bundleSourceHash") or "").strip()
            release_root = spec_dir / "releases" / bundle_hash if bundle_hash else spec_dir / "releases"

        raw_env = data.get("envPath")
        if isinstance(raw_env, str) and raw_env.strip():
            venv_dir = _expand_path(raw_env.strip(), home_dir=resolved_home)
        else:
            venv_dir = spec_dir / "venv"

        python_bin = venv_dir / "bin" / "python"
        runtime_data_dir = spec_dir / "runtime-data"
        model_cache_dir = models_dir / plugin_id / ".cache"
        mcp_entry = _detect_entry(plugin_id, release_root)

        if plugin_id in DEFAULT_PORTS:
            port = DEFAULT_PORTS[plugin_id]
        else:
            while next_port in used_ports:
                next_port += 1
            port = next_port
            used_ports.add(port)

        warnings: list[str] = []
        if not release_root.is_dir():
            warnings.append(f"release directory not found: {release_root}")
        if not python_bin.is_file():
            warnings.append(f"python binary not found: {python_bin}")
        if not (release_root / mcp_entry).is_file():
            warnings.append(f"MCP entry not found: {release_root / mcp_entry}")
        if not runtime_data_dir.is_dir():
            warnings.append(f"runtime-data directory not found: {runtime_data_dir}")

        discovered.append(
            DiscoveredPlugin(
                plugin_id=plugin_id,
                version=str(data.get("bundleVersion") or "0.0.0"),
                release_root=release_root,
                runtime_data_dir=runtime_data_dir,
                python_bin=python_bin,
                model_cache_dir=model_cache_dir,
                mcp_entry=mcp_entry,
                port=port,
                updated_at=ts,
                metadata_file=meta_path,
                warnings=tuple(warnings),
            )
        )

    return discovered


def render_env_file(plugin: DiscoveredPlugin, *, preserved_auth_line: str | None = None) -> str:
    """Render systemd EnvironmentFile content for one plugin."""
    lines = [
        f"LEVIN_PLUGIN_ROOT={plugin.release_root}",
        f"LEVIN_PLUGIN_RUNTIME_DATA_DIR={plugin.runtime_data_dir}",
        f"LEVIN_PLUGIN_PYTHON={plugin.python_bin}",
        f"LEVIN_PLUGIN_ID={plugin.plugin_id}",
        f"LEVIN_PLUGIN_VERSION={plugin.version}",
        "LEVIN_PLUGIN_CONTRACT_VERSION=3",
        "LEVIN_PLUGIN_SDK_ABI_VERSION=3",
        f"LEVIN_PLUGIN_MODEL_CACHE_DIR={plugin.model_cache_dir}",
        f"MCP_ENTRY={plugin.mcp_entry}",
        f"MCP_PROXY_PORT={plugin.port}",
    ]
    if preserved_auth_line:
        lines.append(preserved_auth_line)
    return "\n".join(lines) + "\n"


def _extract_auth_line(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("MCP_PROXY_AUTH_TOKEN="):
            return line.strip()
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan ~/.levin/plugins/envs for ready Levin plugins and generate "
            "~/.config/levin-mcp-http/<plugin>.env files (dry-run by default)."
        )
    )
    parser.add_argument(
        "--envs-dir",
        type=Path,
        default=Path.home() / ".levin" / "plugins" / "envs",
        help="Path to Levin plugin envs directory (default: ~/.levin/plugins/envs)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path.home() / ".levin" / "plugins" / "models",
        help="Path to Levin plugin models directory (default: ~/.levin/plugins/models)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".config" / "levin-mcp-http",
        help="Directory to write <plugin>.env files (default: ~/.config/levin-mcp-http)",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        dest="plugins",
        help="Filter to specific plugin ID(s); may be repeated",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write .env files to --output-dir (default is read-only dry-run)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .env files when used with --write",
    )
    parser.add_argument(
        "--show-content",
        action="store_true",
        help="Print full rendered .env contents in dry-run output",
    )
    args = parser.parse_args(argv)

    plugins = scan_installed_plugins(
        args.envs_dir.expanduser(),
        models_dir=args.models_dir.expanduser(),
    )
    if args.plugins:
        wanted = set(args.plugins)
        plugins = [p for p in plugins if p.plugin_id in wanted]

    if not plugins:
        print(f"No ready Levin plugins found under {args.envs_dir.expanduser()}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.expanduser()
    if args.write:
        output_dir.mkdir(parents=True, exist_ok=True)

    mode = "WRITE" if args.write else "DRY-RUN"
    print(f"[{mode}] Found {len(plugins)} ready Levin plugin(s) -> {output_dir}\n")
    print(f"{'PLUGIN':<17} {'VERSION':<8} {'PORT':<5} {'ENTRY':<24} {'ACTION'}")
    print("-" * 76)

    written = 0
    skipped = 0
    for plugin in plugins:
        dest = output_dir / f"{plugin.plugin_id}.env"
        exists = dest.exists()
        preserved_auth = _extract_auth_line(dest) if (exists and args.force) else None
        content = render_env_file(plugin, preserved_auth_line=preserved_auth)

        if args.write:
            if exists and not args.force:
                action = "SKIP (exists; pass --force)"
                skipped += 1
            else:
                dest.write_text(content, encoding="utf-8")
                action = "OVERWRITE" if exists else "WRITE"
                written += 1
        else:
            action = "would overwrite (--force)" if exists else "would create"

        print(
            f"{plugin.plugin_id:<17} {plugin.version:<8} {plugin.port:<5} {plugin.mcp_entry:<24} {action}"
        )
        for warning in plugin.warnings:
            print(f"  ! warning: {warning}")
        if not args.write and args.show_content:
            print(f"--- {dest} ---")
            print(content.rstrip())
            print()

    if args.write:
        print(f"\nDone: wrote {written}, skipped {skipped}.")
        print(
            "Next: systemctl --user daemon-reload && "
            "systemctl --user enable --now "
            + " ".join(f"levin-mcp-http@{p.plugin_id}.service" for p in plugins)
        )
    else:
        print("\nDry-run only; no files were modified. Re-run with --write to generate .env files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
