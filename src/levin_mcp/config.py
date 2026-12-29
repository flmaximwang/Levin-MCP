"""Configuration loading and precedence resolution for levin-mcp."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .plugins import DEFAULT_ENTRY, PLUGINS, PluginSpec, UnknownPluginError, PLUGIN_BY_NAME

DEFAULT_HOST = "127.0.0.1"
DEFAULT_SCHEME = "http"
DEFAULT_PATH = "/mcp"
DEFAULT_TIMEOUT = 30.0
DEFAULT_ARTIFACT_PORT = 8220
DEFAULT_FETCH_VIA = "auto"
DEFAULT_SSH_TOOL = "auto"

ENV_CONFIG = "LEVIN_MCP_CONFIG"
ENV_HOST = "LEVIN_MCP_HOST"
ENV_SCHEME = "LEVIN_MCP_SCHEME"
ENV_PATH = "LEVIN_MCP_PATH"
ENV_TOKEN = "LEVIN_MCP_TOKEN"
ENV_TOKEN_ENV = "LEVIN_MCP_TOKEN_ENV"
ENV_NO_VERIFY_SSL = "LEVIN_MCP_NO_VERIFY_SSL"
ENV_TIMEOUT = "LEVIN_MCP_TIMEOUT"

ENV_FETCH_VIA = "LEVIN_MCP_FETCH_VIA"
ENV_ARTIFACT_URL = "LEVIN_MCP_ARTIFACT_URL"
ENV_ARTIFACT_PORT = "LEVIN_MCP_ARTIFACT_PORT"
ENV_ARTIFACT_TOKEN = "LEVIN_MCP_ARTIFACT_TOKEN"
ENV_ARTIFACT_TOKEN_ENV = "LEVIN_MCP_ARTIFACT_TOKEN_ENV"
ENV_SSH_HOST = "LEVIN_MCP_SSH_HOST"
ENV_SSH_USER = "LEVIN_MCP_SSH_USER"
ENV_SSH_PORT = "LEVIN_MCP_SSH_PORT"
ENV_SSH_KEY = "LEVIN_MCP_SSH_KEY"
ENV_SSH_TOOL = "LEVIN_MCP_SSH_TOOL"

VALID_FETCH_VIAS = {"auto", "ssh", "http"}
VALID_SSH_TOOLS = {"auto", "rsync", "scp"}

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", ""}


class ConfigError(ValueError):
    """Raised when configuration or CLI connection options are invalid."""


@dataclass(frozen=True)
class CLIOverrides:
    """Optional connection overrides supplied via CLI flags."""

    host: str | None = None
    port: int | None = None
    url: str | None = None
    token: str | None = None
    token_env: str | None = None
    no_verify_ssl: bool | None = None
    timeout: float | None = None
    config_path: str | None = None


@dataclass(frozen=True)
class ArtifactCLIOverrides:
    """Optional artifact fetch overrides supplied via CLI flags."""

    via: str | None = None
    host: str | None = None
    artifact_url: str | None = None
    artifact_port: int | None = None
    artifact_token: str | None = None
    artifact_token_env: str | None = None
    token: str | None = None
    token_env: str | None = None
    no_verify_ssl: bool | None = None
    timeout: float | None = None
    ssh_host: str | None = None
    ssh_user: str | None = None
    ssh_port: int | None = None
    ssh_key: str | None = None
    ssh_tool: str | None = None
    config_path: str | None = None


@dataclass(frozen=True)
class ResolvedArtifactTarget:
    """Fully resolved transport configuration for fetching remote artifacts."""

    via: str  # resolved effective transport: "ssh" or "http"
    via_source: str
    artifact_url: str
    artifact_url_explicit: bool
    artifact_token: str | None
    artifact_token_source: str | None
    no_verify_ssl: bool
    timeout: float
    ssh_host: str
    ssh_user: str | None
    ssh_port: int | None
    ssh_key: str | None
    ssh_tool: str  # "auto" | "rsync" | "scp"


@dataclass(frozen=True)
class ResolvedTarget:
    """Fully resolved connection target for a Levin MCP plugin."""

    plugin: str
    url: str
    host: str
    port: int | None
    token: str | None
    token_source: str | None
    no_verify_ssl: bool
    timeout: float
    entry: str
    description: str
    gpu: bool = True
    notes: str = ""


def default_config_path() -> Path:
    """Return the default user config path (~/.config/levin-mcp/config.toml)."""
    return Path.home() / ".config" / "levin-mcp" / "config.toml"


def resolve_config_path(
    explicit_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, bool]:
    """Return ``(path, is_explicit)`` using CLI > LEVIN_MCP_CONFIG > default."""
    environ = os.environ if env is None else env
    if explicit_path:
        return Path(explicit_path).expanduser(), True
    env_path = environ.get(ENV_CONFIG, "").strip()
    if env_path:
        return Path(env_path).expanduser(), True
    return default_config_path(), False


def load_config_file(
    explicit_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, dict[str, Any], bool]:
    """Load TOML config if present.

    Returns ``(path, data, exists)``. Raises ``ConfigError`` if an explicit
    config path does not exist or if the file contains invalid TOML.
    """
    path, is_explicit = resolve_config_path(explicit_path, env=env)
    if not path.exists():
        if is_explicit:
            raise ConfigError(f"Config file not found: {path}")
        return path, {}, False
    try:
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid config file {path}: top-level must be a TOML table")
    return path, data, True


def _parse_bool(value: Any, *, source: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUTHY:
            return True
        if lowered in _FALSY:
            return False
    raise ConfigError(f"Invalid boolean value for {source}: {value!r}")


def _parse_timeout(value: Any, *, source: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid timeout for {source}: {value!r}") from exc
    if parsed <= 0:
        raise ConfigError(f"Timeout for {source} must be > 0, got {parsed}")
    return parsed


def _parse_port(value: Any, *, source: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid port for {source}: {value!r}") from exc
    if not (1 <= parsed <= 65535):
        raise ConfigError(f"Port for {source} must be between 1 and 65535, got {parsed}")
    return parsed


def _format_host(host: str) -> str:
    clean = host.strip()
    if ":" in clean and not (clean.startswith("[") and clean.endswith("]")):
        return f"[{clean}]"
    return clean


def _normalize_path(path: str) -> str:
    clean = path.strip() or DEFAULT_PATH
    return clean if clean.startswith("/") else f"/{clean}"


def configured_plugins(config_data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract the ``[plugins.<name>]`` section from parsed config."""
    raw = config_data.get("plugins")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("Config section [plugins] must be a table")
    result: dict[str, dict[str, Any]] = {}
    for name, value in raw.items():
        if not isinstance(value, dict):
            raise ConfigError(f"Config section [plugins.{name}] must be a table")
        result[str(name)] = dict(value)
    return result


def all_plugin_specs(config_data: Mapping[str, Any] | None = None) -> list[PluginSpec]:
    """Return built-in plugins followed by any custom plugins declared in config."""
    specs = list(PLUGINS)
    if not config_data:
        return specs
    custom = configured_plugins(config_data)
    for name, entry_cfg in custom.items():
        if name in PLUGIN_BY_NAME:
            continue
        port = int(entry_cfg["port"]) if "port" in entry_cfg else 0
        specs.append(
            PluginSpec(
                name=name,
                port=port,
                entry=str(entry_cfg.get("entry", DEFAULT_ENTRY)),
                description=str(entry_cfg.get("description", "Custom configured Levin plugin")),
                gpu=bool(entry_cfg.get("gpu", True)),
                notes=str(entry_cfg.get("notes", "")),
                default_path=str(entry_cfg.get("path", DEFAULT_PATH)),
            )
        )
    return specs


def _resolve_token(
    cli: CLIOverrides,
    env: Mapping[str, str],
    plugin_cfg: Mapping[str, Any],
    global_cfg: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve Bearer token with precedence: CLI > env > config (plugin > global)."""
    if cli.token is not None and cli.token_env is not None:
        raise ConfigError("Cannot specify both --token and --token-env")

    if cli.token is not None:
        if not cli.token:
            raise ConfigError("--token must not be empty")
        return cli.token, "cli:--token"

    if cli.token_env is not None:
        val = env.get(cli.token_env)
        if not val:
            raise ConfigError(
                f"Environment variable {cli.token_env!r} specified by --token-env is not set or empty"
            )
        return val, f"cli:--token-env:{cli.token_env}"

    env_token = env.get(ENV_TOKEN)
    if env_token:
        return env_token, f"env:{ENV_TOKEN}"

    env_token_var = env.get(ENV_TOKEN_ENV, "").strip()
    if env_token_var:
        val = env.get(env_token_var)
        if not val:
            raise ConfigError(
                f"Environment variable {env_token_var!r} referenced by {ENV_TOKEN_ENV} is not set or empty"
            )
        return val, f"env:{ENV_TOKEN_ENV}->{env_token_var}"

    for scope_name, cfg in (("config:plugin", plugin_cfg), ("config:global", global_cfg)):
        if cfg.get("token"):
            return str(cfg["token"]), f"{scope_name}:token"
        cfg_token_env = str(cfg.get("token_env", "")).strip()
        if cfg_token_env:
            val = env.get(cfg_token_env)
            if not val:
                raise ConfigError(
                    f"Environment variable {cfg_token_env!r} referenced by {scope_name}.token_env is not set or empty"
                )
            return val, f"{scope_name}:token_env->{cfg_token_env}"

    return None, None


def resolve_target(
    plugin_name: str,
    *,
    cli: CLIOverrides | None = None,
    env: Mapping[str, str] | None = None,
    config_data: Mapping[str, Any] | None = None,
) -> ResolvedTarget:
    """Resolve URL, auth token, SSL, and timeout for a plugin."""
    overrides = cli or CLIOverrides()
    environ = os.environ if env is None else env
    if config_data is None:
        _, config_data, _ = load_config_file(overrides.config_path, env=environ)

    custom_map = configured_plugins(config_data)
    plugin_cfg = custom_map.get(plugin_name, {})
    builtin = PLUGIN_BY_NAME.get(plugin_name)

    if builtin is None and not plugin_cfg and overrides.url is None and overrides.port is None:
        available = [spec.name for spec in all_plugin_specs(config_data)]
        raise UnknownPluginError(plugin_name, available=available)

    # Host precedence: CLI > env > config (plugin > global) > default
    env_host = environ.get(ENV_HOST, "").strip() or None
    cfg_plugin_host = str(plugin_cfg["host"]).strip() if "host" in plugin_cfg else None
    cfg_global_host = str(config_data["host"]).strip() if "host" in config_data else None
    host = overrides.host or env_host or cfg_plugin_host or cfg_global_host or DEFAULT_HOST

    # Scheme precedence: env > config (plugin > global) > default
    env_scheme = environ.get(ENV_SCHEME, "").strip() or None
    cfg_plugin_scheme = str(plugin_cfg["scheme"]).strip() if "scheme" in plugin_cfg else None
    cfg_global_scheme = str(config_data["scheme"]).strip() if "scheme" in config_data else None
    scheme = env_scheme or cfg_plugin_scheme or cfg_global_scheme or DEFAULT_SCHEME

    # Path precedence: env > config (plugin > global) > builtin default > /mcp
    env_path = environ.get(ENV_PATH, "").strip() or None
    cfg_plugin_path = str(plugin_cfg["path"]).strip() if "path" in plugin_cfg else None
    cfg_global_path = str(config_data["path"]).strip() if "path" in config_data else None
    raw_path = (
        env_path
        or cfg_plugin_path
        or cfg_global_path
        or (builtin.default_path if builtin else DEFAULT_PATH)
    )
    path = _normalize_path(raw_path)

    # Port precedence: CLI > config (plugin) > builtin
    port: int | None
    if overrides.port is not None:
        port = _parse_port(overrides.port, source="--port")
    elif "port" in plugin_cfg:
        port = _parse_port(plugin_cfg["port"], source=f"plugins.{plugin_name}.port")
    elif builtin is not None:
        port = builtin.port
    else:
        port = None

    # URL precedence: CLI --url > config plugin url (unless CLI/env host or CLI port overrides) > composed URL
    if overrides.url:
        url = overrides.url.strip()
        parsed = urlsplit(url)
        if not parsed.scheme or not parsed.netloc:
            raise ConfigError(f"Invalid --url (must include scheme and host): {url!r}")
        resolved_host = parsed.hostname or host
        resolved_port = parsed.port
    elif (
        "url" in plugin_cfg
        and overrides.host is None
        and overrides.port is None
        and env_host is None
    ):
        url = str(plugin_cfg["url"]).strip()
        parsed = urlsplit(url)
        if not parsed.scheme or not parsed.netloc:
            raise ConfigError(f"Invalid url in [plugins.{plugin_name}]: {url!r}")
        resolved_host = parsed.hostname or host
        resolved_port = parsed.port
    else:
        if port is None:
            raise ConfigError(
                f"No port or url configured for plugin {plugin_name!r}; pass --port or --url"
            )
        url = f"{scheme}://{_format_host(host)}:{port}{path}"
        resolved_host = host
        resolved_port = port

    # Token
    token, token_source = _resolve_token(overrides, environ, plugin_cfg, config_data)

    # SSL verification
    if overrides.no_verify_ssl is not None:
        no_verify_ssl = overrides.no_verify_ssl
    elif ENV_NO_VERIFY_SSL in environ:
        no_verify_ssl = _parse_bool(environ[ENV_NO_VERIFY_SSL], source=ENV_NO_VERIFY_SSL)
    elif "no_verify_ssl" in plugin_cfg:
        no_verify_ssl = _parse_bool(
            plugin_cfg["no_verify_ssl"], source=f"plugins.{plugin_name}.no_verify_ssl"
        )
    elif "no_verify_ssl" in config_data:
        no_verify_ssl = _parse_bool(config_data["no_verify_ssl"], source="no_verify_ssl")
    else:
        no_verify_ssl = False

    # Timeout
    if overrides.timeout is not None:
        timeout = _parse_timeout(overrides.timeout, source="--timeout")
    elif environ.get(ENV_TIMEOUT, "").strip():
        timeout = _parse_timeout(environ[ENV_TIMEOUT], source=ENV_TIMEOUT)
    elif "timeout" in plugin_cfg:
        timeout = _parse_timeout(
            plugin_cfg["timeout"], source=f"plugins.{plugin_name}.timeout"
        )
    elif "timeout" in config_data:
        timeout = _parse_timeout(config_data["timeout"], source="timeout")
    else:
        timeout = DEFAULT_TIMEOUT

    entry = str(plugin_cfg.get("entry", builtin.entry if builtin else DEFAULT_ENTRY))
    description = str(
        plugin_cfg.get(
            "description",
            builtin.description if builtin else "Custom Levin MCP plugin",
        )
    )
    gpu = bool(plugin_cfg.get("gpu", builtin.gpu if builtin else True))
    notes = str(plugin_cfg.get("notes", builtin.notes if builtin else ""))

    return ResolvedTarget(
        plugin=plugin_name,
        url=url,
        host=resolved_host,
        port=resolved_port,
        token=token,
        token_source=token_source,
        no_verify_ssl=no_verify_ssl,
        timeout=timeout,
        entry=entry,
        description=description,
        gpu=gpu,
        notes=notes,
    )


def _resolve_artifact_token(
    cli: ArtifactCLIOverrides,
    env: Mapping[str, str],
    plugin_cfg: Mapping[str, Any],
    global_cfg: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve artifact HTTP Bearer token, falling back to generic MCP token."""
    if cli.artifact_token is not None and cli.artifact_token_env is not None:
        raise ConfigError("Cannot specify both --artifact-token and --artifact-token-env")

    if cli.artifact_token is not None:
        if not cli.artifact_token:
            raise ConfigError("--artifact-token must not be empty")
        return cli.artifact_token, "cli:--artifact-token"

    if cli.artifact_token_env is not None:
        val = env.get(cli.artifact_token_env)
        if not val:
            raise ConfigError(
                f"Environment variable {cli.artifact_token_env!r} specified by --artifact-token-env is not set or empty"
            )
        return val, f"cli:--artifact-token-env:{cli.artifact_token_env}"

    env_tok = env.get(ENV_ARTIFACT_TOKEN)
    if env_tok:
        return env_tok, f"env:{ENV_ARTIFACT_TOKEN}"

    env_tok_var = env.get(ENV_ARTIFACT_TOKEN_ENV, "").strip()
    if env_tok_var:
        val = env.get(env_tok_var)
        if not val:
            raise ConfigError(
                f"Environment variable {env_tok_var!r} referenced by {ENV_ARTIFACT_TOKEN_ENV} is not set or empty"
            )
        return val, f"env:{ENV_ARTIFACT_TOKEN_ENV}->{env_tok_var}"

    for scope_name, cfg in (("config:plugin", plugin_cfg), ("config:global", global_cfg)):
        if cfg.get("artifact_token"):
            return str(cfg["artifact_token"]), f"{scope_name}:artifact_token"
        cfg_tok_env = str(cfg.get("artifact_token_env", "")).strip()
        if cfg_tok_env:
            val = env.get(cfg_tok_env)
            if not val:
                raise ConfigError(
                    f"Environment variable {cfg_tok_env!r} referenced by {scope_name}.artifact_token_env is not set or empty"
                )
            return val, f"{scope_name}:artifact_token_env->{cfg_tok_env}"

    # Fallback to general MCP token configuration
    return _resolve_token(
        CLIOverrides(token=cli.token, token_env=cli.token_env),
        env,
        plugin_cfg,
        global_cfg,
    )


def resolve_artifact_target(
    *,
    plugin_name: str | None = None,
    cli: ArtifactCLIOverrides | None = None,
    env: Mapping[str, str] | None = None,
    config_data: Mapping[str, Any] | None = None,
) -> ResolvedArtifactTarget:
    """Resolve HTTP artifact service and SSH transport settings."""
    overrides = cli or ArtifactCLIOverrides()
    environ = os.environ if env is None else env
    if config_data is None:
        _, config_data, _ = load_config_file(overrides.config_path, env=environ)

    custom_map = configured_plugins(config_data)
    plugin_cfg = custom_map.get(plugin_name, {}) if plugin_name else {}

    # Base host
    env_host = environ.get(ENV_HOST, "").strip() or None
    cfg_plugin_host = str(plugin_cfg["host"]).strip() if "host" in plugin_cfg else None
    cfg_global_host = str(config_data["host"]).strip() if "host" in config_data else None
    base_host = overrides.host or env_host or cfg_plugin_host or cfg_global_host or DEFAULT_HOST

    # Scheme
    env_scheme = environ.get(ENV_SCHEME, "").strip() or None
    cfg_plugin_scheme = str(plugin_cfg["scheme"]).strip() if "scheme" in plugin_cfg else None
    cfg_global_scheme = str(config_data["scheme"]).strip() if "scheme" in config_data else None
    scheme = env_scheme or cfg_plugin_scheme or cfg_global_scheme or DEFAULT_SCHEME

    # Artifact port
    if overrides.artifact_port is not None:
        artifact_port = _parse_port(overrides.artifact_port, source="--artifact-port")
    elif environ.get(ENV_ARTIFACT_PORT, "").strip():
        artifact_port = _parse_port(environ[ENV_ARTIFACT_PORT], source=ENV_ARTIFACT_PORT)
    elif "artifact_port" in plugin_cfg:
        artifact_port = _parse_port(
            plugin_cfg["artifact_port"], source=f"plugins.{plugin_name}.artifact_port"
        )
    elif "artifact_port" in config_data:
        artifact_port = _parse_port(config_data["artifact_port"], source="artifact_port")
    else:
        artifact_port = DEFAULT_ARTIFACT_PORT

    # Artifact URL
    env_artifact_url = environ.get(ENV_ARTIFACT_URL, "").strip() or None
    cfg_plugin_artifact_url = (
        str(plugin_cfg["artifact_url"]).strip() if plugin_cfg.get("artifact_url") else None
    )
    cfg_global_artifact_url = (
        str(config_data["artifact_url"]).strip() if config_data.get("artifact_url") else None
    )

    artifact_url_explicit = False
    if overrides.artifact_url:
        raw_artifact_url = overrides.artifact_url.strip()
        artifact_url_explicit = True
        url_source = "cli:--artifact-url"
    elif env_artifact_url and overrides.host is None and overrides.artifact_port is None:
        raw_artifact_url = env_artifact_url
        artifact_url_explicit = True
        url_source = f"env:{ENV_ARTIFACT_URL}"
    elif (
        cfg_plugin_artifact_url
        and overrides.host is None
        and env_host is None
        and overrides.artifact_port is None
    ):
        raw_artifact_url = cfg_plugin_artifact_url
        artifact_url_explicit = True
        url_source = f"config:plugins.{plugin_name}.artifact_url"
    elif (
        cfg_global_artifact_url
        and overrides.host is None
        and env_host is None
        and overrides.artifact_port is None
    ):
        raw_artifact_url = cfg_global_artifact_url
        artifact_url_explicit = True
        url_source = "config:artifact_url"
    else:
        raw_artifact_url = f"{scheme}://{_format_host(base_host)}:{artifact_port}"
        url_source = "composed"

    parsed = urlsplit(raw_artifact_url)
    if not parsed.scheme or not parsed.netloc:
        raise ConfigError(
            f"Invalid artifact URL (must include scheme and host): {raw_artifact_url!r}"
        )
    artifact_url = raw_artifact_url.rstrip("/")

    # Transport selection
    env_via = environ.get(ENV_FETCH_VIA, "").strip().lower() or None
    cfg_plugin_via = str(plugin_cfg["fetch_via"]).strip().lower() if "fetch_via" in plugin_cfg else None
    cfg_global_via = str(config_data["fetch_via"]).strip().lower() if "fetch_via" in config_data else None
    raw_via = (overrides.via or env_via or cfg_plugin_via or cfg_global_via or DEFAULT_FETCH_VIA).lower()
    if raw_via not in VALID_FETCH_VIAS:
        raise ConfigError(
            f"Invalid fetch transport {raw_via!r}; expected one of: {', '.join(sorted(VALID_FETCH_VIAS))}"
        )

    if raw_via == "auto":
        if artifact_url_explicit or overrides.artifact_port is not None or environ.get(ENV_ARTIFACT_PORT, "").strip():
            via = "http"
            via_source = f"auto:{url_source}" if artifact_url_explicit else "auto:artifact_port"
        else:
            via = "ssh"
            via_source = "auto:default-ssh"
    else:
        via = raw_via
        via_source = (
            "cli:--via"
            if overrides.via
            else (
                f"env:{ENV_FETCH_VIA}"
                if env_via
                else ("config:plugin.fetch_via" if cfg_plugin_via else "config:fetch_via")
            )
        )

    # SSH settings
    env_ssh_host = environ.get(ENV_SSH_HOST, "").strip() or None
    cfg_plugin_ssh_host = str(plugin_cfg["ssh_host"]).strip() if plugin_cfg.get("ssh_host") else None
    cfg_global_ssh_host = str(config_data["ssh_host"]).strip() if config_data.get("ssh_host") else None
    ssh_host = overrides.ssh_host or env_ssh_host or cfg_plugin_ssh_host or cfg_global_ssh_host or base_host

    env_ssh_user = environ.get(ENV_SSH_USER, "").strip() or None
    cfg_plugin_ssh_user = str(plugin_cfg["ssh_user"]).strip() if plugin_cfg.get("ssh_user") else None
    cfg_global_ssh_user = str(config_data["ssh_user"]).strip() if config_data.get("ssh_user") else None
    ssh_user = overrides.ssh_user or env_ssh_user or cfg_plugin_ssh_user or cfg_global_ssh_user or None

    ssh_port: int | None
    if overrides.ssh_port is not None:
        ssh_port = _parse_port(overrides.ssh_port, source="--ssh-port")
    elif environ.get(ENV_SSH_PORT, "").strip():
        ssh_port = _parse_port(environ[ENV_SSH_PORT], source=ENV_SSH_PORT)
    elif "ssh_port" in plugin_cfg:
        ssh_port = _parse_port(plugin_cfg["ssh_port"], source=f"plugins.{plugin_name}.ssh_port")
    elif "ssh_port" in config_data:
        ssh_port = _parse_port(config_data["ssh_port"], source="ssh_port")
    else:
        ssh_port = None

    env_ssh_key = environ.get(ENV_SSH_KEY, "").strip() or None
    cfg_plugin_ssh_key = str(plugin_cfg["ssh_key"]).strip() if plugin_cfg.get("ssh_key") else None
    cfg_global_ssh_key = str(config_data["ssh_key"]).strip() if config_data.get("ssh_key") else None
    raw_ssh_key = overrides.ssh_key or env_ssh_key or cfg_plugin_ssh_key or cfg_global_ssh_key or None
    ssh_key = str(Path(raw_ssh_key).expanduser()) if raw_ssh_key else None

    env_ssh_tool = environ.get(ENV_SSH_TOOL, "").strip().lower() or None
    cfg_plugin_ssh_tool = str(plugin_cfg["ssh_tool"]).strip().lower() if plugin_cfg.get("ssh_tool") else None
    cfg_global_ssh_tool = str(config_data["ssh_tool"]).strip().lower() if config_data.get("ssh_tool") else None
    ssh_tool = (overrides.ssh_tool or env_ssh_tool or cfg_plugin_ssh_tool or cfg_global_ssh_tool or DEFAULT_SSH_TOOL).lower()
    if ssh_tool not in VALID_SSH_TOOLS:
        raise ConfigError(
            f"Invalid ssh_tool {ssh_tool!r}; expected one of: {', '.join(sorted(VALID_SSH_TOOLS))}"
        )

    # Auth token, SSL, timeout
    artifact_token, artifact_token_source = _resolve_artifact_token(overrides, environ, plugin_cfg, config_data)

    if overrides.no_verify_ssl is not None:
        no_verify_ssl = overrides.no_verify_ssl
    elif ENV_NO_VERIFY_SSL in environ:
        no_verify_ssl = _parse_bool(environ[ENV_NO_VERIFY_SSL], source=ENV_NO_VERIFY_SSL)
    elif "no_verify_ssl" in plugin_cfg:
        no_verify_ssl = _parse_bool(
            plugin_cfg["no_verify_ssl"], source=f"plugins.{plugin_name}.no_verify_ssl"
        )
    elif "no_verify_ssl" in config_data:
        no_verify_ssl = _parse_bool(config_data["no_verify_ssl"], source="no_verify_ssl")
    else:
        no_verify_ssl = False

    if overrides.timeout is not None:
        timeout = _parse_timeout(overrides.timeout, source="--timeout")
    elif environ.get(ENV_TIMEOUT, "").strip():
        timeout = _parse_timeout(environ[ENV_TIMEOUT], source=ENV_TIMEOUT)
    elif "timeout" in plugin_cfg:
        timeout = _parse_timeout(
            plugin_cfg["timeout"], source=f"plugins.{plugin_name}.timeout"
        )
    elif "timeout" in config_data:
        timeout = _parse_timeout(config_data["timeout"], source="timeout")
    else:
        timeout = DEFAULT_TIMEOUT

    return ResolvedArtifactTarget(
        via=via,
        via_source=via_source,
        artifact_url=artifact_url,
        artifact_url_explicit=artifact_url_explicit,
        artifact_token=artifact_token,
        artifact_token_source=artifact_token_source,
        no_verify_ssl=no_verify_ssl,
        timeout=timeout,
        ssh_host=ssh_host,
        ssh_user=ssh_user,
        ssh_port=ssh_port,
        ssh_key=ssh_key,
        ssh_tool=ssh_tool,
    )


def format_default_config(
    *,
    host: str = DEFAULT_HOST,
    scheme: str = DEFAULT_SCHEME,
    token_env: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Render a documented starter ``config.toml`` template."""
    lines = [
        "# levin-mcp user configuration",
        "# Precedence: CLI flags > environment variables (LEVIN_MCP_*) > this file > built-in defaults",
        "",
        f'host = "{host}"',
        f'scheme = "{scheme}"',
        f'path = "{DEFAULT_PATH}"',
        f"timeout = {int(timeout) if float(timeout).is_integer() else timeout}",
        "no_verify_ssl = false",
    ]
    if token_env:
        lines.append(f'token_env = "{token_env}"')
    else:
        lines.append('# token_env = "MCP_PROXY_AUTH_TOKEN"')
    lines.extend(
        [
            "",
            "# Artifact transfer & status defaults (levin-mcp pull / push / status):",
            '# fetch_via = "auto"            # "auto" | "ssh" | "http"',
            '# ssh_user = "<remote-user>"',
            "# ssh_port = 22",
            '# ssh_key = "~/.ssh/id_ed25519"',
            '# ssh_tool = "auto"             # "auto" | "rsync" | "scp"',
            f'# artifact_url = "http://{host}:{DEFAULT_ARTIFACT_PORT}"',
            '# artifact_token_env = "LEVIN_ARTIFACTS_AUTH_TOKEN"',
            "",
            "# Optional per-plugin overrides or custom plugins:",
            "# [plugins.proteinmpnn]",
            '# host = "<server-host>"',
            "# port = 8201",
            '# token_env = "PROTEINMPNN_AUTH_TOKEN"',
            "",
            "# [plugins.custom-plugin]",
            '# url = "https://<server-host>/custom/mcp"',
            "",
        ]
    )
    return "\n".join(lines)


_TOKEN_LINE_RE = re.compile(r'^(\s*(?:artifact_)?token\s*=\s*)(["\']).*\2(\s*(#.*)?)$')


def redact_toml_secrets(content: str) -> str:
    """Mask literal ``token = "..."`` entries before displaying config contents."""
    redacted_lines = []
    for line in content.splitlines():
        match = _TOKEN_LINE_RE.match(line)
        if match:
            redacted_lines.append(f'{match.group(1)}"<redacted>"{match.group(3)}')
        else:
            redacted_lines.append(line)
    return "\n".join(redacted_lines)
