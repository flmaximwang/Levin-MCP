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

ENV_CONFIG = "LEVIN_MCP_CONFIG"
ENV_HOST = "LEVIN_MCP_HOST"
ENV_SCHEME = "LEVIN_MCP_SCHEME"
ENV_PATH = "LEVIN_MCP_PATH"
ENV_TOKEN = "LEVIN_MCP_TOKEN"
ENV_TOKEN_ENV = "LEVIN_MCP_TOKEN_ENV"
ENV_NO_VERIFY_SSL = "LEVIN_MCP_NO_VERIFY_SSL"
ENV_TIMEOUT = "LEVIN_MCP_TIMEOUT"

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


_TOKEN_LINE_RE = re.compile(r'^(\s*token\s*=\s*)(["\']).*\2(\s*(#.*)?)$')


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
