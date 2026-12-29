"""Minimal stdlib-only Streamable HTTP MCP JSON-RPC 2.0 client."""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from . import __version__

MCP_PROTOCOL_VERSION = "2025-11-25"


class MCPError(RuntimeError):
    """Base error for MCP client operations."""


class MCPTransportError(MCPError):
    """Raised on HTTP, network, or response-decoding failures."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class MCPRpcError(MCPError):
    """Raised when the remote MCP server returns a JSON-RPC error object."""

    def __init__(self, code: int | None, message: str, data: Any = None) -> None:
        detail = f"MCP JSON-RPC error {code}: {message}"
        if data is not None:
            detail = f"{detail} ({data})"
        super().__init__(detail)
        self.code = code
        self.rpc_message = message
        self.data = data


def parse_sse_messages(raw_text: str) -> list[dict[str, Any]]:
    """Parse ``text/event-stream`` payload into decoded JSON message dicts."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise MCPTransportError(f"Invalid JSON in SSE event data: {exc}") from exc
        if isinstance(decoded, dict):
            messages.append(decoded)

    for line in normalized.split("\n"):
        if not line:
            flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)

    flush()
    return messages


def parse_mcp_response(
    status: int,
    content_type: str,
    raw_body: bytes,
    *,
    request_id: int | str | None = None,
) -> dict[str, Any] | None:
    """Decode a Streamable HTTP MCP response (JSON, SSE, or 202 empty body)."""
    text = raw_body.decode("utf-8", errors="replace").strip()
    if status in (202, 204) and not text:
        return None
    if not text:
        if request_id is None:
            return None
        raise MCPTransportError(f"Empty HTTP {status} response for JSON-RPC request {request_id}", status=status)

    ct_lower = (content_type or "").lower()
    if "text/event-stream" in ct_lower or (
        "application/json" not in ct_lower and text.startswith(("event:", "data:", ":"))
    ):
        messages = parse_sse_messages(text)
        if not messages:
            if request_id is None:
                return None
            raise MCPTransportError("SSE response contained no JSON-RPC messages", status=status)
        if request_id is not None:
            for msg in messages:
                if msg.get("id") == request_id:
                    return msg
        for msg in reversed(messages):
            if "result" in msg or "error" in msg:
                return msg
        return messages[-1]

    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        preview = text[:200]
        raise MCPTransportError(
            f"Failed to parse MCP JSON response (HTTP {status}, Content-Type {content_type!r}): {exc}; body={preview!r}",
            status=status,
        ) from exc

    if isinstance(decoded, list):
        if request_id is not None:
            for item in decoded:
                if isinstance(item, dict) and item.get("id") == request_id:
                    return item
        for item in decoded:
            if isinstance(item, dict):
                return item
        raise MCPTransportError("Unexpected empty JSON array response", status=status)

    if not isinstance(decoded, dict):
        raise MCPTransportError(f"Unexpected MCP JSON response type: {type(decoded).__name__}", status=status)
    return decoded


def extract_tool_payload(result: Mapping[str, Any] | dict[str, Any]) -> tuple[Any, bool]:
    """Extract structured JSON or text content from a ``tools/call`` result.

    Returns ``(payload, is_error)``.
    """
    is_error = bool(result.get("isError", False))

    structured = result.get("structuredContent")
    if structured is not None:
        return structured, is_error

    content = result.get("content")
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
        if len(text_parts) == 1:
            stripped = text_parts[0].strip()
            if stripped.startswith(("{", "[")):
                try:
                    return json.loads(stripped), is_error
                except json.JSONDecodeError:
                    pass
            return text_parts[0], is_error
        if text_parts:
            return "\n".join(text_parts), is_error

    return result, is_error


def _build_opener(*, no_verify_ssl: bool, trust_env: bool | None = None) -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = []
    if trust_env is None:
        trust_env = os.environ.get("LEVIN_MCP_TRUST_ENV", "").strip().lower() in {"1", "true", "yes", "on"}
    if not trust_env:
        handlers.append(urllib.request.ProxyHandler({}))
    if no_verify_ssl:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    return urllib.request.build_opener(*handlers)


def _format_http_error(exc: urllib.error.HTTPError) -> MCPTransportError:
    body = ""
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        pass
    hint = ""
    if exc.code == 421:
        hint = " (Hint: server rejected Host header; add --allowed-host <host>:* to server mcp-proxy)"
    elif exc.code in (401, 403):
        hint = " (Hint: server requires Bearer auth; pass --token / --token-env or set LEVIN_MCP_TOKEN)"
    detail = f"HTTP {exc.code} {exc.reason}{hint}"
    if body:
        detail = f"{detail}: {body[:300]}"
    return MCPTransportError(detail, status=exc.code)


class MCPHttpClient:
    """Stateful Streamable HTTP MCP JSON-RPC client."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
        no_verify_ssl: bool = False,
        client_name: str = "levin-mcp",
        client_version: str = __version__,
    ) -> None:
        self.url = url
        self.token = token
        self.timeout = timeout
        self.no_verify_ssl = no_verify_ssl
        self.client_name = client_name
        self.client_version = client_version
        self.session_id: str | None = None
        self.server_info: dict[str, Any] = {}
        self._next_id = 1
        self._opener = _build_opener(no_verify_ssl=no_verify_ssl)

    def __enter__(self) -> MCPHttpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC request and return its ``result`` object."""
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        msg = self._post(payload, request_id=req_id)
        if msg is None:
            raise MCPTransportError(f"No JSON-RPC response body returned for {method}")
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raise MCPRpcError(err.get("code"), str(err.get("message", "Unknown error")), err.get("data"))
            raise MCPRpcError(None, str(err))
        result = msg.get("result")
        if not isinstance(result, dict):
            return {"value": result}
        return result

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification (no ``id``)."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post(payload, request_id=None)

    def _post(self, payload: dict[str, Any], *, request_id: int | str | None) -> dict[str, Any] | None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=self._headers(), method="POST")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                content_type = resp.headers.get("Content-Type", "")
                raw = resp.read()
                status = getattr(resp, "status", 200)
                return parse_mcp_response(status, content_type, raw, request_id=request_id)
        except urllib.error.HTTPError as exc:
            raise _format_http_error(exc) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MCPTransportError(f"Connection to {self.url} failed: {exc}") from exc

    def initialize(self) -> dict[str, Any]:
        """Perform MCP ``initialize`` handshake and send ``notifications/initialized``."""
        result = self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": self.client_name,
                    "version": self.client_version,
                },
            },
        )
        server_info = result.get("serverInfo")
        if isinstance(server_info, dict):
            self.server_info = server_info
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        """Call ``tools/list`` (following pagination cursors if present)."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(100):
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = self.request("tools/list", params)
            batch = result.get("tools", [])
            if isinstance(batch, list):
                tools.extend(item for item in batch if isinstance(item, dict))
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                break
            cursor = str(next_cursor)
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call ``tools/call`` for a single tool."""
        return self.request(
            "tools/call",
            {
                "name": name,
                "arguments": {} if arguments is None else arguments,
            },
        )

    def close(self) -> None:
        """Best-effort Streamable HTTP session termination via HTTP DELETE."""
        if not self.session_id:
            return
        headers = {"Mcp-Session-Id": self.session_id}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, headers=headers, method="DELETE")
        try:
            with self._opener.open(req, timeout=min(self.timeout, 5.0)):
                pass
        except Exception:
            pass
        finally:
            self.session_id = None
