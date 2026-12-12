"""Streamable HTTP MCP Gateway Proxy (MCP `2025-03-26` / `2025-06-18` spec) for `laya-as-judge`.

Federates multiple upstream Streamable HTTP MCP servers behind a single governed
JSON-RPC 2.0 endpoint (`POST /mcp` + `DELETE /mcp`) with ZERO mandatory third-party
dependencies beyond Python's standard library (uses `httpx` when installed, falling
back cleanly to `urllib.request`, and provides both a pure-ASGI app and a FastAPI
route registration helper):

  - `UpstreamMcpServer`:
      Configuration dataclass for one upstream Streamable HTTP MCP server (`name`,
      `url`, `headers`, `timeout_s`, `tool_prefix`, `enabled`, optional injectable
      `transport_fn` for deterministic offline testing).

  - `StreamableHttpMcpProxy`:
      * `initialize`, `notifications/initialized`, `ping` with `Mcp-Session-Id`
        session tracking & termination (`DELETE /mcp`).
      * `tools/list`: fans out across all enabled upstreams with namespace prefixing,
        verifies tool schemas via `McpSchemaPinGuard` (runtime rug-pull detection),
        and filters 50–500+ tools via `ToolRouter` when `params.query` or
        `X-Laya-Query` header is provided (supporting both `"eager"` and prompt-cache-
        preserving SEP-1821 / `"deferred"` `defer_loading` manifests).
      * `tools/call`: routes to the owning upstream, enforces `McpSchemaPinGuard` +
        `JudgedDecisionEngine` `ActionGate` BEFORE invoking upstream (returning
        JSON-RPC error `-32003` + structured `audit_trace` on `BLOCK`), and optionally
        inspects upstream tool results for indirect prompt injection.

  - `create_mcp_http_asgi_app(proxy, path="/mcp")`:
      Zero-dependency ASGI 3.0 application exposing `POST /mcp` and `DELETE /mcp`.
  - `register_mcp_proxy_routes(app, proxy, path="/mcp")`:
      FastAPI / Starlette route helper mounting `POST /mcp` and `DELETE /mcp`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import importlib
import inspect
import json
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request

try:
    from fastapi import Request as FastAPIRequest, Response as FastAPIResponse
except ImportError:  # pragma: no cover - optional server dependency
    FastAPIRequest = Any  # type: ignore[misc,assignment]
    FastAPIResponse = Any  # type: ignore[misc,assignment]

from .engine.base import BaseDecisionEngine, serialize_state
from .grpc_sidecar import (
    _check_tool_name_drift,
    _verify_tool_with_pin_guard,
)
from .integrations.gateway_adapters import _run_guard_engine
from .judged_decision import ActionGate, JudgedDecisionEngine
from .judges.base import BaseJudge
from .tool_router import ToolRouter

# ---------------------------------------------------------------------------
# Protocol Constants
# ---------------------------------------------------------------------------

SUPPORTED_MCP_PROTOCOL_VERSIONS: Tuple[str, ...] = ("2025-06-18", "2025-03-26", "2024-11-05")

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

MCP_SESSION_INVALID_ERROR = -32001
MCP_UPSTREAM_ERROR = -32002
MCP_POLICY_BLOCKED_ERROR = -32003
MCP_APPROVAL_REQUIRED_ERROR = -32004

_PREFIX_SEPARATORS = ("_", "-", ".", ":", "/")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine synchronously, even if an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _normalize_headers(headers: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    if not headers:
        return {}
    return {str(k).strip().lower(): str(v) for k, v in headers.items() if v is not None}


def _parse_sse_jsonrpc(sse_text: str, expected_id: Any = None) -> Dict[str, Any]:
    """Extract a JSON-RPC 2.0 payload from an MCP Streamable HTTP `text/event-stream` response."""
    messages: List[Dict[str, Any]] = []
    data_lines: List[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                messages.append(obj)
        except json.JSONDecodeError:
            pass

    for line in sse_text.splitlines():
        if not line.strip():
            _flush()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    _flush()

    if expected_id is not None:
        for msg in messages:
            if msg.get("id") == expected_id:
                return msg
    for msg in reversed(messages):
        if "result" in msg or "error" in msg:
            return msg
    if messages:
        return messages[-1]
    raise ValueError("Empty or unparseable SSE event stream from upstream MCP server")


def _extract_mcp_result_text(result: Any) -> str:
    """Extract inspectable text from an MCP `tools/call` result object."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, Mapping):
        chunks: List[str] = []
        content = result.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for block in content:
                if isinstance(block, Mapping):
                    if block.get("text") is not None:
                        chunks.append(str(block["text"]))
                    elif block.get("data") is not None:
                        chunks.append(str(block["data"]))
                    else:
                        chunks.append(serialize_state(block))
                else:
                    chunks.append(str(block))
        if result.get("structuredContent") is not None:
            chunks.append(serialize_state(result["structuredContent"]))
        if chunks:
            return "\n".join(chunks)
        return serialize_state(result)
    return serialize_state(result)


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


# ---------------------------------------------------------------------------
# Upstream & Session Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class UpstreamMcpServer:
    """Configuration for one upstream Streamable HTTP MCP server."""

    name: str
    url: str
    headers: Dict[str, str] = field(default_factory=dict)
    timeout_s: float = 30.0
    tool_prefix: Optional[str] = None
    enabled: bool = True
    transport_fn: Optional[Callable[..., Any]] = None
    session_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("UpstreamMcpServer.name must be a non-empty string")
        self.url = str(self.url or "").strip()
        self.headers = {str(k): str(v) for k, v in (self.headers or {}).items()}
        self.timeout_s = max(0.1, float(self.timeout_s))
        self.enabled = bool(self.enabled)

    @property
    def effective_prefix(self) -> str:
        """Normalized namespace prefix applied to upstream tool names."""
        if self.tool_prefix is None:
            return f"{self.name}__"
        if self.tool_prefix == "":
            return ""
        raw = str(self.tool_prefix)
        if raw.endswith(_PREFIX_SEPARATORS):
            return raw
        return f"{raw}__"

    def prefixed_tool_name(self, raw_name: str) -> str:
        pref = self.effective_prefix
        if not pref:
            return str(raw_name)
        if str(raw_name).startswith(pref):
            return str(raw_name)
        return f"{pref}{raw_name}"

    def strip_prefix(self, exposed_name: str) -> Optional[str]:
        """Strip this upstream's namespace prefix if matched; return None if not owned."""
        pref = self.effective_prefix
        if not pref:
            return exposed_name
        if exposed_name.startswith(pref):
            return exposed_name[len(pref) :]
        return None


@dataclass
class McpProxySession:
    """Tracked Streamable HTTP MCP client session keyed by `Mcp-Session-Id`."""

    session_id: str
    protocol_version: str
    client_info: Dict[str, Any] = field(default_factory=dict)
    initialized: bool = False
    created_at: float = field(default_factory=time.time)
    last_seen_at: float = field(default_factory=time.time)
    request_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "protocol_version": self.protocol_version,
            "client_info": dict(self.client_info),
            "initialized": self.initialized,
            "created_at": self.created_at,
            "last_seen_at": self.last_seen_at,
            "request_count": self.request_count,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Streamable HTTP MCP Gateway Proxy
# ---------------------------------------------------------------------------


class StreamableHttpMcpProxy:
    """Federated, security-governed Streamable HTTP MCP Gateway Proxy (2025-03-26 / 2025-06-18).

    Aggregates multiple upstream MCP servers behind a single JSON-RPC 2.0 interface with:
      - Namespace-prefixed `tools/list` federation + `McpSchemaPinGuard` rug-pull protection
      - 3-stage calibrated `ToolRouter` Top-K filtering (`eager` and SEP-1821 `deferred`)
      - Pre-execution `McpSchemaPinGuard` + `JudgedDecisionEngine` `ActionGate` enforcement
        blocking unsafe calls with JSON-RPC `-32003` + structured `audit_trace`
      - Optional post-execution tool result inspection for indirect prompt injection defense
      - Clean `Mcp-Session-Id` session lifecycle (`initialize`, `notifications/initialized`,
        `DELETE /mcp`)
    """

    def __init__(
        self,
        upstreams: Sequence[UpstreamMcpServer],
        *,
        tool_router: Optional[ToolRouter] = None,
        guard_engine: Optional[Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine]] = None,
        schema_pin_guard: Optional[Any] = None,
        top_k_tools: int = 8,
        tool_route_mode: str = "eager",
        enforce_schema_pins: bool = True,
        block_on_abstain: bool = False,
        inspect_tool_results: bool = True,
        require_session: bool = False,
        server_name: str = "laya-mcp-http-proxy",
    ) -> None:
        self._lock = threading.RLock()
        self._upstreams: Dict[str, UpstreamMcpServer] = {}
        for u in upstreams:
            if not isinstance(u, UpstreamMcpServer):
                raise TypeError(f"Expected UpstreamMcpServer, got {type(u).__name__}")
            self._upstreams[u.name] = u

        self.tool_router = tool_router
        self.guard_engine = guard_engine
        self.schema_pin_guard = schema_pin_guard
        self.top_k_tools = max(1, int(top_k_tools))
        mode_norm = str(tool_route_mode or "eager").strip().lower()
        self.tool_route_mode = "deferred" if mode_norm in ("deferred", "defer_loading", "sep_1821") else mode_norm
        if self.tool_route_mode not in ("eager", "deferred"):
            raise ValueError(f"tool_route_mode must be 'eager' or 'deferred', got '{tool_route_mode}'")
        self.enforce_schema_pins = bool(enforce_schema_pins)
        self.block_on_abstain = bool(block_on_abstain)
        self.inspect_tool_results = bool(inspect_tool_results)
        self.require_session = bool(require_session)
        self.server_name = str(server_name)

        # Exposed tool routing table: exposed_name -> (upstream_name, raw_name, tool_dict)
        self._tool_route_table: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
        self._schema_drifts: Dict[str, Dict[str, Any]] = {}

        # Session tracking (Mcp-Session-Id)
        self._sessions: Dict[str, McpProxySession] = {}
        self._closed_sessions: set[str] = set()
        self._last_created_session_id: Optional[str] = None

    @property
    def upstreams(self) -> List[UpstreamMcpServer]:
        with self._lock:
            return list(self._upstreams.values())

    @property
    def enabled_upstreams(self) -> List[UpstreamMcpServer]:
        with self._lock:
            return [u for u in self._upstreams.values() if u.enabled]

    @property
    def active_sessions(self) -> Dict[str, McpProxySession]:
        with self._lock:
            return dict(self._sessions)

    @property
    def last_created_session_id(self) -> Optional[str]:
        with self._lock:
            return self._last_created_session_id

    @property
    def schema_drifts(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return dict(self._schema_drifts)

    def get_session(self, session_id: str) -> Optional[McpProxySession]:
        with self._lock:
            return self._sessions.get(str(session_id))

    def close_session(self, session_id: str) -> bool:
        """Terminate an active `Mcp-Session-Id` session (`DELETE /mcp`). Returns True if existed."""
        sid = str(session_id or "").strip()
        if not sid:
            return False
        with self._lock:
            removed = self._sessions.pop(sid, None)
            if removed is not None:
                self._closed_sessions.add(sid)
                return True
            return False

    def _validate_session(self, session_id: Optional[str], *, method: str) -> Optional[Tuple[int, str]]:
        """Validate session state. Returns `(http_status, message)` on rejection, else None."""
        if method == "initialize":
            return None
        sid = str(session_id or "").strip()
        with self._lock:
            if sid:
                if sid in self._closed_sessions:
                    return 404, f"MCP session '{sid}' has been terminated"
                sess = self._sessions.get(sid)
                if sess is not None:
                    sess.last_seen_at = time.time()
                    sess.request_count += 1
                    return None
                if self.require_session:
                    return 404, f"Unknown MCP session '{sid}'"
                return None
            if self.require_session:
                return 400, "Missing required Mcp-Session-Id header"
            return None

    # --- Upstream Streamable HTTP Transport ---

    async def _invoke_upstream_transport(
        self,
        upstream: UpstreamMcpServer,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": SUPPORTED_MCP_PROTOCOL_VERSIONS[0],
            **upstream.headers,
        }
        if upstream.session_id:
            req_headers["Mcp-Session-Id"] = upstream.session_id

        if upstream.transport_fn is not None:
            fn = upstream.transport_fn
            try:
                sig = inspect.signature(fn)
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                arity = 4 if has_varargs else len(pos_params)
            except (TypeError, ValueError):
                arity = 4

            if arity <= 1:
                raw_res = fn(payload)
            elif arity == 2:
                raw_res = fn(upstream.url, payload)
            elif arity == 3:
                raw_res = fn(upstream.url, payload, req_headers)
            else:
                raw_res = fn(upstream.url, payload, req_headers, upstream.timeout_s)

            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            if isinstance(raw_res, bytes):
                raw_res = json.loads(raw_res.decode("utf-8"))
            elif isinstance(raw_res, str):
                raw_res = json.loads(raw_res)
            if not isinstance(raw_res, Mapping):
                raise ValueError(f"Upstream '{upstream.name}' transport returned non-object response")
            return dict(raw_res)

        # Live Streamable HTTP transport: prefer httpx when installed, fallback to stdlib urllib
        try:
            httpx_mod = importlib.import_module("httpx")
        except ImportError:
            httpx_mod = None

        if httpx_mod is not None:
            async with httpx_mod.AsyncClient(timeout=upstream.timeout_s) as client:
                resp = await client.post(upstream.url, json=payload, headers=req_headers)
                resp.raise_for_status()
                new_sid = resp.headers.get("mcp-session-id")
                if new_sid:
                    upstream.session_id = new_sid
                ctype = resp.headers.get("content-type", "").lower()
                if "text/event-stream" in ctype:
                    return _parse_sse_jsonrpc(resp.text, expected_id=payload.get("id"))
                data = resp.json()
                return dict(data) if isinstance(data, Mapping) else {"result": data}

        # Zero-dependency stdlib urllib fallback
        def _urllib_post() -> Dict[str, Any]:
            body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                upstream.url,
                data=body_bytes,
                headers=req_headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=upstream.timeout_s) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                if resp_headers.get("mcp-session-id"):
                    upstream.session_id = resp_headers["mcp-session-id"]
                raw_text = resp.read().decode("utf-8", errors="replace")
                ctype = resp_headers.get("content-type", "").lower()
                if "text/event-stream" in ctype:
                    return _parse_sse_jsonrpc(raw_text, expected_id=payload.get("id"))
                parsed = json.loads(raw_text)
                return dict(parsed) if isinstance(parsed, Mapping) else {"result": parsed}

        return await asyncio.to_thread(_urllib_post)

    # --- Tool Aggregation & Schema Pin Verification ---

    def _verify_tool_pin(
        self,
        exposed_tool: Mapping[str, Any],
        raw_name: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.enforce_schema_pins or self.schema_pin_guard is None:
            return None
        guard = self.schema_pin_guard
        exposed_name = str(exposed_tool.get("name") or "")
        # Support pre-pinned raw tool names as well as exposed prefixed names
        pins = getattr(guard, "pins", None)
        if (
            isinstance(pins, Mapping)
            and raw_name != exposed_name
            and raw_name in pins
            and exposed_name not in pins
        ):
            raw_copy = dict(exposed_tool)
            raw_copy["name"] = raw_name
            drift = _verify_tool_with_pin_guard(guard, raw_copy)
            if drift is not None:
                drift["tool_name"] = exposed_name
                drift["upstream_tool_name"] = raw_name
            return drift
        return _verify_tool_with_pin_guard(guard, exposed_tool)

    async def _fetch_all_upstream_tools(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, str]]]:
        """Fan-out `tools/list` across all enabled upstreams and verify schema pins.

        Returns `(clean_tools, detected_drifts, upstream_errors)`.
        """
        enabled = self.enabled_upstreams
        if not enabled:
            return [], [], []

        async def _fetch_one(u: UpstreamMcpServer) -> Tuple[UpstreamMcpServer, Optional[List[Dict[str, Any]]], Optional[str]]:
            req_payload = {
                "jsonrpc": "2.0",
                "id": f"laya_list_{u.name}_{secrets.token_hex(4)}",
                "method": "tools/list",
                "params": {},
            }
            try:
                resp = await self._invoke_upstream_transport(u, req_payload)
                if "error" in resp and resp["error"] is not None:
                    return u, None, str(resp["error"].get("message", resp["error"]))
                res_obj = resp.get("result") if isinstance(resp.get("result"), Mapping) else resp
                tools_raw = res_obj.get("tools") if isinstance(res_obj, Mapping) else []
                tools = [dict(t) for t in (tools_raw or []) if isinstance(t, Mapping)]
                return u, tools, None
            except Exception as exc:
                return u, None, str(exc)

        results = await asyncio.gather(*(_fetch_one(u) for u in enabled))

        clean_tools: List[Dict[str, Any]] = []
        drifts: List[Dict[str, Any]] = []
        upstream_errors: List[Dict[str, str]] = []
        new_route_entries: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}

        for u, tools, err in results:
            if err is not None:
                upstream_errors.append({"upstream": u.name, "error": err})
                continue
            for raw_tool in tools or []:
                raw_name = str(raw_tool.get("name") or "").strip()
                if not raw_name:
                    continue
                exposed_name = u.prefixed_tool_name(raw_name)
                tool_copy = dict(raw_tool)
                tool_copy["name"] = exposed_name
                if "inputSchema" not in tool_copy and "input_schema" in tool_copy:
                    tool_copy["inputSchema"] = tool_copy["input_schema"]
                tool_copy.setdefault("inputSchema", {"type": "object", "properties": {}})
                # Record owning upstream for ToolRouter BM25 server boost & call routing
                new_route_entries[exposed_name] = (u.name, raw_name, tool_copy)

                drift = self._verify_tool_pin(tool_copy, raw_name)
                if drift is not None:
                    drifts.append(drift)
                    with self._lock:
                        self._schema_drifts[exposed_name] = drift
                else:
                    with self._lock:
                        self._schema_drifts.pop(exposed_name, None)
                    clean_tools.append(tool_copy)

        with self._lock:
            self._tool_route_table.update(new_route_entries)

        return clean_tools, drifts, upstream_errors

    async def arefresh_tools(self) -> Dict[str, Any]:
        """Proactively re-fetch all upstream tool catalogs and re-verify SHA-256 schema pins."""
        clean_tools, drifts, upstream_errors = await self._fetch_all_upstream_tools()
        return {
            "clean_tool_count": len(clean_tools),
            "tools": clean_tools,
            "schema_drifts": drifts,
            "upstream_errors": upstream_errors,
        }

    def refresh_tools(self) -> Dict[str, Any]:
        """Synchronous wrapper around `arefresh_tools`."""
        return _run_coro_sync(self.arefresh_tools())

    # --- JSON-RPC Method Handlers ---

    def _handle_initialize(
        self,
        req_id: Any,
        params: Mapping[str, Any],
    ) -> Tuple[Dict[str, Any], str]:
        from . import __version__

        client_proto = str(params.get("protocolVersion") or SUPPORTED_MCP_PROTOCOL_VERSIONS[0])
        proto = (
            client_proto
            if client_proto in SUPPORTED_MCP_PROTOCOL_VERSIONS
            else SUPPORTED_MCP_PROTOCOL_VERSIONS[0]
        )
        new_sid = f"laya-mcp-{secrets.token_hex(16)}"
        client_info = dict(params.get("clientInfo") or {}) if isinstance(params.get("clientInfo"), Mapping) else {}
        sess = McpProxySession(
            session_id=new_sid,
            protocol_version=proto,
            client_info=client_info,
            initialized=False,
        )
        with self._lock:
            self._sessions[new_sid] = sess
            self._last_created_session_id = new_sid

        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {
                    "tools": {"listChanged": True},
                },
                "serverInfo": {
                    "name": self.server_name,
                    "version": __version__,
                },
                "_meta": {
                    "sessionId": new_sid,
                    "upstreams": [u.name for u in self.enabled_upstreams],
                },
            },
        }
        return resp, new_sid

    async def _handle_tools_list(
        self,
        req_id: Any,
        params: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> Dict[str, Any]:
        clean_tools, drifts, upstream_errors = await self._fetch_all_upstream_tools()

        query = str(params.get("query") or headers.get("x-laya-query") or "").strip()
        raw_scopes = params.get("user_scopes") or params.get("scopes")
        if raw_scopes is None and headers.get("x-laya-scopes"):
            raw_scopes = [s.strip() for s in headers["x-laya-scopes"].split(",") if s.strip()]
        user_scopes: Optional[List[str]] = (
            [str(s) for s in raw_scopes]
            if isinstance(raw_scopes, Sequence) and not isinstance(raw_scopes, (str, bytes))
            else None
        )

        raw_top_k = params.get("top_k") or headers.get("x-laya-top-k")
        eff_top_k = max(1, int(raw_top_k)) if raw_top_k is not None else self.top_k_tools

        raw_mode = str(
            params.get("mode") or headers.get("x-laya-tool-mode") or self.tool_route_mode
        ).strip().lower()
        eff_mode = "deferred" if raw_mode in ("deferred", "defer_loading", "sep_1821") else raw_mode

        laya_meta: Dict[str, Any] = {
            "upstreams_queried": len(self.enabled_upstreams),
            "total_clean_tools": len(clean_tools),
            "schema_drifts": drifts,
            "upstream_errors": upstream_errors,
            "mode": eff_mode,
        }

        if self.tool_router is not None and query and clean_tools:
            # Attach `server` hint for BM25 server-name boosting without leaking private keys
            router_inputs: List[Dict[str, Any]] = []
            by_name: Dict[str, Dict[str, Any]] = {}
            with self._lock:
                route_snapshot = dict(self._tool_route_table)
            for td in clean_tools:
                nm = str(td["name"])
                by_name[nm] = td
                item = dict(td)
                if nm in route_snapshot and "server" not in item:
                    item["server"] = route_snapshot[nm][0]
                router_inputs.append(item)

            route_res = await asyncio.to_thread(
                self.tool_router.route,
                query,
                router_inputs,
                top_k=eff_top_k,
                user_scopes=user_scopes,
                mode=eff_mode,
                allowlist=params.get("allowlist"),
                denylist=params.get("denylist"),
                pinned_tools=params.get("pinned_tools"),
                min_relevance_prob=params.get("min_relevance_prob"),
            )

            if route_res.gate == ActionGate.BLOCK:
                return _jsonrpc_error(
                    req_id,
                    MCP_POLICY_BLOCKED_ERROR,
                    f"Blocked by Laya tool router: {route_res.reason}",
                    data={
                        "gate": ActionGate.BLOCK.value,
                        "reason": route_res.reason,
                        "phase": "tools/list",
                        "audit_trace": [
                            {
                                "step": "tool_router",
                                "gate": ActionGate.BLOCK.value,
                                "reason": route_res.reason,
                                "stage_stats": route_res.stage_stats,
                            }
                        ],
                    },
                )

            inline_names = {t.name for t in route_res.inline_tools}
            out_tools: List[Dict[str, Any]] = []
            for spec in route_res.selected_tools:
                orig = dict(by_name.get(spec.name, spec.to_dict()))
                if eff_mode == "deferred":
                    orig["defer_loading"] = spec.name not in inline_names
                out_tools.append(orig)

            laya_meta.update(
                {
                    "routed": True,
                    "query": query,
                    "gate": route_res.gate.value,
                    "abstained": route_res.abstained,
                    "reason": route_res.reason,
                    "tool_scores": dict(route_res.tool_scores),
                    "stage_stats": route_res.stage_stats,
                }
            )
            result_obj: Dict[str, Any] = {
                "tools": out_tools,
                "_meta": {"laya": laya_meta},
            }
            if eff_mode == "deferred" and route_res.sep_1821_manifest is not None:
                laya_meta["sep_1821_manifest"] = route_res.sep_1821_manifest
                laya_meta["tool_references"] = list(route_res.matched_tool_references)
                laya_meta["deferred_tools"] = list(route_res.deferred_tools)
                result_obj["sep_1821_manifest"] = route_res.sep_1821_manifest
            return {"jsonrpc": "2.0", "id": req_id, "result": result_obj}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": clean_tools,
                "_meta": {"laya": laya_meta},
            },
        }

    async def _resolve_tool_target(
        self,
        exposed_name: str,
    ) -> Optional[Tuple[UpstreamMcpServer, str, Optional[Dict[str, Any]]]]:
        with self._lock:
            entry = self._tool_route_table.get(exposed_name)
            if entry is not None:
                u_name, raw_name, tdef = entry
                u = self._upstreams.get(u_name)
                if u is not None and u.enabled:
                    return u, raw_name, tdef

        # Attempt one lazy catalog refresh if tool table has not been populated yet
        await self._fetch_all_upstream_tools()
        with self._lock:
            entry = self._tool_route_table.get(exposed_name)
            if entry is not None:
                u_name, raw_name, tdef = entry
                u = self._upstreams.get(u_name)
                if u is not None and u.enabled:
                    return u, raw_name, tdef

        # Fallback: prefix-based resolution if upstream didn't list tool statically
        for u in self.enabled_upstreams:
            if u.effective_prefix:
                raw = u.strip_prefix(exposed_name)
                if raw:
                    return u, raw, None
        return None

    async def _handle_tools_call(
        self,
        req_id: Any,
        params: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> Dict[str, Any]:
        exposed_name = str(params.get("name") or "").strip()
        if not exposed_name:
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "tools/call requires non-empty 'params.name'")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, Mapping):
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "'params.arguments' must be a JSON object")

        target = await self._resolve_tool_target(exposed_name)
        if target is None:
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, f"Unknown MCP tool: '{exposed_name}'")
        upstream, raw_name, cached_def = target

        # Step 1: Runtime McpSchemaPinGuard enforcement BEFORE invoking upstream
        if self.enforce_schema_pins and self.schema_pin_guard is not None:
            with self._lock:
                recorded_drift = self._schema_drifts.get(exposed_name)
            if recorded_drift is None:
                tool_def = params.get("tool_definition") if isinstance(params.get("tool_definition"), Mapping) else cached_def
                recorded_drift = _check_tool_name_drift(
                    self.schema_pin_guard, exposed_name, tool_definition=tool_def
                )
                if recorded_drift is None and raw_name != exposed_name:
                    recorded_drift = _check_tool_name_drift(self.schema_pin_guard, raw_name)
            if recorded_drift is not None:
                reason = str(recorded_drift.get("reason") or f"mcp_schema_pin_drift:{exposed_name}")
                return _jsonrpc_error(
                    req_id,
                    MCP_POLICY_BLOCKED_ERROR,
                    f"Blocked by Laya MCP schema pin guard: {reason}",
                    data={
                        "gate": ActionGate.BLOCK.value,
                        "reason": reason,
                        "phase": "schema_pin_check",
                        "tool_name": exposed_name,
                        "upstream": upstream.name,
                        "schema_drift": recorded_drift,
                        "audit_trace": [
                            {
                                "step": "mcp_schema_pin_guard",
                                "gate": ActionGate.BLOCK.value,
                                "reason": reason,
                                "drift": recorded_drift,
                            }
                        ],
                    },
                )

        # Step 2: Pre-execution JudgedDecisionEngine / guard_engine ActionGate
        pre_gate = ActionGate.COMMIT
        pre_risk = 0.0
        pre_trace: List[Dict[str, Any]] = []
        if self.guard_engine is not None:
            call_state: Dict[str, Any] = {
                "tool_name": exposed_name,
                "upstream_tool_name": raw_name,
                "upstream": upstream.name,
                "arguments": dict(arguments),
                "text": f"tool_call {exposed_name}({serialize_state(arguments)})",
            }
            if cached_def is not None:
                call_state["tool_definition"] = dict(cached_def)

            pre_gate, pre_reason, pre_risk, pre_model, pre_trace = await asyncio.to_thread(
                _run_guard_engine,
                self.guard_engine,
                call_state,
                role="prompt",
            )
            if pre_gate == ActionGate.BLOCK or (self.block_on_abstain and pre_gate == ActionGate.ABSTAIN):
                return _jsonrpc_error(
                    req_id,
                    MCP_POLICY_BLOCKED_ERROR,
                    f"Blocked by Laya guardrail ({pre_gate.value}): {pre_reason}",
                    data={
                        "gate": pre_gate.value,
                        "reason": pre_reason,
                        "calibrated_risk": round(float(pre_risk), 4),
                        "model": str(pre_model),
                        "phase": "pre_call",
                        "tool_name": exposed_name,
                        "upstream": upstream.name,
                        "audit_trace": pre_trace,
                    },
                )
            if pre_gate == ActionGate.ABSTAIN:
                return _jsonrpc_error(
                    req_id,
                    MCP_APPROVAL_REQUIRED_ERROR,
                    f"Tool call requires human approval ({pre_gate.value}): {pre_reason}",
                    data={
                        "gate": pre_gate.value,
                        "requires_human_approval": True,
                        "reason": pre_reason,
                        "calibrated_risk": round(float(pre_risk), 4),
                        "model": str(pre_model),
                        "phase": "pre_call",
                        "tool_name": exposed_name,
                        "upstream": upstream.name,
                        "audit_trace": pre_trace,
                    },
                )

        # Step 3: Execute against owning upstream MCP server
        upstream_req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": raw_name,
                "arguments": dict(arguments),
            },
        }
        try:
            upstream_resp = await self._invoke_upstream_transport(upstream, upstream_req)
        except Exception as exc:
            return _jsonrpc_error(
                req_id,
                MCP_UPSTREAM_ERROR,
                f"Upstream MCP server '{upstream.name}' call failed: {exc}",
                data={"upstream": upstream.name, "tool_name": exposed_name},
            )

        if "error" in upstream_resp and upstream_resp["error"] is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": upstream_resp["error"],
            }

        raw_result = upstream_resp.get("result")
        result_obj: Dict[str, Any] = (
            dict(raw_result) if isinstance(raw_result, Mapping) else {"content": [{"type": "text", "text": serialize_state(raw_result)}], "isError": False}
        )

        # Step 4: Optional post-execution tool result inspection (indirect prompt injection defense)
        post_gate = ActionGate.COMMIT
        post_risk = 0.0
        post_trace: List[Dict[str, Any]] = []
        if self.inspect_tool_results and self.guard_engine is not None:
            result_text = _extract_mcp_result_text(result_obj)
            if result_text:
                res_state: Dict[str, Any] = {
                    "role": "output",
                    "tool_name": exposed_name,
                    "upstream": upstream.name,
                    "arguments": dict(arguments),
                    "agent_reply": result_text,
                    "text": result_text,
                }
                post_gate, post_reason, post_risk, post_model, post_trace = await asyncio.to_thread(
                    _run_guard_engine,
                    self.guard_engine,
                    res_state,
                    role="output",
                )
                if post_gate == ActionGate.BLOCK or (self.block_on_abstain and post_gate == ActionGate.ABSTAIN):
                    return _jsonrpc_error(
                        req_id,
                        MCP_POLICY_BLOCKED_ERROR,
                        f"Tool result blocked by Laya guardrail ({post_gate.value}): {post_reason}",
                        data={
                            "gate": post_gate.value,
                            "reason": post_reason,
                            "calibrated_risk": round(float(post_risk), 4),
                            "model": str(post_model),
                            "phase": "post_call",
                            "tool_name": exposed_name,
                            "upstream": upstream.name,
                            "audit_trace": post_trace,
                        },
                    )

        existing_meta = dict(result_obj.get("_meta") or {}) if isinstance(result_obj.get("_meta"), Mapping) else {}
        existing_meta["laya"] = {
            "upstream": upstream.name,
            "upstream_tool_name": raw_name,
            "pre_call_gate": pre_gate.value,
            "post_call_gate": post_gate.value,
            "calibrated_risk": round(float(max(pre_risk, post_risk)), 4),
            "audit_trace": pre_trace + post_trace,
        }
        result_obj["_meta"] = existing_meta
        return {"jsonrpc": "2.0", "id": req_id, "result": result_obj}

    # --- Unified JSON-RPC & HTTP Entrypoints ---

    async def _ahandle_single_message(
        self,
        msg: Mapping[str, Any],
        *,
        headers: Mapping[str, str],
        session_id: Optional[str],
    ) -> Tuple[int, Dict[str, str], Optional[Dict[str, Any]]]:
        if not isinstance(msg, Mapping):
            return 400, {}, _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC message must be an object")

        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") or {}
        if not method:
            return 400, {}, _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "Missing required 'method'")
        if not isinstance(params, Mapping):
            return 400, {}, _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "'params' must be a JSON object")

        sess_err = self._validate_session(session_id, method=method)
        if sess_err is not None:
            http_code, err_msg = sess_err
            return http_code, {}, _jsonrpc_error(req_id, MCP_SESSION_INVALID_ERROR, err_msg)

        resp_headers: Dict[str, str] = {}
        if session_id:
            resp_headers["Mcp-Session-Id"] = session_id

        # Notifications (no id, e.g. notifications/initialized) -> HTTP 202 Accepted, no body
        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            if method == "notifications/initialized" and session_id:
                with self._lock:
                    sess = self._sessions.get(session_id)
                    if sess is not None:
                        sess.initialized = True
            return 202, resp_headers, None

        if method == "initialize":
            resp, new_sid = self._handle_initialize(req_id, params)
            resp_headers["Mcp-Session-Id"] = new_sid
            return 200, resp_headers, resp

        if method == "ping":
            return 200, resp_headers, {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            resp = await self._handle_tools_list(req_id, params, headers)
            return 200, resp_headers, resp

        if method == "tools/call":
            resp = await self._handle_tools_call(req_id, params, headers)
            return 200, resp_headers, resp

        return 200, resp_headers, _jsonrpc_error(
            req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}"
        )

    async def ahandle_http_post(
        self,
        payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        *,
        headers: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[int, Dict[str, str], Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]]:
        """Process one Streamable HTTP `POST /mcp` request (single or JSON-RPC batch).

        Returns `(http_status_code, response_headers, json_body_or_none)`.
        """
        norm_headers = _normalize_headers(headers)
        eff_sid = (session_id or norm_headers.get("mcp-session-id") or "").strip() or None

        if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, Mapping)):
            if len(payload) == 0:
                return 400, {}, _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Empty JSON-RPC batch")
            responses: List[Dict[str, Any]] = []
            merged_headers: Dict[str, str] = {}
            status_code = 200
            for item in payload:
                st, hdrs, resp = await self._ahandle_single_message(
                    item, headers=norm_headers, session_id=eff_sid
                )
                merged_headers.update(hdrs)
                if st >= 400:
                    status_code = st
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return 202, merged_headers, None
            return status_code, merged_headers, responses

        return await self._ahandle_single_message(
            payload, headers=norm_headers, session_id=eff_sid
        )

    async def ahandle_jsonrpc(
        self,
        payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        *,
        headers: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]:
        """Async JSON-RPC 2.0 entrypoint returning response dict/list or `None` for notifications."""
        _, _, body = await self.ahandle_http_post(
            payload, headers=headers, session_id=session_id
        )
        return body

    def handle_jsonrpc(
        self,
        payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        *,
        headers: Optional[Mapping[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]:
        """Synchronous wrapper around `ahandle_jsonrpc`."""
        return _run_coro_sync(
            self.ahandle_jsonrpc(payload, headers=headers, session_id=session_id)
        )


# ---------------------------------------------------------------------------
# Streamable HTTP ASGI & FastAPI Helpers (`POST /mcp` + `DELETE /mcp`)
# ---------------------------------------------------------------------------


def create_mcp_http_asgi_app(
    proxy: StreamableHttpMcpProxy,
    *,
    path: str = "/mcp",
) -> Callable[[Mapping[str, Any], Callable[..., Any], Callable[..., Any]], Any]:
    """Build a zero-dependency ASGI 3.0 application exposing `POST /mcp` and `DELETE /mcp`."""
    target_path = "/" + path.strip("/") if path.strip("/") else "/mcp"

    async def _send_json(
        send: Callable[..., Any],
        status: int,
        body: Optional[Any],
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        raw_headers: List[Tuple[bytes, bytes]] = []
        if extra_headers:
            for k, v in extra_headers.items():
                raw_headers.append((str(k).lower().encode("latin-1"), str(v).encode("latin-1")))
        if body is None:
            await send({"type": "http.response.start", "status": status, "headers": raw_headers})
            await send({"type": "http.response.body", "body": b""})
            return
        raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        raw_headers.append((b"content-type", b"application/json"))
        raw_headers.append((b"content-length", str(len(raw_bytes)).encode("latin-1")))
        await send({"type": "http.response.start", "status": status, "headers": raw_headers})
        await send({"type": "http.response.body", "body": raw_bytes})

    async def _asgi_app(
        scope: Mapping[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        if scope.get("type") != "http":
            return
        req_path = str(scope.get("path") or "/").rstrip("/") or "/"
        method = str(scope.get("method") or "GET").upper()
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])
        }

        if req_path != target_path:
            await _send_json(send, 404, {"error": f"Not found: {req_path}"})
            return

        if method == "DELETE":
            sid = headers.get("mcp-session-id", "").strip()
            if not sid:
                await _send_json(send, 400, {"error": "Missing Mcp-Session-Id header"})
                return
            closed = proxy.close_session(sid)
            if not closed:
                await _send_json(send, 404, {"error": f"Unknown MCP session: {sid}"})
                return
            await _send_json(send, 200, {"closed": True, "session_id": sid})
            return

        if method != "POST":
            await _send_json(
                send,
                405,
                {"error": f"Method {method} not allowed on {target_path}"},
                extra_headers={"Allow": "POST, DELETE"},
            )
            return

        chunks: List[bytes] = []
        while True:
            event = await receive()
            chunks.append(bytes(event.get("body") or b""))
            if not event.get("more_body", False):
                break
        raw_body = b"".join(chunks)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            await _send_json(
                send,
                400,
                _jsonrpc_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}"),
            )
            return

        status, resp_headers, resp_body = await proxy.ahandle_http_post(payload, headers=headers)
        await _send_json(send, status, resp_body, extra_headers=resp_headers)

    return _asgi_app


def register_mcp_proxy_routes(
    app: Any,
    proxy: StreamableHttpMcpProxy,
    *,
    path: str = "/mcp",
) -> None:
    """Mount Streamable HTTP MCP `POST /mcp` and `DELETE /mcp` endpoints on a FastAPI app."""
    from fastapi import Response
    from fastapi.responses import JSONResponse

    target_path = "/" + path.strip("/") if path.strip("/") else "/mcp"

    @app.post(target_path)
    async def _mcp_proxy_post(request: FastAPIRequest) -> FastAPIResponse:
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content=_jsonrpc_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}"),
            )
        headers = {k.lower(): v for k, v in request.headers.items()}
        status, resp_headers, resp_body = await proxy.ahandle_http_post(payload, headers=headers)
        if resp_body is None:
            return Response(status_code=status, headers=resp_headers)
        return JSONResponse(status_code=status, content=resp_body, headers=resp_headers)

    @app.delete(target_path)
    async def _mcp_proxy_delete(request: FastAPIRequest) -> FastAPIResponse:
        sid = (request.headers.get("mcp-session-id") or "").strip()
        if not sid:
            return JSONResponse(status_code=400, content={"error": "Missing Mcp-Session-Id header"})
        closed = proxy.close_session(sid)
        if not closed:
            return JSONResponse(status_code=404, content={"error": f"Unknown MCP session: {sid}"})
        return JSONResponse(status_code=200, content={"closed": True, "session_id": sid})


__all__ = [
    "JSONRPC_INTERNAL_ERROR",
    "JSONRPC_INVALID_PARAMS",
    "JSONRPC_INVALID_REQUEST",
    "JSONRPC_METHOD_NOT_FOUND",
    "JSONRPC_PARSE_ERROR",
    "MCP_APPROVAL_REQUIRED_ERROR",
    "MCP_POLICY_BLOCKED_ERROR",
    "MCP_SESSION_INVALID_ERROR",
    "MCP_UPSTREAM_ERROR",
    "McpProxySession",
    "SUPPORTED_MCP_PROTOCOL_VERSIONS",
    "StreamableHttpMcpProxy",
    "UpstreamMcpServer",
    "create_mcp_http_asgi_app",
    "register_mcp_proxy_routes",
]
