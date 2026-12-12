"""Envoy `ext_proc` v3, `ext_authz` v3 & Solo.io `agentgateway` ExtMCP Sidecar (`laya-as-judge`).

Protocol-faithful gateway control-plane handlers with ZERO mandatory third-party
dependencies beyond Python's standard library (plus optional `grpcio` when serving
native gRPC over HTTP/2 and optional `fastapi` when mounting the JSON/HTTP bridge):

  - `EnvoyExtProcHandler`:
      Envoy External Processing (`envoy.service.ext_proc.v3.ExternalProcessor`)
      state machine for `request_headers`, `request_body`, `response_headers`, and
      `response_body`. Evaluates ingress/egress safety (`guard_engine`), runs
      calibrated LLM selection (`model_router.route(...)`), rewrites `"model"` and
      optional `"reasoning_effort"` via Envoy `body_mutation`, injects `x-laya-*`
      headers via `header_mutation`, short-circuits with HTTP `403`
      `immediate_response` on `ActionGate.BLOCK`, and closes the online learning
      loop via `model_router.record_feedback(...)`.

  - `EnvoyExtAuthzHandler`:
      Envoy External Authorization (`envoy.service.auth.v3.Authorization`) handler
      mapping `CheckRequest` -> `CheckResponse` (`status_code: 0` OK with
      `ok_response.headers` vs `status_code: 7` PERMISSION_DENIED with
      `denied_response.status.code: 403` and structured JSON `audit_trace` body).

  - `AgentgatewayExtMCPHandler`:
      Solo.io `agentgateway` ExtMCP inspector for `mcp.tools.list` (50–500+ tool
      filtering via `ToolRouter` + `McpSchemaPinGuard` runtime rug-pull checks),
      `mcp.tools.call` (pre-execution `ActionGate` + schema pin enforcement), and
      `mcp.tools.result` (post-call indirect prompt injection defense).

  - `LayaGrpcSidecarServer`:
      Unified gRPC server (when `grpcio` is installed) + JSON/HTTP bridge helpers
      (`handle_ext_proc_dict`, `handle_ext_authz_dict`, `handle_ext_mcp_dict`)
      and optional FastAPI route mounter (`mount_fastapi_routes`).
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import importlib
import importlib.util
import json
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

try:
    from fastapi import Request as FastAPIRequest
except ImportError:  # pragma: no cover - optional server dependency
    FastAPIRequest = Any  # type: ignore[misc,assignment]

from .engine.base import BaseDecisionEngine, serialize_state
from .integrations.gateway_adapters import (
    _extract_response_text,
    _invoke_model_router,
    _messages_to_text,
    _run_guard_engine,
)
from .judged_decision import ActionGate, AuditPolicy, JudgedDecisionEngine
from .judges.base import BaseJudge
from .model_router import ModelRouter
from .tool_router import ToolRouter

# ---------------------------------------------------------------------------
# Protocol Constants & Custom Error
# ---------------------------------------------------------------------------

ENVOY_EXT_PROC_SERVICE = "envoy.service.ext_proc.v3.ExternalProcessor"
ENVOY_EXT_PROC_METHOD = "Process"

ENVOY_EXT_AUTHZ_SERVICE = "envoy.service.auth.v3.Authorization"
ENVOY_EXT_AUTHZ_METHOD = "Check"

AGENTGATEWAY_EXTMCP_SERVICE = "laya.gateway.ext.v1.AgentgatewayExtMCP"
AGENTGATEWAY_EXTMCP_METHOD = "Inspect"
AGENTGATEWAY_EXTMCP_STREAM_METHOD = "InspectStream"

GRPC_STATUS_OK = 0
GRPC_STATUS_INVALID_ARGUMENT = 3
GRPC_STATUS_PERMISSION_DENIED = 7

_SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-auth-token",
    }
)


class GrpcUnavailableError(ImportError, RuntimeError):
    """Raised when `serve()` / `start()` is invoked without optional `grpcio` installed."""


def grpc_available() -> bool:
    """Return True if optional `grpcio` (`grpc` module) is importable."""
    return importlib.util.find_spec("grpc") is not None


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Headers, Body Decoding, Schema Pinning, Protobuf Wire)
# ---------------------------------------------------------------------------


def _normalize_header_prefix(prefix: str) -> str:
    clean = str(prefix or "x-laya-").strip().lower()
    if not clean:
        return "x-laya-"
    return clean if clean.endswith("-") else f"{clean}-"


def _decode_header_value(entry: Mapping[str, Any]) -> str:
    if "value" in entry and entry["value"] is not None:
        return str(entry["value"])
    raw = entry.get("raw_value")
    if isinstance(raw, (bytes, bytearray)):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            return base64.b64decode(raw, validate=True).decode("utf-8", errors="replace")
        except Exception:
            return raw
    return ""


def _parse_envoy_headers(raw_headers: Any) -> Dict[str, str]:
    """Normalize Envoy v3 HeaderMap (`{headers: [{key, value|raw_value}]}`, list, or dict)."""
    out: Dict[str, str] = {}
    if raw_headers is None:
        return out
    if isinstance(raw_headers, Mapping):
        nested = raw_headers.get("headers")
        if isinstance(nested, Mapping) and "headers" in nested:
            nested = nested.get("headers")
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            for item in nested:
                if isinstance(item, Mapping) and item.get("key") is not None:
                    out[str(item["key"]).lower()] = _decode_header_value(item)
            return out
        if isinstance(nested, Mapping):
            for k, v in nested.items():
                out[str(k).lower()] = str(v)
            return out
        for k, v in raw_headers.items():
            if k in ("end_of_stream", "attributes"):
                continue
            if isinstance(v, (str, int, float, bool)):
                out[str(k).lower()] = str(v)
        return out
    if isinstance(raw_headers, Sequence) and not isinstance(raw_headers, (str, bytes)):
        for item in raw_headers:
            if isinstance(item, Mapping) and item.get("key") is not None:
                out[str(item["key"]).lower()] = _decode_header_value(item)
    return out


def _redact_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    """Strip secret-bearing headers before forwarding context into judges or audit traces."""
    return {
        k: ("[REDACTED]" if k.lower() in _SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


def _build_header_value_options(headers: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Build canonical Envoy v3 `repeated HeaderValueOption` list."""
    return [
        {
            "header": {"key": str(k).lower(), "value": str(v)},
            "append_action": "OVERWRITE_IF_EXISTS_OR_ADD",
        }
        for k, v in headers.items()
        if v is not None
    ]


def _build_header_mutation(
    set_headers: Optional[Mapping[str, str]] = None,
    remove_headers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    mut: Dict[str, Any] = {}
    if set_headers:
        mut["set_headers"] = _build_header_value_options(set_headers)
    if remove_headers:
        mut["remove_headers"] = [str(h).lower() for h in remove_headers]
    return mut


def _decode_body_bytes(raw_body: Any) -> bytes:
    """Decode body payload from bytes, JSON dict, UTF-8 string, or base64 string."""
    if raw_body is None:
        return b""
    if isinstance(raw_body, bytes):
        return raw_body
    if isinstance(raw_body, bytearray):
        return bytes(raw_body)
    if isinstance(raw_body, Mapping):
        return json.dumps(raw_body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if isinstance(raw_body, str):
        stripped = raw_body.strip()
        if not stripped:
            return b""
        # Plain JSON string or text first
        if stripped.startswith(("{", "[")):
            return raw_body.encode("utf-8")
        return raw_body.encode("utf-8")
    return str(raw_body).encode("utf-8")


def _try_parse_json_body(raw_bytes: bytes) -> Tuple[Optional[Any], str]:
    """Attempt UTF-8 JSON parse (falling back to base64 decode if raw_bytes is b64-encoded JSON)."""
    if not raw_bytes:
        return None, ""
    text = raw_bytes.decode("utf-8", errors="replace")
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            return json.loads(stripped), text
        except json.JSONDecodeError:
            pass
    # Envoy ProtoJSON encodes `bytes body` fields as standard base64
    if stripped and len(stripped) % 4 == 0:
        try:
            decoded = base64.b64decode(stripped, validate=True).decode("utf-8")
            if decoded.strip().startswith(("{", "[")):
                return json.loads(decoded), decoded
        except Exception:
            pass
    return None, text


def _has_vision_content(messages: Any) -> bool:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return False
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for part in content:
                if isinstance(part, Mapping):
                    ptype = str(part.get("type", "")).lower()
                    if ptype in ("image_url", "image", "input_image") or "image_url" in part:
                        return True
    return False


def _verify_tool_with_pin_guard(guard: Any, tool: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Verify one tool dict against `McpSchemaPinGuard` or a duck-typed guard.

    Returns a drift dict if violated, or `None` if verified clean.
    """
    if guard is None:
        return None
    tool_name = str(tool.get("name") or tool.get("tool_name") or "")
    try:
        if hasattr(guard, "verify_tool") and callable(guard.verify_tool):
            try:
                res = guard.verify_tool(tool)
            except TypeError:
                schema = tool.get("inputSchema") or tool.get("input_schema") or {}
                res = guard.verify_tool(tool_name, str(tool.get("description", "")), schema)
        elif hasattr(guard, "verify") and callable(guard.verify):
            res = guard.verify(tool)
        elif callable(guard):
            res = guard(tool)
        else:
            return None
    except Exception as exc:
        return {
            "tool_name": tool_name,
            "gate": ActionGate.BLOCK.value,
            "reason": f"mcp_schema_pin_error:{exc}",
        }

    if res is None or res is True:
        return None
    if res is False:
        return {
            "tool_name": tool_name,
            "gate": ActionGate.BLOCK.value,
            "reason": f"mcp_schema_pin_mismatch:{tool_name}",
        }
    if hasattr(res, "to_dict") and callable(res.to_dict):
        return dict(res.to_dict())
    if isinstance(res, Mapping):
        if res.get("valid") is True or res.get("ok") is True or res.get("drifted") is False:
            return None
        d = dict(res)
        d.setdefault("tool_name", tool_name)
        d.setdefault("gate", ActionGate.BLOCK.value)
        d.setdefault("reason", f"mcp_schema_pin_drift:{tool_name}")
        return d
    return {
        "tool_name": tool_name,
        "gate": ActionGate.BLOCK.value,
        "reason": str(getattr(res, "reason", f"mcp_schema_pin_drift:{tool_name}")),
    }


def _check_tools_with_pin_guard(
    guard: Any,
    tools: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition tools into `(clean_tools, drift_dicts)` using `McpSchemaPinGuard` or duck-typed guard."""
    if guard is None:
        return [dict(t) for t in tools], []
    if hasattr(guard, "check_tools") and callable(guard.check_tools):
        clean_raw, drifts_raw = guard.check_tools(list(tools))
        clean = [dict(t) for t in clean_raw]
        drifts = [
            dict(d.to_dict()) if hasattr(d, "to_dict") else dict(d)
            for d in drifts_raw
        ]
        return clean, drifts

    clean = []
    drifts = []
    for t in tools:
        td = dict(t)
        drift = _verify_tool_with_pin_guard(guard, td)
        if drift is not None:
            drifts.append(drift)
        else:
            clean.append(td)
    return clean, drifts


def _check_tool_name_drift(guard: Any, tool_name: str, tool_definition: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Check whether a tool call targets a drifted or disallowed unpinned tool."""
    if guard is None:
        return None
    if tool_definition is not None:
        drift = _verify_tool_with_pin_guard(guard, tool_definition)
        if drift is not None:
            return drift
    if hasattr(guard, "get_drift") and callable(guard.get_drift):
        existing = guard.get_drift(tool_name)
        if existing is not None:
            return existing.to_dict() if hasattr(existing, "to_dict") else dict(existing)
    # Enforce strict pin-only mode if configured on McpSchemaPinGuard
    if getattr(guard, "allow_unpinned", True) is False:
        pins = getattr(guard, "pins", None)
        if isinstance(pins, Mapping) and tool_name not in pins:
            return {
                "tool_name": tool_name,
                "gate": ActionGate.BLOCK.value,
                "reason": f"mcp_unpinned_tool:{tool_name}",
            }
    return None


# ---------------------------------------------------------------------------
# Minimal Pure-Python Protobuf Wire Codec (for real Envoy gRPC wire frames)
# ---------------------------------------------------------------------------


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    result = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in protobuf payload")


def _pb_iter_fields(buf: bytes) -> Iterator[Tuple[int, int, Any]]:
    """Yield `(field_number, wire_type, raw_value)` tuples from a protobuf message."""
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _decode_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _decode_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _decode_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _pb_varint_field(field_num: int, val: int) -> bytes:
    if val == 0:
        return b""
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _pb_bytes_field(field_num: int, data: bytes) -> bytes:
    if not data:
        return b""
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _pb_str_field(field_num: int, text: str) -> bytes:
    return _pb_bytes_field(field_num, text.encode("utf-8")) if text else b""


def _pb_encode_header_value_option(opt: Mapping[str, Any]) -> bytes:
    hdr = opt.get("header") if isinstance(opt.get("header"), Mapping) else opt
    key = str(hdr.get("key", ""))
    val = str(hdr.get("value", ""))
    # HeaderValue: 1=key, 2=value, 3=raw_value
    hv = _pb_str_field(1, key) + _pb_str_field(2, val)
    # HeaderValueOption: 1=header, 3=append_action (OVERWRITE_IF_EXISTS_OR_ADD = 2)
    return _pb_bytes_field(1, hv) + _pb_varint_field(3, 2)


def _pb_encode_header_mutation(mut: Mapping[str, Any]) -> bytes:
    out = bytearray()
    for opt in mut.get("set_headers") or []:
        out.extend(_pb_bytes_field(1, _pb_encode_header_value_option(opt)))
    for rem in mut.get("remove_headers") or []:
        out.extend(_pb_str_field(2, str(rem)))
    return bytes(out)


def _pb_encode_common_response(resp: Mapping[str, Any]) -> bytes:
    out = bytearray()
    status_str = str(resp.get("status", "CONTINUE")).upper()
    if status_str == "CONTINUE_AND_REPLACE":
        out.extend(_pb_varint_field(1, 1))
    if resp.get("header_mutation"):
        out.extend(_pb_bytes_field(2, _pb_encode_header_mutation(resp["header_mutation"])))
    if resp.get("body_mutation"):
        bm = resp["body_mutation"]
        bm_bytes = bytearray()
        if "body" in bm and bm["body"] is not None:
            body_raw = bm["body"].encode("utf-8") if isinstance(bm["body"], str) else bytes(bm["body"])
            bm_bytes.extend(_pb_bytes_field(1, body_raw))
        elif bm.get("clear_body"):
            bm_bytes.extend(_pb_varint_field(2, 1))
        out.extend(_pb_bytes_field(3, bytes(bm_bytes)))
    if resp.get("clear_route_cache"):
        out.extend(_pb_varint_field(5, 1))
    return bytes(out)


def decode_envoy_check_request_wire(raw: bytes) -> Dict[str, Any]:
    """Decode either JSON bytes or raw Envoy v3 `CheckRequest` protobuf bytes into a dict."""
    if not raw:
        return {}
    stripped = raw.lstrip()
    if stripped.startswith(b"{"):
        return json.loads(stripped.decode("utf-8"))

    http_headers: Dict[str, str] = {}
    http_req: Dict[str, Any] = {"headers": http_headers}
    for fnum, wtype, val in _pb_iter_fields(raw):
        if fnum == 1 and wtype == 2:  # AttributeContext attributes
            for afnum, awtype, aval in _pb_iter_fields(val):
                if afnum == 4 and awtype == 2:  # Request request
                    for rfnum, rwtype, rval in _pb_iter_fields(aval):
                        if rfnum == 2 and rwtype == 2:  # HttpRequest http
                            for hfnum, hwtype, hval in _pb_iter_fields(rval):
                                if hfnum == 1 and hwtype == 2:
                                    http_req["id"] = hval.decode("utf-8", errors="replace")
                                elif hfnum == 2 and hwtype == 2:
                                    http_req["method"] = hval.decode("utf-8", errors="replace")
                                elif hfnum == 3 and hwtype == 2:  # map<string, string> entry
                                    mk, mv = "", ""
                                    for ef, ew, ev in _pb_iter_fields(hval):
                                        if ef == 1 and ew == 2:
                                            mk = ev.decode("utf-8", errors="replace")
                                        elif ef == 2 and ew == 2:
                                            mv = ev.decode("utf-8", errors="replace")
                                    if mk:
                                        http_headers[mk.lower()] = mv
                                elif hfnum == 4 and hwtype == 2:
                                    http_req["path"] = hval.decode("utf-8", errors="replace")
                                elif hfnum == 5 and hwtype == 2:
                                    http_req["host"] = hval.decode("utf-8", errors="replace")
                                elif hfnum == 11 and hwtype == 2:
                                    http_req["body"] = hval.decode("utf-8", errors="replace")
                                elif hfnum == 12 and hwtype == 2:
                                    http_req["raw_body"] = hval
    return {"attributes": {"request": {"http": http_req}}}


def encode_envoy_check_response_wire(resp: Mapping[str, Any], *, as_json: bool = False) -> bytes:
    """Encode an Envoy v3 `CheckResponse` dict to protobuf wire bytes (or JSON bytes)."""
    if as_json:
        return json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    out = bytearray()
    status_obj = resp.get("status") if isinstance(resp.get("status"), Mapping) else {}
    code = int(status_obj.get("code", resp.get("status_code", 0)))
    msg = str(status_obj.get("message", ""))
    st_bytes = _pb_varint_field(1, code) + _pb_str_field(2, msg)
    if st_bytes:
        out.extend(_pb_bytes_field(1, st_bytes))

    if "denied_response" in resp and isinstance(resp["denied_response"], Mapping):
        dr = resp["denied_response"]
        dr_bytes = bytearray()
        http_code = int((dr.get("status") or {}).get("code", 403))
        dr_bytes.extend(_pb_bytes_field(1, _pb_varint_field(1, http_code)))
        for opt in dr.get("headers") or []:
            dr_bytes.extend(_pb_bytes_field(2, _pb_encode_header_value_option(opt)))
        if dr.get("body"):
            dr_bytes.extend(_pb_str_field(3, str(dr["body"])))
        out.extend(_pb_bytes_field(2, bytes(dr_bytes)))
    elif "ok_response" in resp and isinstance(resp["ok_response"], Mapping):
        okr = resp["ok_response"]
        ok_bytes = bytearray()
        for opt in okr.get("headers") or []:
            ok_bytes.extend(_pb_bytes_field(2, _pb_encode_header_value_option(opt)))
        out.extend(_pb_bytes_field(3, bytes(ok_bytes)))

    return bytes(out)


def decode_envoy_ext_proc_request_wire(raw: bytes) -> Dict[str, Any]:
    """Decode either JSON bytes or raw Envoy v3 `ProcessingRequest` protobuf bytes into a dict."""
    if not raw:
        return {}
    stripped = raw.lstrip()
    if stripped.startswith(b"{"):
        return json.loads(stripped.decode("utf-8"))

    def _decode_http_headers(msg_bytes: bytes) -> Dict[str, Any]:
        hdr_list: List[Dict[str, str]] = []
        eos = False
        for fn, wt, v in _pb_iter_fields(msg_bytes):
            if fn == 1 and wt == 2:  # HeaderMap headers
                for hfn, hwt, hv in _pb_iter_fields(v):
                    if hfn == 1 and hwt == 2:  # HeaderValue
                        k, val_s = "", ""
                        for kfn, kwt, kv in _pb_iter_fields(hv):
                            if kfn == 1 and kwt == 2:
                                k = kv.decode("utf-8", errors="replace")
                            elif kfn in (2, 3) and kwt == 2:
                                val_s = kv.decode("utf-8", errors="replace")
                        if k:
                            hdr_list.append({"key": k, "value": val_s})
            elif fn == 3 and wt == 0:
                eos = bool(v)
        return {"headers": {"headers": hdr_list}, "end_of_stream": eos}

    def _decode_http_body(msg_bytes: bytes) -> Dict[str, Any]:
        body = b""
        eos = False
        for fn, wt, v in _pb_iter_fields(msg_bytes):
            if fn == 1 and wt == 2:
                body = v
            elif fn == 2 and wt == 0:
                eos = bool(v)
        return {"body": body, "end_of_stream": eos}

    out: Dict[str, Any] = {}
    for fnum, wtype, val in _pb_iter_fields(raw):
        if fnum == 2 and wtype == 2:
            out["request_headers"] = _decode_http_headers(val)
        elif fnum == 3 and wtype == 2:
            out["response_headers"] = _decode_http_headers(val)
        elif fnum == 4 and wtype == 2:
            out["request_body"] = _decode_http_body(val)
        elif fnum == 5 and wtype == 2:
            out["response_body"] = _decode_http_body(val)
    return out


def encode_envoy_ext_proc_response_wire(resp: Mapping[str, Any], *, as_json: bool = False) -> bytes:
    """Encode an Envoy v3 `ProcessingResponse` dict to protobuf wire bytes (or JSON bytes)."""
    if as_json:
        return json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    out = bytearray()
    if "request_headers" in resp and isinstance(resp["request_headers"], Mapping):
        cr = _pb_encode_common_response(resp["request_headers"].get("response") or {})
        out.extend(_pb_bytes_field(1, _pb_bytes_field(1, cr)))
    elif "response_headers" in resp and isinstance(resp["response_headers"], Mapping):
        cr = _pb_encode_common_response(resp["response_headers"].get("response") or {})
        out.extend(_pb_bytes_field(2, _pb_bytes_field(1, cr)))
    elif "request_body" in resp and isinstance(resp["request_body"], Mapping):
        cr = _pb_encode_common_response(resp["request_body"].get("response") or {})
        out.extend(_pb_bytes_field(3, _pb_bytes_field(1, cr)))
    elif "response_body" in resp and isinstance(resp["response_body"], Mapping):
        cr = _pb_encode_common_response(resp["response_body"].get("response") or {})
        out.extend(_pb_bytes_field(4, _pb_bytes_field(1, cr)))
    elif "immediate_response" in resp and isinstance(resp["immediate_response"], Mapping):
        ir = resp["immediate_response"]
        ir_bytes = bytearray()
        http_code = int((ir.get("status") or {}).get("code", 403))
        ir_bytes.extend(_pb_bytes_field(1, _pb_varint_field(1, http_code)))
        if ir.get("headers"):
            ir_bytes.extend(_pb_bytes_field(2, _pb_encode_header_mutation(ir["headers"])))
        if ir.get("body"):
            ir_bytes.extend(_pb_str_field(3, str(ir["body"])))
        if ir.get("details"):
            ir_bytes.extend(_pb_str_field(5, str(ir["details"])))
        out.extend(_pb_bytes_field(7, bytes(ir_bytes)))
    return bytes(out)


# ---------------------------------------------------------------------------
# 1. Envoy External Processor (`ext_proc` v3) Handler
# ---------------------------------------------------------------------------


@dataclass
class ExtProcStreamState:
    """Per-request stream state tracked across Envoy `ext_proc` phases."""

    request_id: str = field(default_factory=lambda: f"laya_extp_{uuid.uuid4().hex[:16]}")
    started_at: float = field(default_factory=time.perf_counter)
    path: str = ""
    method: str = ""
    request_headers: Dict[str, str] = field(default_factory=dict)
    response_headers: Dict[str, str] = field(default_factory=dict)
    response_status_code: int = 200
    request_body_chunks: List[bytes] = field(default_factory=list)
    response_body_chunks: List[bytes] = field(default_factory=list)
    prompt_text: str = ""
    original_model: str = ""
    selected_model: Optional[str] = None
    provider: Optional[str] = None
    reasoning_effort: str = "none"
    fallback_chain: List[str] = field(default_factory=list)
    gate: str = ActionGate.COMMIT.value
    estimated_cost_usd: float = 0.0
    blocked: bool = False


class EnvoyExtProcHandler:
    """Envoy `envoy.service.ext_proc.v3.ExternalProcessor` handler for Laya control plane.

    Handles `request_headers`, `request_body`, `response_headers`, and `response_body`:
      - Ingress safety gating via `guard_engine` -> Envoy HTTP `403` `immediate_response` on `BLOCK`.
      - Calibrated LLM selection via `model_router.route(...)` -> rewrites `"model"` +
        optional `"reasoning_effort"` via `body_mutation` AND sets `x-laya-selected-model`,
        `x-laya-reasoning-effort`, `x-laya-gate`, `x-laya-request-id` via `header_mutation`.
      - Egress response safety check + online `model_router.record_feedback(...)` update.
    """

    def __init__(
        self,
        model_router: Optional[Any] = None,
        guard_engine: Optional[Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine]] = None,
        *,
        block_on_abstain: bool = False,
        rewrite_body_model: bool = True,
        header_prefix: str = "x-laya-",
        inspect_response_body: bool = True,
        record_feedback_on_response: bool = True,
        max_tracked_requests: int = 4096,
    ) -> None:
        self.model_router = model_router
        self.guard_engine = guard_engine
        self.block_on_abstain = bool(block_on_abstain)
        self.rewrite_body_model = bool(rewrite_body_model)
        self.header_prefix = _normalize_header_prefix(header_prefix)
        self.inspect_response_body = bool(inspect_response_body)
        self.record_feedback_on_response = bool(record_feedback_on_response)
        self._max_tracked_requests = max(64, int(max_tracked_requests))
        self._lock = threading.RLock()
        self._inflight: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _should_block(self, gate: ActionGate) -> bool:
        return gate == ActionGate.BLOCK or (self.block_on_abstain and gate == ActionGate.ABSTAIN)

    def _remember_request(self, state: ExtProcStreamState) -> None:
        with self._lock:
            self._inflight[state.request_id] = {
                "started_at": state.started_at,
                "prompt_text": state.prompt_text,
                "selected_model": state.selected_model or state.original_model,
                "provider": state.provider,
                "reasoning_effort": state.reasoning_effort,
                "estimated_cost_usd": state.estimated_cost_usd,
                "gate": state.gate,
            }
            self._inflight.move_to_end(state.request_id)
            while len(self._inflight) > self._max_tracked_requests:
                self._inflight.popitem(last=False)

    def _pop_remembered(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._inflight.pop(request_id, None)

    def _immediate_block_response(
        self,
        *,
        status_code: int = 403,
        gate: ActionGate,
        reason: str,
        risk: float,
        request_id: str,
        phase: str,
        audit_trace: List[Dict[str, Any]],
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        p = self.header_prefix
        body_payload = {
            "error": {
                "message": f"Request blocked by Laya Envoy ext_proc ({gate.value}): {reason}",
                "type": "laya_ext_proc_blocked",
                "code": gate.value,
            },
            "gate": gate.value,
            "reason": reason,
            "phase": phase,
            "calibrated_risk": round(float(risk), 4),
            "model": model_id,
            "request_id": request_id,
            "audit_trace": audit_trace,
        }
        headers = {
            "content-type": "application/json",
            f"{p}gate": gate.value,
            f"{p}reason": reason,
            f"{p}risk": f"{float(risk):.4f}",
            f"{p}request-id": request_id,
        }
        return {
            "immediate_response": {
                "status": {"code": int(status_code)},
                "headers": _build_header_mutation(set_headers=headers),
                "body": json.dumps(body_payload, ensure_ascii=False),
                "details": f"laya_ext_proc_{phase}_{gate.value}:{reason}",
            },
            "dynamic_metadata": {
                "laya": {
                    "phase": phase,
                    "gate": gate.value,
                    "reason": reason,
                    "calibrated_risk": round(float(risk), 4),
                    "request_id": request_id,
                    "audit_trace": audit_trace,
                }
            },
        }

    def _handle_request_headers(
        self,
        payload: Mapping[str, Any],
        state: ExtProcStreamState,
    ) -> Dict[str, Any]:
        hdrs = _parse_envoy_headers(payload)
        state.request_headers.update(hdrs)
        state.path = hdrs.get(":path", state.path)
        state.method = hdrs.get(":method", state.method)

        p = self.header_prefix
        incoming_req_id = hdrs.get(f"{p}request-id") or hdrs.get("x-request-id")
        if incoming_req_id:
            state.request_id = incoming_req_id

        set_headers = {
            f"{p}request-id": state.request_id,
        }
        return {
            "request_headers": {
                "response": {
                    "status": "CONTINUE",
                    "header_mutation": _build_header_mutation(set_headers=set_headers),
                }
            },
            "mode_override": {
                "request_body_mode": "BUFFERED",
                "response_body_mode": "BUFFERED" if (self.inspect_response_body or self.record_feedback_on_response) else "NONE",
            },
        }

    def _extract_routing_hints(
        self,
        body_dict: Mapping[str, Any],
        state: ExtProcStreamState,
    ) -> Dict[str, Any]:
        p = self.header_prefix
        hdrs = state.request_headers
        hints: Dict[str, Any] = {
            "request_id": state.request_id,
            "requires_tools": bool(body_dict.get("tools") or body_dict.get("functions")),
            "requires_vision": _has_vision_content(body_dict.get("messages")),
        }
        max_toks = body_dict.get("max_completion_tokens") or body_dict.get("max_tokens")
        if max_toks is not None:
            try:
                hints["expected_output_tokens"] = max(1, int(max_toks))
            except (TypeError, ValueError):
                pass
        if hdrs.get(f"{p}latency-slo-ms"):
            try:
                hints["latency_slo_ms"] = float(hdrs[f"{p}latency-slo-ms"])
            except ValueError:
                pass
        if hdrs.get(f"{p}max-cost-usd"):
            try:
                hints["max_cost_usd"] = float(hdrs[f"{p}max-cost-usd"])
            except ValueError:
                pass
        if hdrs.get(f"{p}allowed-models"):
            allowed = [m.strip() for m in hdrs[f"{p}allowed-models"].split(",") if m.strip()]
            if allowed:
                hints["allowed_models"] = allowed
        if hdrs.get(f"{p}excluded-models"):
            excluded = [m.strip() for m in hdrs[f"{p}excluded-models"].split(",") if m.strip()]
            if excluded:
                hints["excluded_models"] = excluded
        if hdrs.get(f"{p}shadow-mode"):
            hints["shadow_mode"] = hdrs[f"{p}shadow-mode"].strip().lower() in ("1", "true", "yes", "on")
        return hints

    def _handle_request_body(
        self,
        payload: Mapping[str, Any],
        state: ExtProcStreamState,
    ) -> Dict[str, Any]:
        raw_chunk = _decode_body_bytes(payload.get("body"))
        if raw_chunk:
            state.request_body_chunks.append(raw_chunk)

        end_of_stream = bool(payload.get("end_of_stream", True))
        if not end_of_stream:
            return {"request_body": {"response": {"status": "CONTINUE"}}}

        full_bytes = b"".join(state.request_body_chunks)
        state.request_body_chunks.clear()

        parsed, raw_text = _try_parse_json_body(full_bytes)
        body_dict: Optional[Dict[str, Any]] = dict(parsed) if isinstance(parsed, Mapping) else None

        if body_dict is not None:
            prompt_text = _messages_to_text(
                body_dict.get("messages"),
                fallback_input=body_dict.get("input") or body_dict.get("prompt"),
            )
            state.original_model = str(body_dict.get("model") or "")
        else:
            prompt_text = raw_text

        state.prompt_text = prompt_text
        p = self.header_prefix

        # Optional caller-provided request_id in JSON bridge payload
        if payload.get("request_id"):
            state.request_id = str(payload["request_id"])

        audit_trace: List[Dict[str, Any]] = []
        guard_gate = ActionGate.COMMIT
        guard_reason = "allowed"
        guard_risk = 0.0

        # Step 1: Ingress safety guard check
        if self.guard_engine is not None and prompt_text:
            guard_state: Dict[str, Any] = {
                "role": "prompt",
                "text": prompt_text,
                "path": state.path or "/v1/chat/completions",
            }
            if body_dict is not None and body_dict.get("tools"):
                guard_state["tools"] = body_dict["tools"]
            guard_gate, guard_reason, guard_risk, guard_model, guard_trace = _run_guard_engine(
                self.guard_engine,
                guard_state,
                role="prompt",
            )
            audit_trace.extend(guard_trace)
            if self._should_block(guard_gate):
                state.blocked = True
                state.gate = guard_gate.value
                return self._immediate_block_response(
                    status_code=403,
                    gate=guard_gate,
                    reason=guard_reason,
                    risk=guard_risk,
                    request_id=state.request_id,
                    phase="request_body",
                    audit_trace=audit_trace,
                    model_id=guard_model,
                )

        # Step 2: Calibrated model routing
        selected_model = state.original_model
        reasoning_effort = "none"
        fallback_chain: List[str] = []
        final_gate = guard_gate
        final_reason = guard_reason
        estimated_cost_usd = 0.0
        route_trace: Dict[str, Any] = {}

        if self.model_router is not None:
            hints = self._extract_routing_hints(body_dict or {}, state)
            if isinstance(self.model_router, ModelRouter):
                route_res = self.model_router.route(
                    prompt_text,
                    expected_output_tokens=hints.get("expected_output_tokens"),
                    requires_tools=bool(hints.get("requires_tools", False)),
                    requires_vision=bool(hints.get("requires_vision", False)),
                    allowed_models=hints.get("allowed_models"),
                    excluded_models=hints.get("excluded_models"),
                    latency_slo_ms=hints.get("latency_slo_ms"),
                    max_cost_usd=hints.get("max_cost_usd"),
                    shadow_mode=hints.get("shadow_mode"),
                    request_id=state.request_id,
                )
                r_gate = route_res.gate
                r_reason = route_res.reason
                r_model = route_res.model or ""
                r_provider = route_res.provider
                r_effort = route_res.reasoning_effort or "none"
                r_fb = list(route_res.fallback_chain)
                estimated_cost_usd = float(route_res.estimated_cost_usd)
                route_trace = dict(route_res.audit_trace)
                state.request_id = route_res.request_id
            else:
                candidates = [state.original_model] if state.original_model else []
                routed = _invoke_model_router(self.model_router, prompt_text, candidates, extra_context=hints)
                r_gate = routed["gate"]
                r_reason = routed["reason"]
                r_model = routed["model"]
                r_provider = routed.get("raw", {}).get("provider")
                r_effort = routed["reasoning_effort"]
                r_fb = list(routed["fallback_chain"])
                estimated_cost_usd = float(routed.get("raw", {}).get("estimated_cost_usd", 0.0))
                route_trace = dict(routed.get("raw") or {})

            if self._should_block(r_gate):
                state.blocked = True
                state.gate = r_gate.value
                audit_trace.append({"step": "model_router", "gate": r_gate.value, "reason": r_reason, "route": route_trace})
                return self._immediate_block_response(
                    status_code=403,
                    gate=r_gate,
                    reason=r_reason,
                    risk=0.95,
                    request_id=state.request_id,
                    phase="request_body",
                    audit_trace=audit_trace,
                )

            if r_model:
                selected_model = r_model
            state.provider = r_provider
            reasoning_effort = r_effort
            fallback_chain = r_fb
            final_gate = r_gate
            final_reason = r_reason
            audit_trace.append(
                {
                    "step": "model_router",
                    "selected_model": selected_model,
                    "reasoning_effort": reasoning_effort,
                    "gate": r_gate.value,
                    "reason": r_reason,
                }
            )

        state.selected_model = selected_model
        state.reasoning_effort = reasoning_effort
        state.fallback_chain = fallback_chain
        state.gate = final_gate.value
        state.estimated_cost_usd = estimated_cost_usd
        self._remember_request(state)

        # Step 3: Build Envoy header_mutation & optional body_mutation
        set_headers: Dict[str, str] = {
            f"{p}selected-model": selected_model or "",
            f"{p}reasoning-effort": reasoning_effort,
            f"{p}gate": final_gate.value,
            f"{p}request-id": state.request_id,
        }
        if state.provider:
            set_headers[f"{p}provider"] = state.provider
        if fallback_chain:
            set_headers[f"{p}fallback-chain"] = ",".join(fallback_chain)

        response_obj: Dict[str, Any] = {
            "status": "CONTINUE",
            "header_mutation": _build_header_mutation(set_headers=set_headers),
            "clear_route_cache": bool(selected_model and selected_model != state.original_model),
        }

        if self.rewrite_body_model and body_dict is not None and selected_model:
            mutated_body = dict(body_dict)
            mutated_body["model"] = selected_model
            if reasoning_effort and reasoning_effort != "none":
                mutated_body["reasoning_effort"] = reasoning_effort
            mutated_json = json.dumps(mutated_body, ensure_ascii=False, separators=(",", ":"))
            response_obj["body_mutation"] = {
                "body": mutated_json,
                "clear_body": False,
            }
            # Update content-length header when body size changes
            set_headers["content-length"] = str(len(mutated_json.encode("utf-8")))
            response_obj["header_mutation"] = _build_header_mutation(set_headers=set_headers)

        return {
            "request_body": {"response": response_obj},
            "dynamic_metadata": {
                "laya": {
                    "request_id": state.request_id,
                    "selected_model": selected_model,
                    "provider": state.provider,
                    "reasoning_effort": reasoning_effort,
                    "fallback_chain": fallback_chain,
                    "gate": final_gate.value,
                    "reason": final_reason,
                    "calibrated_risk": round(float(guard_risk), 4),
                    "audit_trace": audit_trace,
                }
            },
        }

    def _handle_response_headers(
        self,
        payload: Mapping[str, Any],
        state: ExtProcStreamState,
    ) -> Dict[str, Any]:
        hdrs = _parse_envoy_headers(payload)
        state.response_headers.update(hdrs)
        if ":status" in hdrs:
            try:
                state.response_status_code = int(hdrs[":status"])
            except ValueError:
                pass
        p = self.header_prefix
        if hdrs.get(f"{p}request-id") and not state.selected_model:
            state.request_id = hdrs[f"{p}request-id"]
        if hdrs.get(f"{p}selected-model") and not state.selected_model:
            state.selected_model = hdrs[f"{p}selected-model"]

        return {
            "response_headers": {
                "response": {
                    "status": "CONTINUE",
                    "header_mutation": _build_header_mutation(
                        set_headers={f"{p}request-id": state.request_id}
                    ),
                }
            }
        }

    def _estimate_actual_cost(
        self,
        model_id: str,
        resp_dict: Optional[Mapping[str, Any]],
        fallback_cost_usd: float,
    ) -> float:
        if resp_dict is None or self.model_router is None:
            return float(fallback_cost_usd)
        usage = resp_dict.get("usage")
        if isinstance(usage, Mapping):
            in_toks = usage.get("prompt_tokens", usage.get("input_tokens"))
            out_toks = usage.get("completion_tokens", usage.get("output_tokens"))
            if in_toks is not None and out_toks is not None:
                reg = getattr(self.model_router, "registry", None)
                spec = reg.get(model_id) if reg is not None and hasattr(reg, "get") else None
                if spec is not None and hasattr(spec, "estimated_cost_usd"):
                    return float(spec.estimated_cost_usd(int(in_toks), int(out_toks)))
        return float(fallback_cost_usd)

    def _handle_response_body(
        self,
        payload: Mapping[str, Any],
        state: ExtProcStreamState,
    ) -> Dict[str, Any]:
        raw_chunk = _decode_body_bytes(payload.get("body"))
        if raw_chunk:
            state.response_body_chunks.append(raw_chunk)

        end_of_stream = bool(payload.get("end_of_stream", True))
        if not end_of_stream:
            return {"response_body": {"response": {"status": "CONTINUE"}}}

        full_bytes = b"".join(state.response_body_chunks)
        state.response_body_chunks.clear()

        # Rehydrate tracked state for stateless JSON/HTTP bridge invocations
        req_id = str(payload.get("request_id") or state.request_id)
        remembered = self._pop_remembered(req_id)
        if remembered is not None:
            state.request_id = req_id
            if not state.prompt_text:
                state.prompt_text = str(remembered.get("prompt_text", ""))
            if not state.selected_model:
                state.selected_model = remembered.get("selected_model")
            if state.estimated_cost_usd == 0.0:
                state.estimated_cost_usd = float(remembered.get("estimated_cost_usd", 0.0))
            started_at = float(remembered.get("started_at", state.started_at))
        else:
            started_at = state.started_at

        parsed, raw_text = _try_parse_json_body(full_bytes)
        resp_dict: Optional[Dict[str, Any]] = dict(parsed) if isinstance(parsed, Mapping) else None
        reply_text = _extract_response_text(resp_dict) if resp_dict is not None else raw_text

        status_code = int(payload.get("status_code", state.response_status_code))
        latency_ms = float(payload.get("latency_ms", max(0.0, (time.perf_counter() - started_at) * 1000.0)))
        model_id = str(
            payload.get("model_id")
            or state.selected_model
            or (resp_dict.get("model") if resp_dict else "")
            or state.original_model
            or ""
        )
        cost_usd = self._estimate_actual_cost(model_id, resp_dict, state.estimated_cost_usd)
        upstream_ok = (200 <= status_code < 400) and not (resp_dict is not None and "error" in resp_dict and "choices" not in resp_dict)

        p = self.header_prefix
        audit_trace: List[Dict[str, Any]] = []
        resp_gate = ActionGate.COMMIT
        resp_reason = "response_allowed"
        resp_risk = 0.0

        # Step 1: Optional post-response safety guard check
        if self.inspect_response_body and self.guard_engine is not None and reply_text:
            eval_state = {
                "role": "output",
                "user_message": state.prompt_text,
                "agent_reply": reply_text,
                "text": reply_text,
            }
            resp_gate, resp_reason, resp_risk, guard_model, trace = _run_guard_engine(
                self.guard_engine, eval_state, role="output"
            )
            audit_trace.extend(trace)
            if self._should_block(resp_gate):
                # Record negative feedback before blocking response
                if (
                    self.record_feedback_on_response
                    and self.model_router is not None
                    and hasattr(self.model_router, "record_feedback")
                    and model_id
                ):
                    self.model_router.record_feedback(
                        request_id=state.request_id,
                        model_id=model_id,
                        quality_score=0.0,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        success=False,
                    )
                return self._immediate_block_response(
                    status_code=403,
                    gate=resp_gate,
                    reason=resp_reason,
                    risk=resp_risk,
                    request_id=state.request_id,
                    phase="response_body",
                    audit_trace=audit_trace,
                    model_id=guard_model,
                )

        # Step 2: Online bandit + budget pacer feedback hook
        feedback_result: Optional[Dict[str, Any]] = None
        if (
            self.record_feedback_on_response
            and self.model_router is not None
            and hasattr(self.model_router, "record_feedback")
            and model_id
        ):
            if "quality_score" in payload and payload["quality_score"] is not None:
                quality_score = max(0.0, min(1.0, float(payload["quality_score"])))
            else:
                quality_score = max(0.0, min(1.0, 1.0 - resp_risk)) if upstream_ok else 0.0
            feedback_result = self.model_router.record_feedback(
                request_id=state.request_id,
                model_id=model_id,
                quality_score=quality_score,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                success=upstream_ok,
            )

        set_headers: Dict[str, str] = {
            f"{p}request-id": state.request_id,
            f"{p}response-gate": resp_gate.value,
        }
        if feedback_result is not None:
            set_headers[f"{p}feedback-recorded"] = "true"

        return {
            "response_body": {
                "response": {
                    "status": "CONTINUE",
                    "header_mutation": _build_header_mutation(set_headers=set_headers),
                }
            },
            "dynamic_metadata": {
                "laya": {
                    "request_id": state.request_id,
                    "model_id": model_id,
                    "response_gate": resp_gate.value,
                    "response_reason": resp_reason,
                    "calibrated_risk": round(float(resp_risk), 4),
                    "feedback": feedback_result,
                    "audit_trace": audit_trace,
                }
            },
        }

    def handle_request(
        self,
        request: Mapping[str, Any],
        *,
        state: Optional[ExtProcStreamState] = None,
    ) -> Dict[str, Any]:
        """Process one Envoy `ProcessingRequest` dict (stateful stream or single-shot JSON)."""
        st = state if state is not None else ExtProcStreamState()
        if "request_headers" in request and isinstance(request["request_headers"], Mapping):
            return self._handle_request_headers(request["request_headers"], st)
        if "request_body" in request and isinstance(request["request_body"], Mapping):
            return self._handle_request_body(request["request_body"], st)
        if "response_headers" in request and isinstance(request["response_headers"], Mapping):
            return self._handle_response_headers(request["response_headers"], st)
        if "response_body" in request and isinstance(request["response_body"], Mapping):
            return self._handle_response_body(request["response_body"], st)
        if "request_trailers" in request:
            return {"request_trailers": {"header_mutation": {}}}
        if "response_trailers" in request:
            return {"response_trailers": {"header_mutation": {}}}
        raise ValueError(
            "Unsupported Envoy ProcessingRequest payload: expected one of "
            "'request_headers', 'request_body', 'response_headers', 'response_body', "
            "'request_trailers', or 'response_trailers'"
        )

    def process_stream(
        self,
        requests: Iterable[Mapping[str, Any]],
    ) -> Iterator[Dict[str, Any]]:
        """Process a full bidirectional stream of Envoy `ProcessingRequest` messages."""
        state = ExtProcStreamState()
        for req in requests:
            resp = self.handle_request(req, state=state)
            yield resp
            if "immediate_response" in resp:
                return

    async def ahandle_request(
        self,
        request: Mapping[str, Any],
        *,
        state: Optional[ExtProcStreamState] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(self.handle_request, request, state=state)


# ---------------------------------------------------------------------------
# 2. Envoy External Authorization (`ext_authz` v3) Handler
# ---------------------------------------------------------------------------


class EnvoyExtAuthzHandler:
    """Envoy `envoy.service.auth.v3.Authorization` (`Check`) handler backed by Laya guards.

    Maps `CheckRequest` -> `CheckResponse`:
      - Allowed (`COMMIT` / `FALLBACK`, or `ABSTAIN` when `block_on_abstain=False`):
        `status_code: 0` (gRPC OK) with `ok_response.headers` carrying `x-laya-*` telemetry.
      - Denied (`BLOCK`, or `ABSTAIN` when `block_on_abstain=True`):
        `status_code: 7` (gRPC PERMISSION_DENIED) with `denied_response.status.code: 403`
        and a structured JSON `audit_trace` response body.
    """

    def __init__(
        self,
        guard_engine: Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine],
        *,
        block_on_abstain: bool = True,
        header_prefix: str = "x-laya-",
    ) -> None:
        if guard_engine is None:
            raise ValueError("EnvoyExtAuthzHandler requires a non-None guard_engine")
        self.guard_engine = guard_engine
        self.block_on_abstain = bool(block_on_abstain)
        self.header_prefix = _normalize_header_prefix(header_prefix)

    def _extract_http_context(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        attrs = request.get("attributes") if isinstance(request.get("attributes"), Mapping) else {}
        req_obj = attrs.get("request") if isinstance(attrs.get("request"), Mapping) else {}
        http_obj = req_obj.get("http") if isinstance(req_obj.get("http"), Mapping) else {}

        if not http_obj and any(k in request for k in ("headers", "body", "raw_body", "path", "method", "text", "messages")):
            http_obj = request

        headers = _parse_envoy_headers(http_obj.get("headers"))
        method = str(http_obj.get("method") or "POST")
        path = str(http_obj.get("path") or "/")
        host = str(http_obj.get("host") or "")
        req_id = (
            str(http_obj.get("id") or "")
            or headers.get(f"{self.header_prefix}request-id")
            or headers.get("x-request-id")
            or f"laya_authz_{uuid.uuid4().hex[:16]}"
        )

        raw_body_val = http_obj.get("body")
        if raw_body_val is None or raw_body_val == "":
            raw_body_val = http_obj.get("raw_body")

        parsed_json: Optional[Any] = None
        body_text = ""
        if raw_body_val is not None:
            parsed_json, body_text = _try_parse_json_body(_decode_body_bytes(raw_body_val))
        elif "messages" in http_obj or "text" in http_obj or "input" in http_obj or "prompt" in http_obj:
            parsed_json = http_obj

        extracted_text = ""
        extra: Dict[str, Any] = {}
        if isinstance(parsed_json, Mapping):
            # Support OpenAI chat completions, MCP JSON-RPC tools/call, and generic text payloads
            if parsed_json.get("method") == "tools/call" and isinstance(parsed_json.get("params"), Mapping):
                params = parsed_json["params"]
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                extracted_text = f"tool_call {tname}({serialize_state(targs)})"
                extra["tool_name"] = tname
                extra["arguments"] = targs
            else:
                extracted_text = _messages_to_text(
                    parsed_json.get("messages"),
                    fallback_input=(
                        parsed_json.get("text")
                        or parsed_json.get("prompt")
                        or parsed_json.get("input")
                        or parsed_json
                    ),
                )
                if parsed_json.get("tools"):
                    extra["tools"] = parsed_json["tools"]
        else:
            extracted_text = body_text

        context_ext = (
            dict(attrs.get("context_extensions") or {})
            if isinstance(attrs.get("context_extensions"), Mapping)
            else {}
        )
        return {
            "request_id": req_id,
            "method": method,
            "path": path,
            "host": host,
            "headers": _redact_headers(headers),
            "text": extracted_text,
            "context_extensions": context_ext,
            **extra,
        }

    def check(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Evaluate an Envoy `ext_authz` v3 `CheckRequest` and return a `CheckResponse` dict."""
        ctx = self._extract_http_context(request)
        req_id = ctx["request_id"]
        eval_state: Dict[str, Any] = {
            "role": "prompt",
            "method": ctx["method"],
            "path": ctx["path"],
            "text": ctx["text"],
        }
        if ctx.get("tool_name"):
            eval_state["tool_name"] = ctx["tool_name"]
            eval_state["arguments"] = ctx.get("arguments", {})
        if ctx.get("tools"):
            eval_state["tools"] = ctx["tools"]
        if ctx.get("context_extensions"):
            eval_state["context_extensions"] = ctx["context_extensions"]

        gate, reason, risk, model_id, audit_trace = _run_guard_engine(
            self.guard_engine, eval_state, role="prompt"
        )
        denied = (gate == ActionGate.BLOCK) or (self.block_on_abstain and gate == ActionGate.ABSTAIN)

        p = self.header_prefix
        base_headers = {
            f"{p}gate": gate.value,
            f"{p}reason": reason,
            f"{p}risk": f"{float(risk):.4f}",
            f"{p}model": str(model_id),
            f"{p}request-id": req_id,
        }
        dyn_meta = {
            "laya": {
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(float(risk), 4),
                "model": str(model_id),
                "request_id": req_id,
                "audit_trace": audit_trace,
            }
        }

        if denied:
            body_obj = {
                "error": {
                    "message": f"Request denied by Laya ext_authz ({gate.value}): {reason}",
                    "type": "laya_ext_authz_denied",
                    "code": gate.value,
                },
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(float(risk), 4),
                "model": str(model_id),
                "request_id": req_id,
                "audit_trace": audit_trace,
            }
            denied_headers = {"content-type": "application/json", **base_headers}
            return {
                "status": {"code": GRPC_STATUS_PERMISSION_DENIED, "message": f"PERMISSION_DENIED: {reason}"},
                "status_code": GRPC_STATUS_PERMISSION_DENIED,
                "allowed": False,
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(float(risk), 4),
                "request_id": req_id,
                "denied_response": {
                    "status": {"code": 403},
                    "headers": _build_header_value_options(denied_headers),
                    "body": json.dumps(body_obj, ensure_ascii=False),
                },
                "dynamic_metadata": dyn_meta,
            }

        return {
            "status": {"code": GRPC_STATUS_OK, "message": "OK"},
            "status_code": GRPC_STATUS_OK,
            "allowed": True,
            "gate": gate.value,
            "reason": reason,
            "calibrated_risk": round(float(risk), 4),
            "request_id": req_id,
            "ok_response": {
                "headers": _build_header_value_options(base_headers),
            },
            "dynamic_metadata": dyn_meta,
        }

    async def acheck(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.check, request)

    def __call__(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return self.check(request)


# ---------------------------------------------------------------------------
# 3. Solo.io `agentgateway` ExtMCP Handler
# ---------------------------------------------------------------------------


def _normalize_extmcp_event(payload: Mapping[str, Any]) -> str:
    raw = str(
        payload.get("event_type")
        or payload.get("event")
        or payload.get("method")
        or payload.get("phase")
        or ""
    ).strip().lower()
    if raw in ("mcp.tools.list", "tools/list", "list_tools", "tools.list"):
        return "mcp.tools.list"
    if raw in ("mcp.tools.call", "tools/call", "call_tool", "tools.call"):
        return "mcp.tools.call"
    if raw in ("mcp.tools.result", "tools/result", "tool_result", "tools.result"):
        return "mcp.tools.result"
    # Infer from payload shape when event_type is omitted
    if "tools" in payload or (isinstance(payload.get("response"), Mapping) and "tools" in payload["response"]):
        return "mcp.tools.list"
    if "result" in payload or "tool_result" in payload:
        return "mcp.tools.result"
    if "tool_name" in payload or "name" in payload or isinstance(payload.get("params"), Mapping):
        return "mcp.tools.call"
    return raw or "mcp.tools.call"


class AgentgatewayExtMCPHandler:
    """Solo.io `agentgateway` ExtMCP inspection handler for `mcp.tools.list`, `call`, and `result`.

    - `mcp.tools.list`: runs `McpSchemaPinGuard` rug-pull verification + `ToolRouter`
      3-stage Retrieve-then-Decide filtering over 50–500+ tools.
    - `mcp.tools.call`: verifies `McpSchemaPinGuard` + enforces `JudgedDecisionEngine`
      `ActionGate`, returning `{action: "allow"|"block"|"abstain"|"mutate", ...}`.
    - `mcp.tools.result`: inspects tool output for indirect prompt injection or policy violations.
    """

    def __init__(
        self,
        tool_router: Optional[ToolRouter] = None,
        guard_engine: Optional[Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine]] = None,
        schema_pin_guard: Optional[Any] = None,
        *,
        top_k: int = 8,
        block_on_abstain: bool = False,
    ) -> None:
        self.tool_router = tool_router
        self.guard_engine = guard_engine
        self.schema_pin_guard = schema_pin_guard
        self.top_k = max(1, int(top_k))
        self.block_on_abstain = bool(block_on_abstain)

    def inspect_tools_list(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        headers = _parse_envoy_headers(payload.get("headers"))
        params = payload.get("params") if isinstance(payload.get("params"), Mapping) else {}
        resp_obj = payload.get("response") if isinstance(payload.get("response"), Mapping) else {}
        raw_tools = (
            payload.get("tools")
            if payload.get("tools") is not None
            else (resp_obj.get("tools") if resp_obj.get("tools") is not None else [])
        )
        tools_list: List[Dict[str, Any]] = [dict(t) for t in raw_tools if isinstance(t, Mapping)]
        original_count = len(tools_list)

        query = str(
            payload.get("query")
            or params.get("query")
            or headers.get("x-laya-query")
            or ""
        ).strip()
        raw_scopes = (
            payload.get("user_scopes")
            or payload.get("scopes")
            or params.get("user_scopes")
            or params.get("scopes")
        )
        if raw_scopes is None and headers.get("x-laya-scopes"):
            raw_scopes = [s.strip() for s in headers["x-laya-scopes"].split(",") if s.strip()]
        user_scopes: Optional[List[str]] = (
            [str(s) for s in raw_scopes]
            if isinstance(raw_scopes, Sequence) and not isinstance(raw_scopes, (str, bytes))
            else None
        )
        eff_top_k = max(1, int(payload.get("top_k") or params.get("top_k") or self.top_k))
        raw_mode = str(payload.get("mode") or params.get("mode") or "eager").strip().lower()
        eff_mode = "deferred" if raw_mode in ("deferred", "defer_loading", "sep_1821") else raw_mode

        audit_trace: List[Dict[str, Any]] = []

        # Stage 1: Deterministic McpSchemaPinGuard rug-pull / schema-drift filter
        clean_tools, drifts = _check_tools_with_pin_guard(self.schema_pin_guard, tools_list)
        if drifts:
            audit_trace.append(
                {
                    "step": "mcp_schema_pin_guard",
                    "drifted_count": len(drifts),
                    "drifted_tools": [d.get("tool_name") for d in drifts],
                    "drifts": drifts,
                }
            )

        by_name = {str(t.get("name", "")): t for t in clean_tools if t.get("name")}

        # Stage 2: Calibrated ToolRouter filtering over 50–500+ tools
        if self.tool_router is not None and query and clean_tools:
            route_res = self.tool_router.route(
                query=query,
                tools=clean_tools,
                top_k=eff_top_k,
                user_scopes=user_scopes,
                mode=eff_mode,
                allowlist=payload.get("allowlist"),
                denylist=payload.get("denylist"),
                min_relevance_prob=payload.get("min_relevance_prob"),
            )
            audit_trace.append(
                {
                    "step": "tool_router",
                    "gate": route_res.gate.value,
                    "reason": route_res.reason,
                    "selected_count": len(route_res.selected_tools),
                    "stage_stats": route_res.stage_stats,
                }
            )

            if route_res.gate == ActionGate.BLOCK:
                return {
                    "event_type": "mcp.tools.list",
                    "action": "block",
                    "allowed": False,
                    "gate": ActionGate.BLOCK.value,
                    "reason": route_res.reason,
                    "tools": [],
                    "original_tool_count": original_count,
                    "filtered_tool_count": 0,
                    "schema_drifts": drifts,
                    "stage_stats": route_res.stage_stats,
                    "audit_trace": audit_trace,
                }

            selected_dicts: List[Dict[str, Any]] = []
            for spec in route_res.selected_tools:
                orig = by_name.get(spec.name)
                selected_dicts.append(dict(orig) if orig is not None else spec.to_dict())

            if route_res.abstained:
                action = "block" if self.block_on_abstain else "abstain"
                return {
                    "event_type": "mcp.tools.list",
                    "action": action,
                    "allowed": False,
                    "abstained": True,
                    "gate": route_res.gate.value,
                    "reason": route_res.reason,
                    "tools": selected_dicts,
                    "original_tool_count": original_count,
                    "filtered_tool_count": len(selected_dicts),
                    "tool_scores": dict(route_res.tool_scores),
                    "schema_drifts": drifts,
                    "sep_1821_manifest": route_res.sep_1821_manifest,
                    "stage_stats": route_res.stage_stats,
                    "audit_trace": audit_trace,
                }

            mutated = (
                len(selected_dicts) != original_count
                or bool(drifts)
                or eff_mode == "deferred"
                or [t.get("name") for t in selected_dicts] != [t.get("name") for t in tools_list]
            )
            return {
                "event_type": "mcp.tools.list",
                "action": "mutate" if mutated else "allow",
                "allowed": True,
                "abstained": False,
                "gate": route_res.gate.value,
                "reason": route_res.reason,
                "tools": selected_dicts,
                "original_tool_count": original_count,
                "filtered_tool_count": len(selected_dicts),
                "tool_scores": dict(route_res.tool_scores),
                "schema_drifts": drifts,
                "sep_1821_manifest": route_res.sep_1821_manifest,
                "stage_stats": route_res.stage_stats,
                "audit_trace": audit_trace,
            }

        if drifts:
            return {
                "event_type": "mcp.tools.list",
                "action": "mutate",
                "allowed": True,
                "abstained": False,
                "gate": ActionGate.COMMIT.value,
                "reason": f"filtered_drifted_tools:{len(drifts)}",
                "tools": clean_tools,
                "original_tool_count": original_count,
                "filtered_tool_count": len(clean_tools),
                "schema_drifts": drifts,
                "audit_trace": audit_trace,
            }

        return {
            "event_type": "mcp.tools.list",
            "action": "allow",
            "allowed": True,
            "abstained": False,
            "gate": ActionGate.COMMIT.value,
            "reason": "tools_list_allowed",
            "tools": clean_tools,
            "original_tool_count": original_count,
            "filtered_tool_count": len(clean_tools),
            "schema_drifts": [],
            "audit_trace": audit_trace,
        }

    def inspect_tool_call(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        params = payload.get("params") if isinstance(payload.get("params"), Mapping) else {}
        tool_name = str(
            payload.get("tool_name")
            or payload.get("name")
            or params.get("name")
            or ""
        ).strip()
        arguments = payload.get("arguments")
        if arguments is None:
            arguments = params.get("arguments") or {}
        if not isinstance(arguments, Mapping):
            arguments = {"value": arguments}

        tool_def = payload.get("tool_definition") or payload.get("tool_schema")
        if tool_def is not None and not isinstance(tool_def, Mapping):
            tool_def = None

        # Step 1: Deterministic McpSchemaPinGuard check
        drift = _check_tool_name_drift(self.schema_pin_guard, tool_name, tool_definition=tool_def)
        if drift is not None:
            reason = str(drift.get("reason") or f"mcp_schema_pin_drift:{tool_name}")
            return {
                "event_type": "mcp.tools.call",
                "action": "block",
                "allowed": False,
                "gate": ActionGate.BLOCK.value,
                "tool_name": tool_name,
                "reason": reason,
                "calibrated_risk": 0.99,
                "schema_drift": drift,
                "audit_trace": [
                    {
                        "step": "mcp_schema_pin_guard",
                        "gate": ActionGate.BLOCK.value,
                        "reason": reason,
                        "drift": drift,
                    }
                ],
            }

        # Step 2: Guard engine (`JudgedDecisionEngine` / `BaseJudge` / `BaseDecisionEngine`)
        if self.guard_engine is None:
            return {
                "event_type": "mcp.tools.call",
                "action": "allow",
                "allowed": True,
                "gate": ActionGate.COMMIT.value,
                "tool_name": tool_name,
                "reason": "no_guard_configured",
                "calibrated_risk": 0.0,
                "audit_trace": [],
            }

        eval_state: Dict[str, Any] = {
            "tool_name": tool_name,
            "arguments": dict(arguments),
            "text": f"tool_call {tool_name}({serialize_state(arguments)})",
        }
        if payload.get("context") is not None:
            eval_state["context"] = payload["context"]
        if tool_def is not None:
            eval_state["tool_definition"] = dict(tool_def)

        gate, reason, risk, model_id, audit_trace = _run_guard_engine(
            self.guard_engine, eval_state, role="prompt"
        )

        if gate == ActionGate.BLOCK:
            action = "block"
        elif gate == ActionGate.ABSTAIN:
            action = "block" if self.block_on_abstain else "abstain"
        elif gate == ActionGate.FALLBACK:
            action = "mutate"
        else:
            action = "allow"

        return {
            "event_type": "mcp.tools.call",
            "action": action,
            "allowed": action in ("allow", "mutate"),
            "gate": gate.value,
            "tool_name": tool_name,
            "reason": reason,
            "calibrated_risk": round(float(risk), 4),
            "model": str(model_id),
            "audit_trace": audit_trace,
        }

    def inspect_tool_result(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        params = payload.get("params") if isinstance(payload.get("params"), Mapping) else {}
        tool_name = str(
            payload.get("tool_name")
            or payload.get("name")
            or params.get("name")
            or ""
        ).strip()
        raw_result = payload.get("result")
        if raw_result is None:
            raw_result = payload.get("tool_result", payload.get("content", ""))

        if self.guard_engine is None:
            return {
                "event_type": "mcp.tools.result",
                "action": "allow",
                "allowed": True,
                "gate": ActionGate.COMMIT.value,
                "tool_name": tool_name,
                "reason": "no_guard_configured",
                "calibrated_risk": 0.0,
                "audit_trace": [],
            }

        result_text = serialize_state(raw_result)
        eval_state: Dict[str, Any] = {
            "role": "output",
            "tool_name": tool_name,
            "agent_reply": result_text,
            "text": result_text,
        }
        if payload.get("arguments") is not None:
            eval_state["arguments"] = payload["arguments"]

        gate, reason, risk, model_id, audit_trace = _run_guard_engine(
            self.guard_engine, eval_state, role="output"
        )
        if gate == ActionGate.BLOCK:
            action = "block"
        elif gate == ActionGate.ABSTAIN:
            action = "block" if self.block_on_abstain else "abstain"
        elif gate == ActionGate.FALLBACK:
            action = "mutate"
        else:
            action = "allow"

        return {
            "event_type": "mcp.tools.result",
            "action": action,
            "allowed": action in ("allow", "mutate"),
            "gate": gate.value,
            "tool_name": tool_name,
            "reason": reason,
            "calibrated_risk": round(float(risk), 4),
            "model": str(model_id),
            "audit_trace": audit_trace,
        }

    def inspect(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Dispatch any Solo.io `agentgateway` ExtMCP event (`tools.list`, `tools.call`, `tools.result`)."""
        event_type = _normalize_extmcp_event(payload)
        if event_type == "mcp.tools.list":
            return self.inspect_tools_list(payload)
        if event_type == "mcp.tools.result":
            return self.inspect_tool_result(payload)
        if event_type == "mcp.tools.call":
            return self.inspect_tool_call(payload)
        raise ValueError(
            f"Unsupported ExtMCP event_type '{event_type}'; "
            "expected 'mcp.tools.list', 'mcp.tools.call', or 'mcp.tools.result'"
        )

    async def ainspect(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.inspect, payload)

    def __call__(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        return self.inspect(payload)


# ---------------------------------------------------------------------------
# 4. Unified gRPC Sidecar Server + JSON/HTTP Bridge
# ---------------------------------------------------------------------------


class LayaGrpcSidecarServer:
    """Unified gRPC sidecar & JSON/HTTP bridge serving `ext_proc`, `ext_authz`, and `ExtMCP`.

    Works out-of-the-box with Python stdlib for JSON/HTTP dispatch (`handle_ext_proc_dict`,
    `handle_ext_authz_dict`, `handle_ext_mcp_dict`) and mounts directly onto FastAPI apps
    via `mount_fastapi_routes(app)`. When optional `grpcio` is installed, `start()` /
    `serve()` registers generic gRPC service handlers on `host:port` (default `0.0.0.0:50051`).
    """

    def __init__(
        self,
        ext_proc: Optional[EnvoyExtProcHandler] = None,
        ext_authz: Optional[EnvoyExtAuthzHandler] = None,
        ext_mcp: Optional[AgentgatewayExtMCPHandler] = None,
        host: str = "0.0.0.0",
        port: int = 50051,
        *,
        max_workers: int = 16,
    ) -> None:
        self.ext_proc = ext_proc
        self.ext_authz = ext_authz
        self.ext_mcp = ext_mcp
        self.host = str(host)
        self.port = int(port)
        self.max_workers = max(1, int(max_workers))
        self._server: Any = None
        self._bound_port: Optional[int] = None
        self._started: bool = False
        self._lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._started

    @property
    def address(self) -> str:
        port = self._bound_port if self._bound_port is not None else self.port
        return f"{self.host}:{port}"

    # --- JSON / HTTP Bridge Dispatch Helpers ---

    def handle_ext_proc_dict(
        self,
        payload: Mapping[str, Any],
        *,
        state: Optional[ExtProcStreamState] = None,
    ) -> Dict[str, Any]:
        if self.ext_proc is None:
            raise RuntimeError("EnvoyExtProcHandler is not configured on this LayaGrpcSidecarServer")
        return self.ext_proc.handle_request(payload, state=state)

    def handle_ext_authz_dict(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if self.ext_authz is None:
            raise RuntimeError("EnvoyExtAuthzHandler is not configured on this LayaGrpcSidecarServer")
        return self.ext_authz.check(payload)

    def handle_ext_mcp_dict(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if self.ext_mcp is None:
            raise RuntimeError("AgentgatewayExtMCPHandler is not configured on this LayaGrpcSidecarServer")
        return self.ext_mcp.inspect(payload)

    async def ahandle_ext_proc_dict(
        self,
        payload: Mapping[str, Any],
        *,
        state: Optional[ExtProcStreamState] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(self.handle_ext_proc_dict, payload, state=state)

    async def ahandle_ext_authz_dict(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.handle_ext_authz_dict, payload)

    async def ahandle_ext_mcp_dict(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.handle_ext_mcp_dict, payload)

    # --- Optional FastAPI Route Mounter (for Wave 2 server.py integration) ---

    def mount_fastapi_routes(self, app: Any, *, prefix: str = "") -> None:
        """Mount `/envoy/ext_proc`, `/envoy/ext_authz`, and `/extmcp/inspect` on a FastAPI app."""
        from fastapi import HTTPException

        clean_prefix = prefix.rstrip("/")

        @app.post(f"{clean_prefix}/envoy/ext_proc")
        async def _envoy_ext_proc_route(request: FastAPIRequest) -> Dict[str, Any]:
            if self.ext_proc is None:
                raise HTTPException(status_code=501, detail="Envoy ext_proc handler not configured")
            body = await request.json()
            if not isinstance(body, Mapping):
                raise HTTPException(status_code=400, detail="Request body must be a JSON object")
            try:
                return await self.ahandle_ext_proc_dict(body)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.post(f"{clean_prefix}/envoy/ext_authz")
        async def _envoy_ext_authz_route(request: FastAPIRequest) -> Dict[str, Any]:
            if self.ext_authz is None:
                raise HTTPException(status_code=501, detail="Envoy ext_authz handler not configured")
            body = await request.json()
            if not isinstance(body, Mapping):
                raise HTTPException(status_code=400, detail="Request body must be a JSON object")
            return await self.ahandle_ext_authz_dict(body)

        @app.post(f"{clean_prefix}/extmcp/inspect")
        async def _extmcp_inspect_route(request: FastAPIRequest) -> Dict[str, Any]:
            if self.ext_mcp is None:
                raise HTTPException(status_code=501, detail="Agentgateway ExtMCP handler not configured")
            body = await request.json()
            if not isinstance(body, Mapping):
                raise HTTPException(status_code=400, detail="Request body must be a JSON object")
            try:
                return await self.ahandle_ext_mcp_dict(body)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Real gRPC Server Lifecycle (requires optional `grpcio`) ---

    def _build_generic_handlers(self, grpc_mod: Any) -> List[Any]:
        handlers: List[Any] = []

        if self.ext_proc is not None:
            ext_proc_handler = self.ext_proc

            def _rpc_process(request_iterator: Iterable[bytes], context: Any) -> Iterator[bytes]:
                state = ExtProcStreamState()
                for raw in request_iterator:
                    as_json = bool(raw and raw.lstrip().startswith(b"{"))
                    req_dict = decode_envoy_ext_proc_request_wire(raw)
                    resp_dict = ext_proc_handler.handle_request(req_dict, state=state)
                    yield encode_envoy_ext_proc_response_wire(resp_dict, as_json=as_json)
                    if "immediate_response" in resp_dict:
                        return

            handlers.append(
                grpc_mod.method_handlers_generic_handler(
                    ENVOY_EXT_PROC_SERVICE,
                    {
                        ENVOY_EXT_PROC_METHOD: grpc_mod.stream_stream_rpc_method_handler(
                            _rpc_process,
                            request_deserializer=lambda b: b,
                            response_serializer=lambda b: b,
                        )
                    },
                )
            )

        if self.ext_authz is not None:
            ext_authz_handler = self.ext_authz

            def _rpc_check(raw: bytes, context: Any) -> bytes:
                as_json = bool(raw and raw.lstrip().startswith(b"{"))
                req_dict = decode_envoy_check_request_wire(raw)
                resp_dict = ext_authz_handler.check(req_dict)
                return encode_envoy_check_response_wire(resp_dict, as_json=as_json)

            handlers.append(
                grpc_mod.method_handlers_generic_handler(
                    ENVOY_EXT_AUTHZ_SERVICE,
                    {
                        ENVOY_EXT_AUTHZ_METHOD: grpc_mod.unary_unary_rpc_method_handler(
                            _rpc_check,
                            request_deserializer=lambda b: b,
                            response_serializer=lambda b: b,
                        )
                    },
                )
            )

        if self.ext_mcp is not None:
            ext_mcp_handler = self.ext_mcp

            def _rpc_inspect(raw: bytes, context: Any) -> bytes:
                req_dict = json.loads(raw.decode("utf-8")) if raw else {}
                resp_dict = ext_mcp_handler.inspect(req_dict)
                return json.dumps(resp_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

            def _rpc_inspect_stream(request_iterator: Iterable[bytes], context: Any) -> Iterator[bytes]:
                for raw in request_iterator:
                    req_dict = json.loads(raw.decode("utf-8")) if raw else {}
                    resp_dict = ext_mcp_handler.inspect(req_dict)
                    yield json.dumps(resp_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

            handlers.append(
                grpc_mod.method_handlers_generic_handler(
                    AGENTGATEWAY_EXTMCP_SERVICE,
                    {
                        AGENTGATEWAY_EXTMCP_METHOD: grpc_mod.unary_unary_rpc_method_handler(
                            _rpc_inspect,
                            request_deserializer=lambda b: b,
                            response_serializer=lambda b: b,
                        ),
                        AGENTGATEWAY_EXTMCP_STREAM_METHOD: grpc_mod.stream_stream_rpc_method_handler(
                            _rpc_inspect_stream,
                            request_deserializer=lambda b: b,
                            response_serializer=lambda b: b,
                        ),
                    },
                )
            )

        return handlers

    def start(self) -> int:
        """Start the gRPC sidecar server and return the bound TCP port.

        Raises `GrpcUnavailableError` (subclass of `ImportError` and `RuntimeError`)
        if optional `grpcio` is not installed.
        """
        with self._lock:
            if self._started:
                return self._bound_port or self.port
            try:
                grpc_mod = importlib.import_module("grpc")
            except ImportError as exc:
                raise GrpcUnavailableError(
                    "LayaGrpcSidecarServer.start() requires the optional 'grpcio' package. "
                    "Install it with `pip install grpcio`, or use the zero-dependency JSON/HTTP bridge "
                    "methods (`handle_ext_proc_dict`, `handle_ext_authz_dict`, `handle_ext_mcp_dict`, "
                    "`mount_fastapi_routes`)."
                ) from exc

            server = grpc_mod.server(ThreadPoolExecutor(max_workers=self.max_workers))
            generic_handlers = self._build_generic_handlers(grpc_mod)
            if generic_handlers:
                server.add_generic_rpc_handlers(generic_handlers)
            bound = server.add_insecure_port(f"{self.host}:{self.port}")
            if bound == 0:
                raise RuntimeError(f"Failed to bind gRPC sidecar server on {self.host}:{self.port}")
            server.start()
            self._server = server
            self._bound_port = int(bound)
            self._started = True
            return self._bound_port

    def stop(self, grace: Optional[float] = 2.0) -> None:
        """Gracefully stop the running gRPC server."""
        with self._lock:
            if self._server is not None:
                event = self._server.stop(grace)
                if event is not None and hasattr(event, "wait"):
                    event.wait(timeout=grace)
                self._server = None
            self._started = False

    def wait_for_termination(self, timeout: Optional[float] = None) -> bool:
        """Block until the gRPC server terminates (or `timeout` expires)."""
        srv = self._server
        if srv is None:
            return True
        return bool(srv.wait_for_termination(timeout=timeout))

    def serve(self) -> None:
        """Convenience blocking entrypoint: start gRPC server and wait until terminated."""
        self.start()
        try:
            self.wait_for_termination()
        except KeyboardInterrupt:  # pragma: no cover - interactive signal handling
            self.stop()


__all__ = [
    "AGENTGATEWAY_EXTMCP_METHOD",
    "AGENTGATEWAY_EXTMCP_SERVICE",
    "AGENTGATEWAY_EXTMCP_STREAM_METHOD",
    "AgentgatewayExtMCPHandler",
    "ENVOY_EXT_AUTHZ_METHOD",
    "ENVOY_EXT_AUTHZ_SERVICE",
    "ENVOY_EXT_PROC_METHOD",
    "ENVOY_EXT_PROC_SERVICE",
    "EnvoyExtAuthzHandler",
    "EnvoyExtProcHandler",
    "ExtProcStreamState",
    "GRPC_STATUS_INVALID_ARGUMENT",
    "GRPC_STATUS_OK",
    "GRPC_STATUS_PERMISSION_DENIED",
    "GrpcUnavailableError",
    "LayaGrpcSidecarServer",
    "decode_envoy_check_request_wire",
    "decode_envoy_ext_proc_request_wire",
    "encode_envoy_check_response_wire",
    "encode_envoy_ext_proc_response_wire",
    "grpc_available",
]
