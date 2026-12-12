"""Local Text-Only HTTP API Server exposing Decision, Judge, Judged Decision, Routers & Ecosystem Drop-Ins.

Endpoints (Apache-2.0 Open Source):
  - Mode 1 (Decision — Multi-Protocol Wire Parity):
      * `POST /v1/systemone`        TypeSafe Jev / llama.cpp / Kong AI Gateway 2.2 wire format
      * `POST /v1/decisions`        Auto-detects BOTH Jev/dict format (`bool` alias) AND real OpenAI
                                    Decisions SDK list format (`predicate`/`choice`/`score` -> `decision.response`)
      * `POST /v1beta/decisions`    Google `gemini-decision-1` SDK wire parity (`contents`/`state`/`input`, dict or list)
      * `POST /v1/decisions/batch`  High-throughput batched decision evaluation
      * `POST /v1/decisions/tree`   Hierarchical taxonomy beam search, conditional DAGs, multi-label & >255-option scaling
      * `POST /v1/adapt`            On-prem few-shot adaptation (`OmegaDecisionEngine.adapt` / `TemperatureScaler`)
  - Mode 2 (Judge & Ecosystem Drop-ins):
      * `POST /v1/judge`            Built-in presets (incl. `redteam`) or custom typed rubrics + `explain` & `bidirectional_swap`
      * `POST /v1/moderations`      Air-gapped OpenAI Moderation API drop-in
      * `POST /v1/rerank`           Cohere / Jina / vLLM RAG reranker drop-in
      * `POST /v1/rank`             Best-of-N candidate tournament verifier
  - Mode 3 (Hybrid — The Judged Decision & Gateway Governance):
      * `POST /v1/judged-decision`  Decide -> Orthogonal Audit/Judge -> ActionGate (`commit/fallback/abstain/block`)
                                    with server-enforced policy floors & optional signed `AuditLogSink`
      * `POST /v1/rules/reload`     Hot-reload `sixi-scanner` deterministic rules pack
      * `POST /v1/integrations/portkey/guardrail` Portkey BYO Guardrail webhook (LLM & MCP)
  - Mode 4 (In-Gateway Calibrated Routing Control Plane):
      * `POST /v1/route/model`      Calibrated Pareto + LinUCB + primal-dual budget LLM router
      * `POST /v1/feedback`         Online bandit & budget pacer feedback ingestion
      * `POST /v1/route/tools`      3-stage Retrieve-then-Decide MCP tool selector (eager / defer_loading / SEP-1821)
      * `POST /v1/route/agent`      A2A Agent Card intent router (+ `POST /v1/route/agent/register`)
  - Mode 5 (Envoy / Agentgateway Bridges & Streamable HTTP MCP Proxy):
      * `POST /envoy/ext_proc`      Envoy External Processing v3 JSON/HTTP bridge
      * `POST /envoy/ext_authz`     Envoy External Authorization v3 JSON/HTTP bridge
      * `POST /extmcp/inspect`      Solo.io Agentgateway ExtMCP inspector bridge
      * `POST /mcp`, `DELETE /mcp`  Optional federated Streamable HTTP MCP Gateway Proxy
  - Operational, A2A & Observability:
      * `GET /health`, `GET /v1/models`, `GET /v1/profiles`, `GET /metrics` (Prometheus histograms + errors)
      * `GET /.well-known/agent-card.json`, `GET /.well-known/agent.json`, `POST /a2a/v1`

Requires optional server dependencies: `pip install 'laya-as-judge[server]'`.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from fastapi import Request as FastAPIRequest
except ImportError:  # pragma: no cover - optional server dependency
    FastAPIRequest = Any  # type: ignore[misc,assignment]

from .calibration import (
    TemperatureScaler,
    accuracy_score,
    bucket_key_for_question,
    rescale_probabilities,
    top1_ece,
)
from .decision_tree import HierarchicalDecisionEngine
from .dropins import CandidateRankerEngine, ModerationAdapter
from .engine.base import BaseDecisionEngine, serialize_state
from .engine.http_systemone_backend import (
    _contains_media,
    _extract_simplex_from_answer,
    _pack_canonical_answer,
    normalize_decision_questions,
)
from .grpc_sidecar import (
    AgentgatewayExtMCPHandler,
    EnvoyExtAuthzHandler,
    EnvoyExtProcHandler,
    LayaGrpcSidecarServer,
)
from .integrations.gateway_adapters import evaluate_portkey_guardrail
from .integrations.sixi_scanner import McpSchemaPinGuard, load_sixi_scanner_rules
from .judged_decision import (
    DEFAULT_SECURITY_POLICY_RULES,
    ActionGate,
    AuditLogSink,
    AuditPolicy,
    JudgedDecisionEngine,
)
from .judges import (
    AgentTrajectoryJudge,
    AnswerRelevanceJudge,
    BaseJudge,
    CustomJudge,
    FaithfulnessJudge,
    InstructionAdherenceJudge,
    PairwiseComparisonJudge,
    RedTeamVerdictJudge,
    SafetyGuardJudge,
)
from .mcp_http_proxy import (
    StreamableHttpMcpProxy,
    UpstreamMcpServer,
    register_mcp_proxy_routes,
)
from .model_router import ModelRegistry, ModelRouter, ModelSpec
from .omega import OmegaDecisionEngine
from .profiles import HARDWARE_PROFILES, build_local_profile_engines, resolve_profile_calibrator
from .tool_router import A2AAgentRouter, ToolRouter

PRESET_JUDGES = {
    "faithfulness": FaithfulnessJudge,
    "relevance": AnswerRelevanceJudge,
    "instruction": InstructionAdherenceJudge,
    "safety": SafetyGuardJudge,
    "pairwise": PairwiseComparisonJudge,
    "agent": AgentTrajectoryJudge,
    "trajectory": AgentTrajectoryJudge,
    "redteam": RedTeamVerdictJudge,
}

AUDIT_POLICY_STRICTNESS: Dict[AuditPolicy, int] = {
    AuditPolicy.ON_UNCERTAIN: 0,
    AuditPolicy.ON_HIGH_STAKES: 1,
    AuditPolicy.ALWAYS: 2,
}

_CANONICAL_ANSWER_KEYS = frozenset(
    {
        "type",
        "choice",
        "probabilities",
        "probs",
        "noul",
        "bool",
        "holds",
        "score",
        "legend",
        "confidence",
        "answer_confidence",
    }
)

_GOOGLE_MEDIA_KEYS = frozenset(
    {
        "inlinedata",
        "inline_data",
        "filedata",
        "file_data",
        "image",
        "images",
        "audio",
        "video",
        "screenshot",
        "screenshots",
        "frames",
    }
)


def _pack_wire_answer(
    raw_ans: Mapping[str, Any],
    qspec: Mapping[str, Any],
    *,
    include_bool_alias: bool = False,
    raw_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack canonical wire answer while preserving all extra engine metadata (`prediction_set`, `abstain`, `route`, `symmetry_runs`, `rl_agent`, etc.)."""
    raw_map = raw_ans if isinstance(raw_ans, Mapping) else {}
    labels, probs = _extract_simplex_from_answer(raw_map, qspec)
    packed = _pack_canonical_answer(labels, probs, qspec, extra=raw_map)
    for k, v in raw_map.items():
        if k not in _CANONICAL_ANSWER_KEYS and k not in packed:
            packed[k] = v
    if include_bool_alias and raw_type == "bool" and packed["type"] == "noul":
        packed["bool"] = packed["noul"]
        packed["holds"] = packed["noul"] >= 0.5
    return packed


def enforce_judged_policy_floors(
    *,
    enforce: bool,
    server_min_audit_policy: AuditPolicy,
    server_floor_min_top1_prob: float,
    server_floor_min_margin: float,
    server_locked_high_stakes: Sequence[str],
    server_require_cross_verify: bool,
    default_audit_policy: AuditPolicy,
    default_min_top1_prob: float,
    default_min_margin: float,
    default_cross_verify: bool,
    req_audit_policy: Optional[Union[str, AuditPolicy]] = None,
    req_high_stakes_actions: Optional[Sequence[str]] = None,
    req_min_top1_prob: Optional[float] = None,
    req_min_margin: Optional[float] = None,
    req_cross_verify: Optional[bool] = None,
) -> Tuple[AuditPolicy, Optional[List[str]], float, float, bool, List[str]]:
    """Enforce monotonic server policy floors so callers may only tighten, never weaken, governance."""
    if req_audit_policy is None:
        eff_policy = default_audit_policy
    elif isinstance(req_audit_policy, AuditPolicy):
        eff_policy = req_audit_policy
    else:
        eff_policy = AuditPolicy(str(req_audit_policy).strip().lower())

    eff_top1 = float(req_min_top1_prob) if req_min_top1_prob is not None else float(default_min_top1_prob)
    eff_margin = float(req_min_margin) if req_min_margin is not None else float(default_min_margin)
    eff_cv = bool(default_cross_verify if req_cross_verify is None else req_cross_verify)
    locked_set = {str(x) for x in server_locked_high_stakes if str(x)}
    clamped: List[str] = []

    if not enforce:
        eff_hs = (
            [str(x) for x in req_high_stakes_actions]
            if req_high_stakes_actions is not None
            else (sorted(locked_set) if locked_set else None)
        )
        return eff_policy, eff_hs, eff_top1, eff_margin, eff_cv, clamped

    if AUDIT_POLICY_STRICTNESS[eff_policy] < AUDIT_POLICY_STRICTNESS[server_min_audit_policy]:
        eff_policy = server_min_audit_policy
        clamped.append("audit_policy")

    if eff_top1 < float(server_floor_min_top1_prob):
        eff_top1 = float(server_floor_min_top1_prob)
        clamped.append("min_top1_prob")

    if eff_margin < float(server_floor_min_margin):
        eff_margin = float(server_floor_min_margin)
        clamped.append("min_margin")

    if server_require_cross_verify and not eff_cv:
        eff_cv = True
        clamped.append("cross_verify")

    if locked_set:
        if req_high_stakes_actions is None:
            eff_hs = sorted(locked_set)
        else:
            req_set = {str(x) for x in req_high_stakes_actions if str(x)}
            if not locked_set.issubset(req_set):
                clamped.append("high_stakes_actions")
            eff_hs = sorted(locked_set | req_set)
    else:
        eff_hs = [str(x) for x in req_high_stakes_actions] if req_high_stakes_actions is not None else None

    return eff_policy, eff_hs, eff_top1, eff_margin, eff_cv, clamped


def _is_truthy_header(val: Optional[str]) -> bool:
    if val is None:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _engine_accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def _contains_media_deep(obj: Any, _depth: int = 0) -> bool:
    """Recursively detect binary media fields (including Google inlineData/fileData & A2A file parts)."""
    if _depth > 6 or obj is None:
        return False
    if _contains_media(obj):
        return True
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _GOOGLE_MEDIA_KEYS and v not in (None, "", [], {}):
                return True
            if kl in ("mimetype", "mime_type") and isinstance(v, str):
                vl = v.strip().lower()
                if vl.startswith(("image/", "audio/", "video/")):
                    return True
            if kl == "type" and isinstance(v, str) and v.strip().lower() in ("image", "audio", "video", "file"):
                if "file" in obj or "bytes" in obj or "uri" in obj or "data" in obj:
                    return True
            if isinstance(v, (Mapping, list, tuple)) and _contains_media_deep(v, _depth + 1):
                return True
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (Mapping, list, tuple)) and _contains_media_deep(item, _depth + 1):
                return True
    return False


def _extract_google_contents(contents: Any) -> Any:
    """Normalize Google `gemini-decision-1` `contents` into a canonical state object/string."""
    if isinstance(contents, str):
        return contents
    if isinstance(contents, Mapping):
        parts = contents.get("parts")
        if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
            chunks = [
                str(p["text"])
                for p in parts
                if isinstance(p, Mapping) and "text" in p and p["text"] is not None
            ]
            if chunks:
                role = contents.get("role")
                joined = "\n".join(chunks)
                return f"{role}: {joined}" if role else joined
        return dict(contents)
    if isinstance(contents, Sequence) and not isinstance(contents, (str, bytes)):
        lines: List[str] = []
        structured_parts = False
        for item in contents:
            if isinstance(item, str):
                lines.append(item)
            elif isinstance(item, Mapping):
                if "parts" in item and isinstance(item["parts"], Sequence):
                    structured_parts = True
                    role = str(item.get("role", "user"))
                    part_texts = [
                        str(p["text"])
                        for p in item["parts"]
                        if isinstance(p, Mapping) and "text" in p and p["text"] is not None
                    ]
                    if part_texts:
                        lines.append(f"{role}: {' '.join(part_texts)}")
                elif "text" in item:
                    structured_parts = True
                    lines.append(str(item["text"]))
        if structured_parts and lines:
            return "\n".join(lines)
        return list(contents)
    return contents


def _parse_openai_question_list(
    questions_list: Sequence[Any],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse real OpenAI Decisions SDK list schema (`predicate`/`choice`/`score` with `choices`/`levels`)."""
    if not isinstance(questions_list, Sequence) or isinstance(questions_list, (str, bytes)):
        raise ValueError("'questions' must be a dict or non-empty list of question specifications.")
    if len(questions_list) == 0:
        raise ValueError("'questions' list must not be empty.")

    raw_dict: Dict[str, Dict[str, Any]] = {}
    descriptors: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(questions_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"Question at index {idx} must be a JSON object.")
        qid = str(item.get("id") or item.get("name") or f"q_{idx}").strip()
        if not qid:
            qid = f"q_{idx}"
        if qid in seen_ids:
            raise ValueError(f"Duplicate question id '{qid}' in questions list.")
        seen_ids.add(qid)

        orig_type = str(item.get("type", "")).strip().lower()
        instructions = str(
            item.get("instructions")
            or item.get("prompt")
            or item.get("question")
            or item.get("description")
            or ""
        ).strip()
        if not instructions:
            raise ValueError(f"Question '{qid}' requires non-empty 'instructions' (or 'prompt'/'question').")

        if orig_type in ("predicate", "noul", "bool", "boolean"):
            spec: Dict[str, Any] = {"type": "noul", "instructions": instructions}
            if isinstance(item.get("criteria"), Mapping):
                spec["criteria"] = dict(item["criteria"])
            elif item.get("true_description") or item.get("false_description"):
                spec["criteria"] = {
                    "true": str(item.get("true_description") or "holds / true"),
                    "false": str(item.get("false_description") or "does not hold / false"),
                }
        elif orig_type in ("choice", "categorical"):
            raw_choices = item.get("choices")
            if raw_choices is None:
                raw_choices = item.get("options")
            if raw_choices is None:
                raw_choices = item.get("criteria")
            if isinstance(raw_choices, Mapping):
                criteria: Any = {str(k): (str(v) if v is not None else str(k)) for k, v in raw_choices.items()}
            elif isinstance(raw_choices, Sequence) and not isinstance(raw_choices, (str, bytes)):
                if raw_choices and all(isinstance(c, Mapping) for c in raw_choices):
                    criteria_map: Dict[str, str] = {}
                    for c_idx, c in enumerate(raw_choices):
                        lbl = str(c.get("id") or c.get("value") or c.get("label") or c.get("name") or f"opt_{c_idx}")
                        desc = str(c.get("description") or c.get("label") or lbl)
                        criteria_map[lbl] = desc
                    criteria = criteria_map
                else:
                    criteria = [str(c) for c in raw_choices]
            else:
                raise ValueError(f"Choice question '{qid}' requires 'choices' (list or dict) or 'criteria'.")
            spec = {"type": "choice", "instructions": instructions, "criteria": criteria}
        elif orig_type in ("score", "ordinal"):
            raw_levels = item.get("levels")
            if raw_levels is None:
                raw_levels = item.get("criteria")
            if isinstance(raw_levels, bool):
                raise ValueError(f"Score question '{qid}' field 'levels' must be an integer >= 2 or list.")
            if isinstance(raw_levels, int):
                if raw_levels < 2 or raw_levels > 100:
                    raise ValueError(f"Score question '{qid}' integer 'levels' must be between 2 and 100.")
                score_criteria = [f"level_{i}" for i in range(raw_levels)]
            elif isinstance(raw_levels, Sequence) and not isinstance(raw_levels, (str, bytes)):
                if len(raw_levels) < 2:
                    raise ValueError(f"Score question '{qid}' requires at least 2 score levels.")
                score_criteria = [
                    str(lv.get("description") or lv.get("label") or lv.get("value") or i)
                    if isinstance(lv, Mapping)
                    else str(lv)
                    for i, lv in enumerate(raw_levels)
                ]
            elif isinstance(raw_levels, Mapping):
                score_criteria = [str(v) for v in raw_levels.values()]
            else:
                raise ValueError(f"Score question '{qid}' requires 'levels' (int or list) or 'criteria'.")
            spec = {"type": "score", "instructions": instructions, "criteria": score_criteria}
        else:
            raise ValueError(
                f"Unsupported question type '{orig_type}' for '{qid}'; expected 'predicate', 'choice', 'score', 'noul', or 'bool'."
            )

        raw_dict[qid] = spec
        descriptors.append({"index": idx, "id": qid, "original_type": orig_type})

    normalized = normalize_decision_questions(raw_dict)
    return normalized, descriptors


def _format_openai_decision_item(
    idx: int,
    qid: str,
    orig_type: str,
    packed: Mapping[str, Any],
) -> Dict[str, Any]:
    """Format one canonical packed answer into an OpenAI `decision.response` array item."""
    out: Dict[str, Any] = {
        "index": idx,
        "id": qid,
        "type": orig_type,
    }
    qtype = packed.get("type")
    if qtype == "noul":
        p_true = float(packed.get("noul", 0.5))
        holds = p_true >= 0.5
        out["value"] = holds
        out["holds"] = holds
        out["probability"] = p_true
        out["noul"] = p_true
        out["probabilities"] = dict(packed.get("probabilities") or {"false": round(1.0 - p_true, 6), "true": round(p_true, 6)})
    elif qtype == "choice":
        chosen = str(packed.get("choice", ""))
        probs = dict(packed.get("probabilities") or {})
        out["value"] = chosen
        out["choice"] = chosen
        out["probability"] = float(probs.get(chosen, packed.get("answer_confidence", 0.0)))
        out["probabilities"] = probs
    else:
        score_val = float(packed.get("score", 0.0))
        out["value"] = score_val
        out["score"] = score_val
        out["probability"] = float(packed.get("answer_confidence", 0.0))
        out["probabilities"] = dict(packed.get("probabilities") or {})
        if "legend" in packed:
            out["legend"] = dict(packed["legend"])

    out["confidence"] = packed.get("confidence", 0.0)
    out["answer_confidence"] = packed.get("answer_confidence", 0.0)
    for k, v in packed.items():
        if k not in _CANONICAL_ANSWER_KEYS and k not in out:
            out[k] = v
    return out


def _resolve_gold_index_for_adapt(expected_val: Any, labels: Sequence[str], qtype: str) -> Optional[int]:
    """Map an expected label/bool/int to a canonical class index for calibration."""
    if expected_val is None:
        return None
    if qtype == "noul":
        if isinstance(expected_val, bool):
            return 1 if expected_val else 0
        if isinstance(expected_val, (int, float)):
            return 1 if float(expected_val) >= 0.5 else 0
        s = str(expected_val).strip().lower()
        if s in ("true", "yes", "1", "holds"):
            return 1
        if s in ("false", "no", "0"):
            return 0
        return None
    if qtype == "score":
        try:
            idx = int(round(float(expected_val)))
            if 0 <= idx < len(labels):
                return idx
        except (TypeError, ValueError):
            pass
    str_val = str(expected_val)
    for i, lbl in enumerate(labels):
        if str(lbl) == str_val:
            return i
    if isinstance(expected_val, int) and 0 <= expected_val < len(labels):
        return expected_val
    return None


class MetricsCollector:
    """Zero-dependency thread-safe Prometheus exposition metrics tracker with histograms & error counters."""

    LATENCY_BUCKETS_MS: Tuple[float, ...] = (
        1.0,
        5.0,
        10.0,
        25.0,
        50.0,
        100.0,
        250.0,
        500.0,
        1000.0,
        2500.0,
        5000.0,
        10000.0,
    )

    def __init__(self, buckets_ms: Optional[Sequence[float]] = None) -> None:
        self._lock = threading.Lock()
        self.buckets_ms: Tuple[float, ...] = tuple(
            sorted(float(b) for b in (buckets_ms if buckets_ms is not None else self.LATENCY_BUCKETS_MS))
        )
        self.requests_by_endpoint: Dict[str, int] = {}
        self.gates_by_verdict: Dict[str, int] = {}
        self.latency_ms_sum: Dict[str, float] = {}
        self.latency_ms_buckets: Dict[str, List[int]] = {}
        self.errors_by_endpoint: Dict[Tuple[str, str], int] = {}
        self.extra_counters: Dict[str, int] = {}

    def record_request(self, endpoint: str, latency_ms: float) -> None:
        lat = max(0.0, float(latency_ms))
        with self._lock:
            self.requests_by_endpoint[endpoint] = self.requests_by_endpoint.get(endpoint, 0) + 1
            self.latency_ms_sum[endpoint] = self.latency_ms_sum.get(endpoint, 0.0) + lat
            counts = self.latency_ms_buckets.get(endpoint)
            if counts is None:
                counts = [0] * (len(self.buckets_ms) + 1)
                self.latency_ms_buckets[endpoint] = counts
            for idx, bound in enumerate(self.buckets_ms):
                if lat <= bound:
                    counts[idx] += 1
            counts[-1] += 1  # +Inf bucket

    def record_error(self, endpoint: str, status: Union[int, str] = "500") -> None:
        key = (str(endpoint), str(status))
        with self._lock:
            self.errors_by_endpoint[key] = self.errors_by_endpoint.get(key, 0) + 1

    def record_gate(self, gate: str) -> None:
        with self._lock:
            self.gates_by_verdict[gate] = self.gates_by_verdict.get(gate, 0) + 1

    def inc_counter(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self.extra_counters[name] = self.extra_counters.get(name, 0) + int(amount)

    def render_prometheus(self) -> str:
        with self._lock:
            lines: List[str] = [
                "# HELP laya_requests_total Total zero-output-token API requests by endpoint.",
                "# TYPE laya_requests_total counter",
            ]
            for ep, cnt in sorted(self.requests_by_endpoint.items()):
                lines.append(f'laya_requests_total{{endpoint="{ep}"}} {cnt}')

            lines.extend(
                [
                    "# HELP laya_request_latency_ms_sum Cumulative request latency in milliseconds.",
                    "# TYPE laya_request_latency_ms_sum counter",
                ]
            )
            for ep, tot in sorted(self.latency_ms_sum.items()):
                lines.append(f'laya_request_latency_ms_sum{{endpoint="{ep}"}} {tot:.2f}')

            lines.extend(
                [
                    "# HELP laya_request_duration_ms Request latency distribution in milliseconds.",
                    "# TYPE laya_request_duration_ms histogram",
                ]
            )
            for ep, counts in sorted(self.latency_ms_buckets.items()):
                for idx, bound in enumerate(self.buckets_ms):
                    lines.append(f'laya_request_duration_ms_bucket{{endpoint="{ep}",le="{bound:g}"}} {counts[idx]}')
                lines.append(f'laya_request_duration_ms_bucket{{endpoint="{ep}",le="+Inf"}} {counts[-1]}')
                lines.append(f'laya_request_duration_ms_sum{{endpoint="{ep}"}} {self.latency_ms_sum.get(ep, 0.0):.2f}')
                lines.append(f'laya_request_duration_ms_count{{endpoint="{ep}"}} {counts[-1]}')

            lines.extend(
                [
                    "# HELP laya_requests_errors_total Total failed API requests by endpoint and status.",
                    "# TYPE laya_requests_errors_total counter",
                ]
            )
            for (ep, status), cnt in sorted(self.errors_by_endpoint.items()):
                lines.append(f'laya_requests_errors_total{{endpoint="{ep}",status="{status}"}} {cnt}')

            lines.extend(
                [
                    "# HELP laya_action_gates_total Total ActionGate verdicts emitted.",
                    "# TYPE laya_action_gates_total counter",
                ]
            )
            for g, cnt in sorted(self.gates_by_verdict.items()):
                lines.append(f'laya_action_gates_total{{gate="{g}"}} {cnt}')

            for name, val in sorted(self.extra_counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {val}")
            return "\n".join(lines) + "\n"


try:
    from pydantic import BaseModel as _PydanticBaseModel
    from pydantic import Field as _PydanticField

    class SystemOneRequest(_PydanticBaseModel):
        model: Optional[str] = None
        state: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        questions: Dict[str, Dict[str, Any]]
        symmetry_permutations: Optional[int] = _PydanticField(default=None, ge=1, le=8)

    class MultiProtocolDecisionRequest(_PydanticBaseModel):
        model: Optional[str] = None
        state: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input_json: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        contents: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        questions: Union[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]
        symmetry_permutations: Optional[int] = _PydanticField(default=None, ge=1, le=8)

    class BatchDecisionRequest(_PydanticBaseModel):
        model: Optional[str] = None
        items: List[Union[str, Dict[str, Any], List[Any]]]
        questions: Dict[str, Dict[str, Any]]

    class DecisionTreeRequest(_PydanticBaseModel):
        state: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        mode: Literal["tree", "dag", "multi_label", "large_choice"] = "tree"
        tree: Optional[Union[Dict[str, Any], List[str]]] = None
        beam_width: int = _PydanticField(default=2, ge=1, le=16)
        min_top1_prob: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)
        instructions: Optional[str] = None
        max_depth: Optional[int] = _PydanticField(default=None, ge=1, le=32)
        nodes: Optional[Dict[str, Dict[str, Any]]] = None
        question: Optional[str] = None
        options: Optional[Union[List[str], Dict[str, Optional[str]]]] = None
        threshold: float = _PydanticField(default=0.5, ge=0.0, le=1.0)
        max_selected: Optional[int] = _PydanticField(default=None, ge=1)
        batch_chunk_size: int = _PydanticField(default=16, ge=1, le=128)
        chunk_size: int = _PydanticField(default=32, ge=2, le=256)
        shortlist_k: int = _PydanticField(default=16, ge=2, le=256)
        use_bm25_prefilter: bool = True
        bm25_pool_k: int = _PydanticField(default=128, ge=4, le=2048)

    class JudgeRequest(_PydanticBaseModel):
        state: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        judge: Optional[str] = _PydanticField(
            default=None,
            description=f"Built-in preset name ({', '.join(PRESET_JUDGES.keys())})",
        )
        questions: Optional[Dict[str, Dict[str, Any]]] = None
        name: str = "CustomJudge"
        explain: Literal["never", "on_fail", "on_uncertain", "always"] = "never"
        bidirectional_swap: bool = True
        tie_margin: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)
        tie_on_flip: Optional[bool] = None
        localize_claims: Optional[bool] = None
        localize_on_fail: Optional[bool] = None
        metadata: Optional[Dict[str, Any]] = None

    class JudgedDecisionRequest(_PydanticBaseModel):
        model: Optional[str] = None
        state: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        input: Optional[Union[str, Dict[str, Any], List[Any]]] = None
        questions: Dict[str, Dict[str, Any]]
        judge: Optional[str] = _PydanticField(
            default=None,
            description="Optional built-in judge preset instead of default orthogonal decision audit.",
        )
        judge_questions: Optional[Dict[str, Dict[str, Any]]] = None
        audit_policy: Optional[str] = _PydanticField(
            default=None,
            description="One of 'always', 'on_high_stakes', or 'on_uncertain'.",
        )
        high_stakes_actions: Optional[List[str]] = None
        fallback_map: Optional[Dict[str, str]] = None
        min_top1_prob: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)
        min_margin: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)
        cross_verify: Optional[bool] = None
        metadata: Optional[Dict[str, Any]] = None

    class ModerationRequest(_PydanticBaseModel):
        input: Union[str, List[str]]
        model: Optional[str] = None
        categories: Optional[Dict[str, str]] = None

    class RerankRequest(_PydanticBaseModel):
        query: str
        documents: List[Union[str, Dict[str, Any]]]
        top_n: Optional[int] = _PydanticField(default=None, ge=1)
        return_documents: bool = False
        model: Optional[str] = None

    class RankRequest(_PydanticBaseModel):
        prompt: str
        candidates: List[str]
        rubric: Optional[str] = None
        top_n: Optional[int] = _PydanticField(default=None, ge=1)
        return_candidates: bool = True

    class ModelRouteRequest(_PydanticBaseModel):
        query: str
        input_tokens: Optional[int] = _PydanticField(default=None, ge=0)
        expected_output_tokens: Optional[int] = _PydanticField(default=None, ge=0)
        requires_tools: bool = False
        requires_vision: bool = False
        required_capabilities: Optional[List[str]] = None
        allowed_models: Optional[List[str]] = None
        excluded_models: Optional[List[str]] = None
        latency_slo_ms: Optional[float] = _PydanticField(default=None, gt=0.0)
        max_cost_usd: Optional[float] = _PydanticField(default=None, ge=0.0)
        shadow_mode: Optional[bool] = None
        shadow_model: Optional[str] = None
        request_id: Optional[str] = None
        models: Optional[List[Dict[str, Any]]] = None

    class ModelFeedbackRequest(_PydanticBaseModel):
        request_id: str
        model_id: str
        quality_score: float = _PydanticField(ge=0.0, le=1.0)
        cost_usd: float = _PydanticField(ge=0.0)
        latency_ms: float = _PydanticField(ge=0.0)
        success: bool = True

    class ToolRouteRequest(_PydanticBaseModel):
        query: str
        tools: List[Dict[str, Any]]
        top_k: int = _PydanticField(default=5, ge=1, le=256)
        user_scopes: Optional[List[str]] = None
        mode: Literal["eager", "deferred", "defer_loading", "sep_1821"] = "eager"
        shortlist_k: Optional[int] = _PydanticField(default=None, ge=1, le=256)
        min_relevance_prob: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)
        allowlist: Optional[List[str]] = None
        denylist: Optional[List[str]] = None
        pinned_tools: Optional[List[str]] = None

    class AgentRegisterRequest(_PydanticBaseModel):
        card: Optional[Dict[str, Any]] = None
        cards: Optional[List[Dict[str, Any]]] = None

    class AgentRouteRequest(_PydanticBaseModel):
        query: str
        cards: Optional[List[Dict[str, Any]]] = None
        required_modality: Optional[str] = None
        required_capabilities: Optional[List[str]] = None
        user_scopes: Optional[List[str]] = None
        top_k: int = _PydanticField(default=3, ge=1, le=64)
        shortlist_k: Optional[int] = _PydanticField(default=None, ge=1, le=256)
        min_relevance_prob: Optional[float] = _PydanticField(default=None, ge=0.0, le=1.0)

    class RulesReloadRequest(_PydanticBaseModel):
        rules_file: Optional[str] = None

    class AdaptRequest(_PydanticBaseModel):
        questions: Dict[str, Dict[str, Any]]
        examples: List[Dict[str, Any]]
        fit_ttt: bool = True
        fit_multipliers: bool = True
        fit_temperature: bool = True
        scope: Literal["local", "tier2", "both"] = "local"
        l2_shrinkage: float = _PydanticField(default=0.01, ge=0.0, le=100.0)
        attach_calibrator: bool = True

except ImportError:  # pragma: no cover - optional server dependency
    SystemOneRequest = Any  # type: ignore[misc,assignment]
    MultiProtocolDecisionRequest = Any  # type: ignore[misc,assignment]
    BatchDecisionRequest = Any  # type: ignore[misc,assignment]
    DecisionTreeRequest = Any  # type: ignore[misc,assignment]
    JudgeRequest = Any  # type: ignore[misc,assignment]
    JudgedDecisionRequest = Any  # type: ignore[misc,assignment]
    ModerationRequest = Any  # type: ignore[misc,assignment]
    RerankRequest = Any  # type: ignore[misc,assignment]
    RankRequest = Any  # type: ignore[misc,assignment]
    ModelRouteRequest = Any  # type: ignore[misc,assignment]
    ModelFeedbackRequest = Any  # type: ignore[misc,assignment]
    ToolRouteRequest = Any  # type: ignore[misc,assignment]
    AgentRegisterRequest = Any  # type: ignore[misc,assignment]
    AgentRouteRequest = Any  # type: ignore[misc,assignment]
    RulesReloadRequest = Any  # type: ignore[misc,assignment]
    AdaptRequest = Any  # type: ignore[misc,assignment]


def _coerce_upstream_mcp_server(entry: Any) -> UpstreamMcpServer:
    """Coerce an `UpstreamMcpServer`, mapping dict, or `'name=url'` string into `UpstreamMcpServer`."""
    if isinstance(entry, UpstreamMcpServer):
        return entry
    if isinstance(entry, Mapping):
        return UpstreamMcpServer(**dict(entry))
    if isinstance(entry, str):
        raw = entry.strip()
        if "=" not in raw:
            raise ValueError(
                f"Invalid MCP upstream specification {entry!r}; expected 'name=url' (e.g. 'billing=http://127.0.0.1:9001/mcp')."
            )
        name, url = raw.split("=", 1)
        name = name.strip()
        url = url.strip()
        if not name or not url:
            raise ValueError(
                f"Invalid MCP upstream specification {entry!r}; both name and url must be non-empty."
            )
        return UpstreamMcpServer(name=name, url=url)
    raise TypeError(
        f"Unsupported MCP upstream entry of type {type(entry).__name__}; expected UpstreamMcpServer, dict, or 'name=url' string."
    )


def create_app(
    *,
    profile: str = "emulator",
    decider_engine: Optional[BaseDecisionEngine] = None,
    judge_engine: Optional[BaseDecisionEngine] = None,
    guard_engine: Optional[BaseDecisionEngine] = None,
    tier1_backend: Optional[str] = None,
    tier1_model: Optional[str] = None,
    tier1_url: Optional[str] = None,
    tier2_url: Optional[str] = None,
    tier2_model: Optional[str] = None,
    device: Optional[str] = None,
    fallback_to_emulator: bool = True,
    default_audit_policy: str = "on_high_stakes",
    text_only: bool = True,
    run_ingress_guard: bool = False,
    cross_verify: bool = False,
    enable_default_security_rules: bool = True,
    policy_rules: Optional[List[Any]] = None,
    rules_file: Optional[str] = None,
    auto_reload_rules: bool = True,
    calibrator: Optional[Any] = None,
    use_builtin_calibrator: bool = False,
    # P0 Security Hardening
    enforce_policy_floors: bool = True,
    min_audit_policy: Optional[str] = None,
    floor_min_top1_prob: Optional[float] = None,
    floor_min_margin: Optional[float] = None,
    locked_high_stakes_actions: Optional[Sequence[str]] = None,
    require_cross_verify: bool = False,
    api_keys: Optional[Sequence[str]] = None,
    protect_discovery: bool = False,
    # Signed Audit Log Sink
    audit_log_path: Optional[Union[str, Path]] = None,
    audit_hmac_key: Optional[Union[str, bytes]] = None,
    audit_sink: Optional[Any] = None,
    # DoS Cardinality & Concurrency Controls
    max_concurrency: int = 16,
    max_questions: int = 256,
    max_batch_items: int = 256,
    max_documents: int = 1000,
    max_candidates: int = 256,
    max_tools: int = 1000,
    max_large_choice_options: int = 10000,
    max_state_chars: int = 500_000,
    # Optional Pre-configured Routers, Schema Pin Guard & MCP HTTP Proxy
    model_router: Optional[ModelRouter] = None,
    tool_router: Optional[ToolRouter] = None,
    agent_router: Optional[A2AAgentRouter] = None,
    schema_pin_guard: Optional[McpSchemaPinGuard] = None,
    mcp_upstreams: Optional[Sequence[Any]] = None,
    mcp_proxy: Optional[StreamableHttpMcpProxy] = None,
    mcp_proxy_path: str = "/mcp",
    mcp_top_k_tools: int = 8,
    mcp_tool_route_mode: str = "eager",
) -> Any:
    """Create a FastAPI application serving Decision, Judge, Governance, Routing & Ecosystem APIs."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse, PlainTextResponse
        import pydantic  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "The HTTP server requires optional server dependencies. "
            "Install them via: pip install 'laya-as-judge[server]'"
        ) from exc

    from . import __version__

    effective_calibrator = resolve_profile_calibrator(
        profile,
        calibrator=calibrator,
        use_builtin_calibrator=use_builtin_calibrator,
    )

    if decider_engine is None:
        built_decider, built_judge, built_guard, hw_profile = build_local_profile_engines(
            profile_name=profile,
            tier1_backend=tier1_backend,
            tier1_model=tier1_model,
            tier1_url=tier1_url,
            tier2_url=tier2_url,
            tier2_model=tier2_model,
            device=device,
            fallback_to_emulator=fallback_to_emulator,
            calibrator=effective_calibrator,
            use_builtin_calibrator=use_builtin_calibrator,
        )
        decider_engine = built_decider
        judge_engine = judge_engine or built_judge
        guard_engine = guard_engine or built_guard
    else:
        hw_profile = HARDWARE_PROFILES.get(profile, HARDWARE_PROFILES["emulator"])
        judge_engine = judge_engine or decider_engine

    # Resolve optional signed AuditLogSink
    resolved_audit_sink = audit_sink
    if resolved_audit_sink is None and (audit_log_path is not None or audit_hmac_key is not None):
        resolved_audit_sink = AuditLogSink(path=audit_log_path, hmac_key=audit_hmac_key)

    # Resolve Bearer API keys (explicit parameter takes precedence over LAYA_API_KEYS env var)
    if api_keys is not None:
        configured_api_keys = tuple(str(k).strip() for k in api_keys if str(k).strip())
    else:
        env_keys = os.environ.get("LAYA_API_KEYS", "")
        configured_api_keys = tuple(k.strip() for k in env_keys.split(",") if k.strip())

    # Validate policy floor configuration upfront
    parsed_default_policy = AuditPolicy(default_audit_policy)
    server_min_policy = (
        AuditPolicy(min_audit_policy) if min_audit_policy is not None else parsed_default_policy
    )
    server_locked_hs = tuple(str(x) for x in (locked_high_stakes_actions or []) if str(x))
    server_require_cv = bool(require_cross_verify or cross_verify)

    base_custom_rules = list(policy_rules or [])
    base_effective_rules = (
        list(DEFAULT_SECURITY_POLICY_RULES) if enable_default_security_rules else []
    ) + list(base_custom_rules)

    rules_lock = threading.RLock()
    rules_state: Dict[str, Any] = {
        "path": str(rules_file) if rules_file else None,
        "mtime_ns": None,
        "loaded_count": 0,
    }

    judged_engine = JudgedDecisionEngine(
        decider_engine=decider_engine,
        judge_engine=judge_engine,
        guard_engine=guard_engine,
        audit_policy=parsed_default_policy,
        high_stakes_actions=server_locked_hs if server_locked_hs else None,
        cross_verify=server_require_cv,
        run_ingress_guard=run_ingress_guard,
        policy_rules=base_custom_rules,
        enable_default_security_rules=enable_default_security_rules,
        calibrator=effective_calibrator,
        audit_sink=resolved_audit_sink,
    )

    server_floor_top1 = (
        float(floor_min_top1_prob) if floor_min_top1_prob is not None else float(judged_engine.min_top1_prob)
    )
    server_floor_margin = (
        float(floor_min_margin) if floor_min_margin is not None else float(judged_engine.min_margin)
    )

    def _reload_rules_pack(*, force: bool = False, new_path: Optional[str] = None) -> Dict[str, Any]:
        with rules_lock:
            if new_path is not None:
                rules_state["path"] = str(new_path)
            active_path = rules_state["path"]
            if not active_path:
                return {
                    "reloaded": False,
                    "rules_file": None,
                    "sixi_rules_loaded": int(rules_state["loaded_count"]),
                    "total_policy_rules": len(judged_engine.policy_rules),
                }
            p = Path(active_path).expanduser()
            if not p.exists():
                if force:
                    raise FileNotFoundError(f"Rules file not found: {p}")
                return {
                    "reloaded": False,
                    "rules_file": str(p),
                    "sixi_rules_loaded": int(rules_state["loaded_count"]),
                    "total_policy_rules": len(judged_engine.policy_rules),
                }
            mtime_ns = p.stat().st_mtime_ns
            if not force and rules_state["mtime_ns"] == mtime_ns:
                return {
                    "reloaded": False,
                    "rules_file": str(p),
                    "sixi_rules_loaded": int(rules_state["loaded_count"]),
                    "total_policy_rules": len(judged_engine.policy_rules),
                }
            pack = load_sixi_scanner_rules(p)
            judged_engine.policy_rules = list(base_effective_rules) + list(pack.policy_rules())
            rules_state["mtime_ns"] = mtime_ns
            rules_state["loaded_count"] = len(pack.rules)
            return {
                "reloaded": True,
                "rules_file": str(p),
                "sixi_rules_loaded": len(pack.rules),
                "total_policy_rules": len(judged_engine.policy_rules),
            }

    if rules_file:
        _reload_rules_pack(force=True)

    ranker_engine = CandidateRankerEngine(engine=judge_engine)
    moderation_adapter = ModerationAdapter(engine=judge_engine)
    active_model_router = model_router or ModelRouter(engine=decider_engine)
    active_tool_router = tool_router or ToolRouter(engine=decider_engine)
    active_agent_router = agent_router or A2AAgentRouter(engine=decider_engine)
    active_schema_pin_guard = schema_pin_guard if schema_pin_guard is not None else McpSchemaPinGuard(pin_on_first_seen=True)
    tree_engine = HierarchicalDecisionEngine(engine=decider_engine)
    metrics = MetricsCollector()

    grpc_sidecar = LayaGrpcSidecarServer(
        ext_proc=EnvoyExtProcHandler(
            model_router=active_model_router,
            guard_engine=judged_engine,
        ),
        ext_authz=EnvoyExtAuthzHandler(
            guard_engine=judged_engine,
        ),
        ext_mcp=AgentgatewayExtMCPHandler(
            tool_router=active_tool_router,
            guard_engine=judged_engine,
            schema_pin_guard=active_schema_pin_guard,
        ),
    )

    eff_mcp_proxy_path = "/" + str(mcp_proxy_path).strip("/") if str(mcp_proxy_path).strip("/") else "/mcp"
    active_mcp_proxy: Optional[StreamableHttpMcpProxy] = mcp_proxy
    if active_mcp_proxy is None and mcp_upstreams is not None:
        coerced_upstreams = [_coerce_upstream_mcp_server(u) for u in mcp_upstreams]
        active_mcp_proxy = StreamableHttpMcpProxy(
            upstreams=coerced_upstreams,
            tool_router=active_tool_router,
            guard_engine=judged_engine,
            schema_pin_guard=active_schema_pin_guard,
            top_k_tools=mcp_top_k_tools,
            tool_route_mode=mcp_tool_route_mode,
        )

    preset_judge_instances: Dict[str, BaseJudge] = {
        name: cls(engine=judge_engine) for name, cls in PRESET_JUDGES.items()
    }

    # Bounded concurrency: per-loop asyncio.Semaphore + process-wide threading.BoundedSemaphore
    eff_max_concurrency = max(1, int(max_concurrency))
    _sem_lock = threading.Lock()
    _loop_semaphores: Dict[int, asyncio.Semaphore] = {}
    _thread_sem = threading.BoundedSemaphore(eff_max_concurrency)

    def _get_semaphore() -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        with _sem_lock:
            sem = _loop_semaphores.get(loop_id)
            if sem is None:
                sem = asyncio.Semaphore(eff_max_concurrency)
                _loop_semaphores[loop_id] = sem
            return sem

    def _run_with_thread_sem(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with _thread_sem:
            return fn(*args, **kwargs)

    async def _run_bounded(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        async with _get_semaphore():
            return await asyncio.to_thread(_run_with_thread_sem, fn, *args, **kwargs)

    app = FastAPI(
        title="Laya-as-a-Judge Governed Decision, Judge & Routing Control Plane",
        description=(
            "100% local, zero-output-token API providing Multi-Protocol Decisions "
            "(/v1/systemone, /v1/decisions, /v1beta/decisions, /v1/decisions/batch, /v1/decisions/tree, /v1/adapt), "
            "Judge & Ecosystem Drop-Ins (/v1/judge, /v1/moderations, /v1/rerank, /v1/rank), "
            "Hybrid Governance (/v1/judged-decision, /v1/rules/reload, /v1/integrations/portkey/guardrail), "
            "and Calibrated Gateway Routing (/v1/route/model, /v1/feedback, /v1/route/tools, /v1/route/agent)."
        ),
        version=__version__,
    )

    # HTTP Middleware: optional Bearer API-key authentication & Prometheus error tracking
    @app.middleware("http")
    async def _auth_and_error_middleware(request: FastAPIRequest, call_next: Callable[..., Any]) -> Any:
        path = request.url.path
        if configured_api_keys:
            requires_auth = (
                path.startswith("/v1/")
                or path.startswith("/v1beta/")
                or path.startswith("/a2a/")
                or path.startswith("/envoy/")
                or path.startswith("/extmcp/")
                or path == "/mcp"
                or path.startswith("/mcp/")
                or (
                    eff_mcp_proxy_path != "/mcp"
                    and (path == eff_mcp_proxy_path or path.startswith(f"{eff_mcp_proxy_path}/"))
                )
                or (protect_discovery and path in ("/health", "/metrics", "/.well-known/agent-card.json", "/.well-known/agent.json"))
            )
            if requires_auth:
                auth_header = request.headers.get("authorization") or ""
                token = ""
                if auth_header.lower().startswith("bearer "):
                    token = auth_header[7:].strip()
                authorized = bool(token) and any(
                    hmac.compare_digest(token, valid_key) for valid_key in configured_api_keys
                )
                if not authorized:
                    metrics.record_error(path, "401")
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid or missing Bearer API key."},
                        headers={"WWW-Authenticate": "Bearer"},
                    )
        try:
            response = await call_next(request)
        except Exception:
            metrics.record_error(path, "500")
            raise
        if getattr(response, "status_code", 200) >= 400:
            metrics.record_error(path, str(response.status_code))
        return response

    def _check_state_size(state_val: Any, *, long_context: bool = False) -> None:
        cap = max(max_state_chars * 4, 2_000_000) if long_context else max_state_chars
        if cap > 0 and len(serialize_state(state_val)) > cap:
            raise HTTPException(
                status_code=422,
                detail=f"Input state exceeds maximum allowed length of {cap} characters.",
            )

    def _resolve_state(
        state_val: Optional[Union[str, Dict[str, Any], List[Any]]],
        input_val: Optional[Union[str, Dict[str, Any], List[Any]]],
        *,
        input_json_val: Optional[Union[str, Dict[str, Any], List[Any]]] = None,
        contents_val: Optional[Union[str, Dict[str, Any], List[Any]]] = None,
        long_context: bool = False,
    ) -> Union[str, Dict[str, Any], List[Any]]:
        resolved: Any = None
        if state_val is not None:
            resolved = state_val
        elif input_val is not None:
            resolved = input_val
        elif input_json_val is not None:
            if isinstance(input_json_val, str):
                try:
                    resolved = json.loads(input_json_val)
                except json.JSONDecodeError as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid 'input_json': {exc}") from exc
            else:
                resolved = input_json_val
        elif contents_val is not None:
            if text_only and _contains_media_deep(contents_val):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "This server runs in text-only local mode and does not accept raw image/audio/video "
                        "media fields. Pass textual representations or deploy a multimodal Tier-2 engine."
                    ),
                )
            resolved = _extract_google_contents(contents_val)

        if resolved is None:
            raise HTTPException(
                status_code=422,
                detail="One of 'state', 'input', 'input_json', or 'contents' must be provided.",
            )
        if text_only and _contains_media_deep(resolved):
            raise HTTPException(
                status_code=422,
                detail=(
                    "This server runs in text-only local mode and does not accept raw image/audio/video "
                    "media fields. Pass textual representations or deploy a multimodal Tier-2 engine."
                ),
            )
        _check_state_size(resolved, long_context=long_context)
        return resolved

    def _check_cardinality(count: int, cap: int, label: str, *, allow_empty: bool = False) -> None:
        if not allow_empty and count <= 0:
            raise HTTPException(status_code=422, detail=f"'{label}' must contain at least 1 entry.")
        if count > cap:
            raise HTTPException(
                status_code=422,
                detail=f"'{label}' count ({count}) exceeds server maximum ({cap}).",
            )

    def _call_decider_predict(
        state: Any,
        normalized_q: Dict[str, Dict[str, Any]],
        *,
        symmetry_permutations: Optional[int] = None,
        long_context: bool = False,
    ) -> Dict[str, Any]:
        predict_kwargs: Dict[str, Any] = {}
        if symmetry_permutations is not None and (
            hasattr(decider_engine, "symmetry_permutations")
            or _engine_accepts_kwarg(decider_engine.predict, "symmetry_permutations")
        ):
            predict_kwargs["symmetry_permutations"] = symmetry_permutations
        if long_context and _engine_accepts_kwarg(decider_engine.predict, "long_context"):
            predict_kwargs["long_context"] = True
        if predict_kwargs:
            return decider_engine.predict(state, normalized_q, **predict_kwargs)
        return decider_engine.predict(state, normalized_q)

    async def _run_multi_protocol_decision(
        req: Union[SystemOneRequest, MultiProtocolDecisionRequest],
        request: FastAPIRequest,
        *,
        include_bool_alias: bool,
        allow_list_format: bool,
        endpoint_path: str,
    ) -> Dict[str, Any]:
        long_ctx = _is_truthy_header(request.headers.get("typesafe-danger-zone-long-context"))
        state = _resolve_state(
            getattr(req, "state", None),
            getattr(req, "input", None),
            input_json_val=getattr(req, "input_json", None),
            contents_val=getattr(req, "contents", None),
            long_context=long_ctx,
        )

        raw_questions = req.questions
        is_list_format = isinstance(raw_questions, list)
        if is_list_format and not allow_list_format:
            raise HTTPException(
                status_code=422,
                detail="'questions' must be a JSON object on /v1/systemone; use /v1/decisions for list format.",
            )

        _check_cardinality(len(raw_questions), max_questions, "questions")

        descriptors: List[Dict[str, Any]] = []
        raw_types: Dict[str, Optional[str]] = {}
        try:
            if is_list_format:
                normalized_q, descriptors = _parse_openai_question_list(raw_questions)
            else:
                raw_types = {
                    qid: (qspec.get("type") if isinstance(qspec, Mapping) else None)
                    for qid, qspec in raw_questions.items()
                }
                normalized_q = normalize_decision_questions(raw_questions)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        t0 = time.perf_counter()
        raw_out = await _run_bounded(
            _call_decider_predict,
            state,
            normalized_q,
            symmetry_permutations=req.symmetry_permutations,
            long_context=long_ctx,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        usage = raw_out.get("usage") or {}
        in_tokens = int(usage.get("input_tokens", 0))
        model_name = req.model or raw_out.get("model") or decider_engine.model_id
        latency_val = round(float(raw_out.get("latency_ms", elapsed_ms)), 2)

        metrics.record_request(endpoint_path, elapsed_ms)

        if is_list_format:
            decisions_list: List[Dict[str, Any]] = []
            for desc in descriptors:
                qid = desc["id"]
                qspec = normalized_q[qid]
                raw_ans = (raw_out.get("answers") or {}).get(qid, {})
                packed = _pack_wire_answer(raw_ans, qspec)
                decisions_list.append(
                    _format_openai_decision_item(desc["index"], qid, desc["original_type"], packed)
                )
            return {
                "object": "decision.response",
                "id": f"dec_{uuid.uuid4().hex[:24]}",
                "model": model_name,
                "decisions": decisions_list,
                "usage": {
                    "input_tokens": in_tokens,
                    "output_tokens": 0,
                    "total_tokens": in_tokens,
                },
                "latency_ms": latency_val,
            }

        answers: Dict[str, Any] = {}
        for qid, qspec in normalized_q.items():
            raw_ans = (raw_out.get("answers") or {}).get(qid, {})
            answers[qid] = _pack_wire_answer(
                raw_ans,
                qspec,
                include_bool_alias=include_bool_alias,
                raw_type=raw_types.get(qid),
            )
        return {
            "model": model_name,
            "answers": answers,
            "usage": {
                "input_tokens": in_tokens,
                "output_tokens": 0,
            },
            "latency_ms": latency_val,
        }

    # --- Operational & Observability Endpoints ---

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        if auto_reload_rules and rules_state["path"]:
            await _run_bounded(_reload_rules_pack, force=False)
        return {
            "status": "ok",
            "version": __version__,
            "text_only": text_only,
            "profile": hw_profile.name,
            "max_vram_gb": hw_profile.max_vram_gb,
            "modes": ["decision", "judge", "judged_decision"],
            "judge_presets": sorted(PRESET_JUDGES.keys()),
            "sixi_rules_loaded": int(rules_state["loaded_count"]),
            "auth_enabled": bool(configured_api_keys),
            "calibrator_loaded": effective_calibrator is not None,
            "mcp_proxy_enabled": active_mcp_proxy is not None,
            "enforce_policy_floors": bool(enforce_policy_floors),
            "audit_sink_enabled": resolved_audit_sink is not None,
            "max_concurrency": eff_max_concurrency,
            "dropins": [
                "decisions_v1beta",
                "decisions_batch",
                "decisions_tree",
                "adapt",
                "moderations",
                "rerank",
                "rank",
                "route_model",
                "route_tools",
                "route_agent",
                "portkey_guardrail",
                "prometheus_metrics",
                "envoy_ext_proc",
                "envoy_ext_authz",
                "agentgateway_extmcp",
                *(["mcp_http_proxy"] if active_mcp_proxy is not None else []),
            ],
            "models": {
                "decider": decider_engine.model_id,
                "judge": judge_engine.model_id,
                "guard": guard_engine.model_id if guard_engine is not None else None,
            },
        }

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": decider_engine.model_id,
                    "object": "model",
                    "role": "decider",
                    "backend": type(decider_engine).__name__,
                    "text_only": text_only,
                },
                {
                    "id": judge_engine.model_id,
                    "object": "model",
                    "role": "judge",
                    "backend": type(judge_engine).__name__,
                    "text_only": text_only,
                },
            ],
            "profile": hw_profile.to_dict(),
        }

    @app.get("/v1/profiles")
    async def list_profiles() -> Dict[str, Any]:
        return {
            "active_profile": hw_profile.name,
            "profiles": {k: v.to_dict() for k, v in HARDWARE_PROFILES.items()},
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Any:
        return PlainTextResponse(metrics.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/rules/reload")
    async def reload_rules(req: Optional[RulesReloadRequest] = None) -> Dict[str, Any]:
        """Hot-reload `sixi-scanner` rules pack without restarting the server."""
        t0 = time.perf_counter()
        target_path = req.rules_file if req is not None else None
        if not target_path and not rules_state["path"]:
            raise HTTPException(
                status_code=400,
                detail="No 'rules_file' configured on server or provided in request body.",
            )
        try:
            summary = await _run_bounded(_reload_rules_pack, force=True, new_path=target_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to reload rules file: {exc}") from exc
        metrics.record_request("/v1/rules/reload", (time.perf_counter() - t0) * 1000.0)
        return {"status": "reloaded", **summary}

    # --- A2A v1.0 Discovery (Agent Card) & JSON-RPC Task Endpoint ---

    def _build_agent_card(request: FastAPIRequest) -> Dict[str, Any]:
        base = str(request.base_url).rstrip("/")
        return {
            "name": "Laya-as-a-Judge",
            "description": (
                "Zero-output-token Decision, Judge, Moderation, Rerank, Gateway Routing & 4-way ActionGate "
                "(COMMIT/FALLBACK/ABSTAIN/BLOCK) evaluation agent."
            ),
            "version": __version__,
            "supportedInterfaces": [
                {
                    "url": f"{base}/a2a/v1",
                    "protocolBinding": "JSONRPC",
                    "protocolVersion": "1.0",
                }
            ],
            "capabilities": {
                "streaming": False,
                "pushNotifications": False,
                "extendedAgentCard": False,
            },
            "defaultInputModes": ["text/plain", "application/json"],
            "defaultOutputModes": ["application/json"],
            "skills": [
                {
                    "id": "decision-routing",
                    "name": "Zero-Token Decision Routing",
                    "description": "Typed noul, choice, and score decisions with calibrated simplex probabilities.",
                    "tags": ["decision", "routing", "classification", "zero-token"],
                },
                {
                    "id": "judge-evaluation",
                    "name": "Calibrated Judge Evaluation",
                    "description": "RAG faithfulness, safety, pairwise, relevance, instruction, redteam, and agent trajectory scoring.",
                    "tags": ["eval", "rag", "judge", "guardrails"],
                },
                {
                    "id": "judged-decision-gate",
                    "name": "4-Way Agent ActionGate",
                    "description": "Decide -> Orthogonal Judge -> Deterministic Policy Rules returning COMMIT, FALLBACK, ABSTAIN, or BLOCK.",
                    "tags": ["governance", "mcp", "tool-safety", "action-gate"],
                },
                {
                    "id": "content-moderation",
                    "name": "Content & Prompt-Injection Moderation",
                    "description": "OpenAI-compatible moderation with deterministic anti-spoofing rules.",
                    "tags": ["moderation", "safety", "prompt-injection"],
                },
                {
                    "id": "gateway-tool-model-routing",
                    "name": "Calibrated Model, Tool & A2A Routing",
                    "description": "Pareto+LinUCB LLM routing, 3-stage MCP tool routing, and A2A agent dispatch.",
                    "tags": ["model-router", "mcp-tools", "a2a-router"],
                },
            ],
        }

    @app.get("/.well-known/agent-card.json")
    async def a2a_agent_card(request: FastAPIRequest) -> Dict[str, Any]:
        """A2A v1.0 Agent Card discovery document."""
        return _build_agent_card(request)

    @app.get("/.well-known/agent.json")
    async def a2a_agent_card_legacy(request: FastAPIRequest) -> Dict[str, Any]:
        """Legacy A2A draft alias for Agent Card discovery."""
        return _build_agent_card(request)

    @app.post("/a2a/v1")
    async def a2a_jsonrpc(payload: Dict[str, Any]) -> Dict[str, Any]:
        """A2A v1.0 JSON-RPC 2.0 handler (`tasks/send` and `message/send`)."""
        t0 = time.perf_counter()
        if not isinstance(payload, Mapping):
            metrics.record_error("/a2a/v1", "-32600")
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object."},
            }

        req_id = payload.get("id")
        method = str(payload.get("method", ""))
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            metrics.record_error("/a2a/v1", "-32602")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'params' must be a JSON object."},
            }
        if method not in ("tasks/send", "message/send"):
            metrics.record_error("/a2a/v1", "-32601")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unsupported A2A method: {method}"},
            }

        message = params.get("message") or {}
        if not isinstance(message, Mapping):
            metrics.record_error("/a2a/v1", "-32602")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'params.message' must be an object."},
            }
        parts = message.get("parts") or []
        if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
            metrics.record_error("/a2a/v1", "-32602")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'params.message.parts' must be a list."},
            }

        if text_only and _contains_media_deep(parts):
            metrics.record_error("/a2a/v1", "-32602")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "Invalid params: raw image/audio/video media payloads are rejected in text-only mode.",
                },
            }

        text_chunks: List[str] = []
        data_payload: Optional[Dict[str, Any]] = None
        for part in parts:
            if isinstance(part, Mapping):
                if "data" in part and isinstance(part["data"], Mapping):
                    data_payload = dict(part["data"])
                elif "text" in part:
                    text_chunks.append(str(part["text"]))

        if auto_reload_rules and rules_state["path"]:
            await _run_bounded(_reload_rules_pack, force=False)

        if data_payload and ("questions" in data_payload or "state" in data_payload):
            if "questions" not in data_payload or "state" not in data_payload:
                metrics.record_error("/a2a/v1", "-32602")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: data payload requires both 'state' and 'questions'.",
                    },
                }
            if text_only and _contains_media_deep(data_payload["state"]):
                metrics.record_error("/a2a/v1", "-32602")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: media payloads rejected in text-only mode.",
                    },
                }
            raw_q = data_payload["questions"]
            if not isinstance(raw_q, Mapping) or len(raw_q) == 0 or len(raw_q) > max_questions:
                metrics.record_error("/a2a/v1", "-32602")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": f"Invalid params: 'questions' must be a dict with 1..{max_questions} entries.",
                    },
                }
            try:
                norm_q = normalize_decision_questions(raw_q)
                req_top1 = data_payload.get("min_top1_prob")
                if req_top1 is not None:
                    req_top1 = float(req_top1)
                    if not (0.0 <= req_top1 <= 1.0):
                        raise ValueError("'min_top1_prob' must be in [0.0, 1.0]")
                req_margin = data_payload.get("min_margin")
                if req_margin is not None:
                    req_margin = float(req_margin)
                    if not (0.0 <= req_margin <= 1.0):
                        raise ValueError("'min_margin' must be in [0.0, 1.0]")
                eff_policy, eff_hs, eff_top1, eff_margin, eff_cv, clamped = enforce_judged_policy_floors(
                    enforce=enforce_policy_floors,
                    server_min_audit_policy=server_min_policy,
                    server_floor_min_top1_prob=server_floor_top1,
                    server_floor_min_margin=server_floor_margin,
                    server_locked_high_stakes=server_locked_hs,
                    server_require_cross_verify=server_require_cv,
                    default_audit_policy=judged_engine.audit_policy,
                    default_min_top1_prob=judged_engine.min_top1_prob,
                    default_min_margin=judged_engine.min_margin,
                    default_cross_verify=judged_engine.cross_verify,
                    req_audit_policy=data_payload.get("audit_policy"),
                    req_high_stakes_actions=data_payload.get("high_stakes_actions"),
                    req_min_top1_prob=req_top1,
                    req_min_margin=req_margin,
                    req_cross_verify=data_payload.get("cross_verify"),
                )
            except (ValueError, TypeError, KeyError) as exc:
                metrics.record_error("/a2a/v1", "-32602")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Invalid params: {exc}"},
                }

            meta = dict(data_payload.get("metadata") or {}) if isinstance(data_payload.get("metadata"), Mapping) else {}
            if clamped:
                meta["policy_floor_clamped"] = clamped
            res = await _run_bounded(
                judged_engine.evaluate,
                data_payload["state"],
                norm_q,
                audit_policy=eff_policy,
                high_stakes_actions=eff_hs,
                fallback_map=data_payload.get("fallback_map"),
                min_top1_prob=eff_top1,
                min_margin=eff_margin,
                cross_verify=eff_cv,
                metadata=meta,
            )
            metrics.record_gate(res.gate.value)
            artifact = res.to_dict()
        else:
            joined = "\n".join(text_chunks) if text_chunks else json.dumps(data_payload or {})
            artifact = await _run_bounded(moderation_adapter.moderate, joined)

        metrics.record_request("/a2a/v1", (time.perf_counter() - t0) * 1000.0)
        task_id = str(params.get("id") or f"laya_a2a_{int(time.time() * 1000)}")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "id": task_id,
                "status": {"state": "completed"},
                "artifacts": [
                    {
                        "name": "laya-evaluation",
                        "parts": [{"type": "data", "data": artifact}],
                    }
                ],
            },
        }

    # --- Mode 1: Decision API (Multi-Protocol Wire Parity) ---

    @app.post("/v1/systemone")
    async def systemone_decision(req: SystemOneRequest, request: FastAPIRequest) -> Dict[str, Any]:
        """TypeSafe Jev / llama.cpp / Kong AI Gateway 2.2 `/v1/systemone` compatible endpoint."""
        return await _run_multi_protocol_decision(
            req,
            request,
            include_bool_alias=False,
            allow_list_format=False,
            endpoint_path="/v1/systemone",
        )

    @app.post("/v1/decisions")
    async def decisions_api(req: MultiProtocolDecisionRequest, request: FastAPIRequest) -> Dict[str, Any]:
        """Auto-detecting OpenAI Decisions SDK (`questions: list` -> `decision.response`) & Jev/Azure (`questions: dict`) endpoint."""
        return await _run_multi_protocol_decision(
            req,
            request,
            include_bool_alias=True,
            allow_list_format=True,
            endpoint_path="/v1/decisions",
        )

    @app.post("/v1beta/decisions")
    async def v1beta_decisions_api(req: MultiProtocolDecisionRequest, request: FastAPIRequest) -> Dict[str, Any]:
        """Google `gemini-decision-1` `/v1beta/decisions` wire-parity endpoint (`contents`/`state`/`input`, dict or list)."""
        return await _run_multi_protocol_decision(
            req,
            request,
            include_bool_alias=True,
            allow_list_format=True,
            endpoint_path="/v1beta/decisions",
        )

    @app.post("/v1/decisions/batch")
    async def decisions_batch_api(req: BatchDecisionRequest, request: FastAPIRequest) -> Dict[str, Any]:
        """High-throughput batched decision evaluation with zero output tokens and preserved metadata."""
        t0 = time.perf_counter()
        long_ctx = _is_truthy_header(request.headers.get("typesafe-danger-zone-long-context"))
        _check_cardinality(len(req.items), max_batch_items, "items", allow_empty=True)
        _check_cardinality(len(req.questions), max_questions, "questions")
        for item in req.items:
            if text_only and _contains_media_deep(item):
                raise HTTPException(status_code=422, detail="Media payloads rejected in text-only local mode.")
            _check_state_size(item, long_context=long_ctx)
        try:
            normalized_q = normalize_decision_questions(req.questions)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _exec_batch() -> List[Dict[str, Any]]:
            if not req.items:
                return []
            if long_ctx and _engine_accepts_kwarg(decider_engine.predict_batch, "long_context"):
                return decider_engine.predict_batch(list(req.items), normalized_q, long_context=True)
            return decider_engine.predict_batch(list(req.items), normalized_q)

        raw_outs = await _run_bounded(_exec_batch)
        results: List[Dict[str, Any]] = []
        total_in = 0
        for raw_out in raw_outs:
            total_in += int((raw_out.get("usage") or {}).get("input_tokens", 0))
            ans_map: Dict[str, Any] = {}
            for qid, qspec in normalized_q.items():
                raw_ans = (raw_out.get("answers") or {}).get(qid, {})
                ans_map[qid] = _pack_wire_answer(raw_ans, qspec)
            results.append({"answers": ans_map})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_request("/v1/decisions/batch", elapsed_ms)
        return {
            "model": req.model or decider_engine.model_id,
            "count": len(results),
            "results": results,
            "usage": {"input_tokens": total_in, "output_tokens": 0},
            "latency_ms": round(elapsed_ms, 2),
        }

    @app.post("/v1/decisions/tree")
    async def decisions_tree_api(req: DecisionTreeRequest) -> Dict[str, Any]:
        """Hierarchical taxonomy (`tree`), conditional `dag`, `multi_label`, or >255-option `large_choice`."""
        t0 = time.perf_counter()
        state = _resolve_state(req.state, req.input)

        try:
            if req.mode == "tree":
                if req.tree is None:
                    raise HTTPException(status_code=422, detail="'tree' is required when mode='tree'.")
                out = await _run_bounded(
                    tree_engine.decide_tree,
                    state,
                    req.tree,
                    beam_width=req.beam_width,
                    min_top1_prob=req.min_top1_prob,
                    instructions=req.instructions,
                    max_depth=req.max_depth,
                )
            elif req.mode == "dag":
                if not req.nodes:
                    raise HTTPException(status_code=422, detail="'nodes' is required when mode='dag'.")
                _check_cardinality(len(req.nodes), max_questions, "nodes")
                out = await _run_bounded(tree_engine.decide_dag, state, req.nodes)
            elif req.mode == "multi_label":
                if not req.question or not req.options:
                    raise HTTPException(
                        status_code=422,
                        detail="'question' and 'options' are required when mode='multi_label'.",
                    )
                _check_cardinality(len(req.options), max_tools, "options")
                out = await _run_bounded(
                    tree_engine.decide_multi_label,
                    state,
                    req.question,
                    req.options,
                    threshold=req.threshold,
                    max_selected=req.max_selected,
                    batch_chunk_size=req.batch_chunk_size,
                )
            else:  # large_choice
                if not req.question or not req.options:
                    raise HTTPException(
                        status_code=422,
                        detail="'question' and 'options' are required when mode='large_choice'.",
                    )
                _check_cardinality(len(req.options), max_large_choice_options, "options")
                out = await _run_bounded(
                    tree_engine.decide_large_choice,
                    state,
                    req.question,
                    req.options,
                    chunk_size=req.chunk_size,
                    shortlist_k=req.shortlist_k,
                    use_bm25_prefilter=req.use_bm25_prefilter,
                    bm25_pool_k=req.bm25_pool_k,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_request("/v1/decisions/tree", elapsed_ms)
        return {"mode": req.mode, "model": decider_engine.model_id, **out}

    @app.post("/v1/adapt")
    async def adapt_engine_api(req: AdaptRequest) -> Dict[str, Any]:
        """On-prem few-shot adaptation (`OmegaDecisionEngine.adapt` or `TemperatureScaler` calibration)."""
        t0 = time.perf_counter()
        _check_cardinality(len(req.questions), max_questions, "questions")
        _check_cardinality(len(req.examples), max(max_batch_items * 4, 1024), "examples")
        try:
            normalized_q = normalize_decision_questions(req.questions)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        cleaned_examples: List[Dict[str, Any]] = []
        for idx, ex in enumerate(req.examples):
            if not isinstance(ex, Mapping):
                raise HTTPException(status_code=422, detail=f"Example at index {idx} must be a JSON object.")
            ex_state = ex.get("state") if ex.get("state") is not None else ex.get("input")
            if ex_state is None:
                raise HTTPException(status_code=422, detail=f"Example at index {idx} missing 'state' or 'input'.")
            if text_only and _contains_media_deep(ex_state):
                raise HTTPException(status_code=422, detail="Media payloads rejected in text-only local mode.")
            ex_expected = ex.get("expected") if ex.get("expected") is not None else ex.get("labels")
            if not isinstance(ex_expected, Mapping):
                raise HTTPException(status_code=422, detail=f"Example at index {idx} missing 'expected' mapping.")
            cleaned_examples.append({"state": ex_state, "expected": dict(ex_expected)})

        def _do_adapt() -> Dict[str, Any]:
            if isinstance(decider_engine, OmegaDecisionEngine) or hasattr(decider_engine, "adapt"):
                summary = decider_engine.adapt(
                    cleaned_examples,
                    normalized_q,
                    fit_ttt=req.fit_ttt,
                    fit_multipliers=req.fit_multipliers,
                    fit_temperature=req.fit_temperature,
                    scope=req.scope,
                    l2_shrinkage=req.l2_shrinkage,
                )
                return {
                    "mode": "omega_adapt",
                    "model": decider_engine.model_id,
                    **summary,
                }

            states_list = [row["state"] for row in cleaned_examples]
            raw_outs = decider_engine.predict_batch(states_list, normalized_q)
            pooled_probs: List[np.ndarray] = []
            pooled_golds: List[int] = []
            pooled_buckets: List[str] = []
            fitted_qids: set[str] = set()

            for out, row in zip(raw_outs, cleaned_examples):
                ans_map = out.get("answers") or {}
                for qid, qspec in normalized_q.items():
                    if qid not in row["expected"] or qid not in ans_map:
                        continue
                    labels, probs = _extract_simplex_from_answer(ans_map[qid], qspec)
                    gold_idx = _resolve_gold_index_for_adapt(row["expected"][qid], labels, qspec["type"])
                    if gold_idx is None:
                        continue
                    pooled_probs.append(probs)
                    pooled_golds.append(gold_idx)
                    pooled_buckets.append(bucket_key_for_question(qspec["type"], len(labels)))
                    fitted_qids.add(qid)

            scaler_dict: Optional[Dict[str, Any]] = None
            cal_metrics: Dict[str, float] = {}
            if pooled_probs:
                raw_preds = [int(np.argmax(p)) for p in pooled_probs]
                raw_top1 = [float(np.max(p)) for p in pooled_probs]
                corr = [1.0 if pr == g else 0.0 for pr, g in zip(raw_preds, pooled_golds)]
                before_acc = accuracy_score(pooled_golds, raw_preds)
                before_ece = top1_ece(raw_top1, corr)
                scaler = TemperatureScaler()
                if len(pooled_probs) >= 2:
                    scaler.fit(pooled_probs, pooled_golds, buckets=pooled_buckets)
                cal_top1 = [
                    float(
                        np.max(
                            rescale_probabilities(
                                p,
                                scaler.bucket_temperatures.get(b, scaler.global_temperature),
                            )
                        )
                    )
                    for p, b in zip(pooled_probs, pooled_buckets)
                ]
                after_ece = top1_ece(cal_top1, corr)
                scaler_dict = scaler.to_dict()
                cal_metrics = {
                    "samples": float(len(pooled_probs)),
                    "before_accuracy": round(before_acc, 4),
                    "after_accuracy": round(before_acc, 4),
                    "before_top1_ece": round(before_ece, 4),
                    "after_top1_ece": round(after_ece, 4),
                    "global_temperature": round(float(scaler.global_temperature), 4),
                }
                if req.attach_calibrator:
                    judged_engine.calibrator = scaler
                    if hasattr(decider_engine, "calibrator"):
                        try:
                            decider_engine.calibrator = scaler  # type: ignore[attr-defined]
                        except Exception:
                            pass

            return {
                "mode": "temperature_calibration",
                "model": decider_engine.model_id,
                "num_examples": len(cleaned_examples),
                "fitted_questions": sorted(fitted_qids),
                "temperature_scaler": scaler_dict,
                "attached": bool(req.attach_calibrator and scaler_dict is not None),
                "metrics": cal_metrics,
            }

        result = await _run_bounded(_do_adapt)
        metrics.record_request("/v1/adapt", (time.perf_counter() - t0) * 1000.0)
        return result

    # --- Mode 2: Judge & Ecosystem Drop-Ins ---

    @app.post("/v1/judge")
    async def run_judge(req: JudgeRequest) -> Dict[str, Any]:
        """Evaluate state with a preset or custom typed rubric judge (with `explain` & `bidirectional_swap`)."""
        t0 = time.perf_counter()
        state = _resolve_state(req.state, req.input)

        preset_key: Optional[str] = None
        if req.questions:
            _check_cardinality(len(req.questions), max_questions, "questions")
            try:
                norm_q = normalize_decision_questions(req.questions)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            active_judge: BaseJudge = CustomJudge(name=req.name, questions_dict=norm_q, engine=judge_engine)
        elif req.judge:
            preset_key = req.judge.strip().lower()
            if preset_key not in preset_judge_instances:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown judge preset '{req.judge}'. Expected one of: {', '.join(PRESET_JUDGES.keys())}",
                )
            active_judge = preset_judge_instances[preset_key]
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'judge' (preset name) or 'questions' (custom rubric).",
            )

        def _exec_judge() -> Any:
            if (
                preset_key == "pairwise"
                and isinstance(active_judge, PairwiseComparisonJudge)
                and isinstance(state, Mapping)
                and "prompt" in state
                and "response_a" in state
                and "response_b" in state
            ):
                return active_judge.compare(
                    prompt=str(state["prompt"]),
                    response_a=str(state["response_a"]),
                    response_b=str(state["response_b"]),
                    metadata=req.metadata,
                    bidirectional_swap=req.bidirectional_swap,
                    tie_margin=req.tie_margin,
                    tie_on_flip=req.tie_on_flip,
                    reference=str(state["reference"]) if state.get("reference") is not None else None,
                    rubric=str(state["rubric"]) if state.get("rubric") is not None else None,
                    explain=req.explain,
                )
            if preset_key == "faithfulness" and isinstance(active_judge, FaithfulnessJudge):
                eval_kwargs: Dict[str, Any] = {
                    "metadata": req.metadata,
                    "explain": req.explain,
                }
                if req.localize_claims is not None:
                    eval_kwargs["localize_claims"] = req.localize_claims
                if req.localize_on_fail is not None:
                    eval_kwargs["localize_on_fail"] = req.localize_on_fail
                return active_judge.evaluate(state, **eval_kwargs)
            return active_judge.evaluate(state, metadata=req.metadata, explain=req.explain)

        report = await _run_bounded(_exec_judge)
        payload = report.to_dict()
        payload["passed"] = report.passed
        payload["average_confidence"] = round(report.average_confidence, 4)
        payload["average_top1_probability"] = round(report.average_top1_probability, 4)
        payload.setdefault("rationale", report.rationale)
        payload.setdefault("evidence_spans", list(report.evidence_spans))
        payload.setdefault("failing_criteria", report.compute_failing_criteria())
        metrics.record_request("/v1/judge", (time.perf_counter() - t0) * 1000.0)
        return payload

    @app.post("/v1/moderations")
    async def run_moderations(req: ModerationRequest) -> Dict[str, Any]:
        """Air-gapped OpenAI `/v1/moderations` drop-in endpoint ($0 local, 0 output tokens)."""
        t0 = time.perf_counter()
        if isinstance(req.input, list):
            _check_cardinality(len(req.input), max_batch_items, "input")
        out = await _run_bounded(
            moderation_adapter.moderate,
            req.input,
            model=req.model,
            custom_categories=req.categories,
        )
        metrics.record_request("/v1/moderations", (time.perf_counter() - t0) * 1000.0)
        return out

    @app.post("/v1/rerank")
    async def run_rerank(req: RerankRequest) -> Dict[str, Any]:
        """Cohere / Jina / vLLM drop-in `/v1/rerank` RAG relevance endpoint."""
        t0 = time.perf_counter()
        _check_cardinality(len(req.documents), max_documents, "documents", allow_empty=True)
        out = await _run_bounded(
            ranker_engine.rerank,
            query=req.query,
            documents=req.documents,
            top_n=req.top_n,
            return_documents=req.return_documents,
            model=req.model,
        )
        metrics.record_request("/v1/rerank", (time.perf_counter() - t0) * 1000.0)
        return out

    @app.post("/v1/rank")
    async def run_rank(req: RankRequest) -> Dict[str, Any]:
        """Zero-output-token Best-of-N candidate tournament verifier."""
        t0 = time.perf_counter()
        _check_cardinality(len(req.candidates), max_candidates, "candidates", allow_empty=True)
        out = await _run_bounded(
            ranker_engine.rank,
            prompt=req.prompt,
            candidates=req.candidates,
            rubric=req.rubric,
            top_n=req.top_n,
            return_candidates=req.return_candidates,
        )
        metrics.record_request("/v1/rank", (time.perf_counter() - t0) * 1000.0)
        return out

    # --- Mode 3: Hybrid — The Judged Decision & Gateway Guardrails ---

    @app.post("/v1/judged-decision")
    async def run_judged_decision(req: JudgedDecisionRequest) -> Dict[str, Any]:
        """Hybrid mode: Decide -> Orthogonal Audit/Judge -> Deterministic Action Gate (with server policy floors)."""
        t0 = time.perf_counter()
        state = _resolve_state(req.state, req.input)
        _check_cardinality(len(req.questions), max_questions, "questions")

        if auto_reload_rules and rules_state["path"]:
            await _run_bounded(_reload_rules_pack, force=False)

        try:
            norm_q = normalize_decision_questions(req.questions)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        judge_override: Optional[BaseJudge] = None
        if req.judge_questions:
            _check_cardinality(len(req.judge_questions), max_questions, "judge_questions")
            try:
                norm_jq = normalize_decision_questions(req.judge_questions)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            judge_override = CustomJudge(name="CustomAuditJudge", questions_dict=norm_jq, engine=judge_engine)
        elif req.judge:
            key = req.judge.strip().lower()
            if key not in preset_judge_instances:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown judge preset '{req.judge}'. Expected one of: {', '.join(PRESET_JUDGES.keys())}",
                )
            judge_override = preset_judge_instances[key]

        try:
            eff_policy, eff_hs, eff_top1, eff_margin, eff_cv, clamped = enforce_judged_policy_floors(
                enforce=enforce_policy_floors,
                server_min_audit_policy=server_min_policy,
                server_floor_min_top1_prob=server_floor_top1,
                server_floor_min_margin=server_floor_margin,
                server_locked_high_stakes=server_locked_hs,
                server_require_cross_verify=server_require_cv,
                default_audit_policy=judged_engine.audit_policy,
                default_min_top1_prob=judged_engine.min_top1_prob,
                default_min_margin=judged_engine.min_margin,
                default_cross_verify=judged_engine.cross_verify,
                req_audit_policy=req.audit_policy,
                req_high_stakes_actions=req.high_stakes_actions,
                req_min_top1_prob=req.min_top1_prob,
                req_min_margin=req.min_margin,
                req_cross_verify=req.cross_verify,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="Invalid 'audit_policy'; expected 'always', 'on_high_stakes', or 'on_uncertain'.",
            ) from exc

        meta = dict(req.metadata or {})
        if clamped:
            meta["policy_floor_clamped"] = clamped

        result = await _run_bounded(
            judged_engine.evaluate,
            state,
            norm_q,
            audit_policy=eff_policy,
            high_stakes_actions=eff_hs,
            fallback_map=req.fallback_map,
            judge_override=judge_override,
            min_top1_prob=eff_top1,
            min_margin=eff_margin,
            cross_verify=eff_cv,
            metadata=meta,
        )
        metrics.record_gate(result.gate.value)
        metrics.record_request("/v1/judged-decision", (time.perf_counter() - t0) * 1000.0)
        return result.to_dict()

    @app.post("/v1/integrations/portkey/guardrail")
    async def portkey_guardrail_webhook(
        payload: Dict[str, Any],
        block_on_abstain: bool = False,
    ) -> Dict[str, Any]:
        """Portkey BYO Guardrail webhook supporting LLM input/output and MCP tool call/result payloads."""
        t0 = time.perf_counter()
        if auto_reload_rules and rules_state["path"]:
            await _run_bounded(_reload_rules_pack, force=False)
        out = await _run_bounded(
            evaluate_portkey_guardrail,
            payload,
            judged_engine,
            block_on_abstain=block_on_abstain,
        )
        gate_val = str((out.get("data") or {}).get("gate", ""))
        if gate_val:
            metrics.record_gate(gate_val)
        metrics.record_request("/v1/integrations/portkey/guardrail", (time.perf_counter() - t0) * 1000.0)
        return out

    # --- Mode 4: In-Gateway Calibrated Routing Control Plane ---

    @app.post("/v1/route/model")
    async def route_model_api(req: ModelRouteRequest) -> Dict[str, Any]:
        """Calibrated Pareto + LinUCB + primal-dual budget LLM model selection."""
        t0 = time.perf_counter()
        if req.models is not None:
            _check_cardinality(len(req.models), max_candidates, "models")

        def _exec_route_model() -> Any:
            router_to_use = active_model_router
            if req.models is not None:
                specs = [ModelSpec.from_dict(m) for m in req.models]
                router_to_use = ModelRouter(
                    engine=decider_engine,
                    registry=ModelRegistry(specs),
                    bandit=active_model_router.bandit,
                    budget_pacer=active_model_router.budget_pacer,
                )
            return router_to_use.route(
                req.query,
                input_tokens=req.input_tokens,
                expected_output_tokens=req.expected_output_tokens,
                requires_tools=req.requires_tools,
                requires_vision=req.requires_vision,
                required_capabilities=req.required_capabilities,
                allowed_models=req.allowed_models,
                excluded_models=req.excluded_models,
                latency_slo_ms=req.latency_slo_ms,
                max_cost_usd=req.max_cost_usd,
                shadow_mode=req.shadow_mode,
                shadow_model=req.shadow_model,
                request_id=req.request_id,
            )

        try:
            res = await _run_bounded(_exec_route_model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        metrics.record_gate(res.gate.value)
        metrics.record_request("/v1/route/model", (time.perf_counter() - t0) * 1000.0)
        return res.to_dict()

    @app.post("/v1/feedback")
    async def record_routing_feedback_api(req: ModelFeedbackRequest) -> Dict[str, Any]:
        """Ingest online quality/cost/latency feedback to update LinUCB bandit & primal-dual budget pacer."""
        t0 = time.perf_counter()
        out = await _run_bounded(
            active_model_router.record_feedback,
            req.request_id,
            req.model_id,
            req.quality_score,
            req.cost_usd,
            req.latency_ms,
            success=req.success,
        )
        metrics.record_request("/v1/feedback", (time.perf_counter() - t0) * 1000.0)
        return out

    @app.post("/v1/route/tools")
    async def route_tools_api(req: ToolRouteRequest) -> Dict[str, Any]:
        """3-stage Retrieve-then-Decide MCP tool selector (RBAC/PinGuard -> BM25 -> calibrated select)."""
        t0 = time.perf_counter()
        _check_cardinality(len(req.tools), max_tools, "tools", allow_empty=True)
        eff_mode = "deferred" if req.mode in ("deferred", "defer_loading", "sep_1821") else "eager"
        try:
            res = await _run_bounded(
                active_tool_router.route,
                req.query,
                req.tools,
                top_k=req.top_k,
                user_scopes=req.user_scopes,
                mode=eff_mode,
                shortlist_k=req.shortlist_k,
                min_relevance_prob=req.min_relevance_prob,
                allowlist=req.allowlist,
                denylist=req.denylist,
                pinned_tools=req.pinned_tools,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        metrics.record_gate(res.gate.value)
        metrics.record_request("/v1/route/tools", (time.perf_counter() - t0) * 1000.0)
        return res.to_dict()

    @app.post("/v1/route/agent/register")
    async def register_agent_cards_api(req: AgentRegisterRequest) -> Dict[str, Any]:
        """Register one or more `.well-known/agent-card.json` descriptors for `/v1/route/agent`."""
        t0 = time.perf_counter()
        to_register: List[Dict[str, Any]] = []
        if req.card is not None:
            to_register.append(req.card)
        if req.cards is not None:
            to_register.extend(req.cards)
        _check_cardinality(len(to_register), max_tools, "cards")
        try:
            added = await _run_bounded(active_agent_router.register_cards, to_register)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        metrics.record_request("/v1/route/agent/register", (time.perf_counter() - t0) * 1000.0)
        cards_now = active_agent_router.list_cards()
        return {
            "registered": len(added),
            "total_agents": len(cards_now),
            "agents": [c["name"] for c in cards_now],
        }

    @app.post("/v1/route/agent")
    async def route_agent_api(req: AgentRouteRequest) -> Dict[str, Any]:
        """Route user intents across registered or inline A2A Agent Cards."""
        t0 = time.perf_counter()
        if req.cards is not None:
            _check_cardinality(len(req.cards), max_tools, "cards", allow_empty=True)

        def _exec_route_agent() -> Any:
            if req.cards is not None:
                scoped = A2AAgentRouter(
                    engine=decider_engine,
                    shortlist_k=active_agent_router.shortlist_k,
                    min_relevance_prob=active_agent_router.min_relevance_prob,
                )
                if req.cards:
                    scoped.register_cards(req.cards)
                return scoped.route(
                    req.query,
                    required_modality=req.required_modality,
                    required_capabilities=req.required_capabilities,
                    user_scopes=req.user_scopes,
                    top_k=req.top_k,
                    shortlist_k=req.shortlist_k,
                    min_relevance_prob=req.min_relevance_prob,
                )
            return active_agent_router.route(
                req.query,
                required_modality=req.required_modality,
                required_capabilities=req.required_capabilities,
                user_scopes=req.user_scopes,
                top_k=req.top_k,
                shortlist_k=req.shortlist_k,
                min_relevance_prob=req.min_relevance_prob,
            )

        try:
            res = await _run_bounded(_exec_route_agent)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        metrics.record_gate(res.gate.value)
        metrics.record_request("/v1/route/agent", (time.perf_counter() - t0) * 1000.0)
        return res.to_dict()

    # --- Mode 5: Envoy / Agentgateway HTTP Bridges & Optional Streamable HTTP MCP Proxy ---
    grpc_sidecar.mount_fastapi_routes(app)
    if active_mcp_proxy is not None:
        register_mcp_proxy_routes(app, active_mcp_proxy, path=eff_mcp_proxy_path)

    # Attach engines, routers & helpers on app.state for clean composition by commercial extensions
    app.state.decider_engine = decider_engine
    app.state.judge_engine = judge_engine
    app.state.guard_engine = guard_engine
    app.state.judged_engine = judged_engine
    app.state.calibrator = effective_calibrator
    app.state.ranker_engine = ranker_engine
    app.state.moderation_adapter = moderation_adapter
    app.state.model_router = active_model_router
    app.state.tool_router = active_tool_router
    app.state.agent_router = active_agent_router
    app.state.schema_pin_guard = active_schema_pin_guard
    app.state.grpc_sidecar = grpc_sidecar
    app.state.mcp_proxy = active_mcp_proxy
    app.state.tree_engine = tree_engine
    app.state.audit_sink = resolved_audit_sink
    app.state.preset_judges = preset_judge_instances
    app.state.metrics = metrics
    app.state.hardware_profile = hw_profile
    app.state.text_only = text_only
    app.state.enforce_policy_floors = enforce_policy_floors
    app.state.max_concurrency = eff_max_concurrency

    return app
