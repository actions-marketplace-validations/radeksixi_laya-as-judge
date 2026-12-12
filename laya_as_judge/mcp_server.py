"""Zero-dependency Model Context Protocol (MCP) stdio JSON-RPC 2.0 server for `laya-as-judge`.

Exposes `laya-as-judge`'s zero-output-token Decision, Judge (incl. `redteam`), Hybrid Judged-Decision
(`ActionGate` with server-enforced policy floors & `--rules-file` hot-reload), Moderation, Rerank,
and Calibrated Tool/Model Routing engines directly as standard MCP tools so any MCP client
(Claude Desktop, Cursor, Windsurf, VS Code, LangGraph, FastMCP) can invoke them via:

    uvx laya-as-judge mcp
    # or with local neural servers ($0 cloud) & sixi-scanner rules:
    laya-judge mcp --profile rtx-16gb --tier1-url http://127.0.0.1:8080 --tier2-url http://127.0.0.1:8081 --rules-file rules.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Union

from .dropins import CandidateRankerEngine, ModerationAdapter
from .engine.base import BaseDecisionEngine
from .engine.http_systemone_backend import normalize_decision_questions
from .integrations.sixi_scanner import load_sixi_scanner_rules
from .judged_decision import (
    DEFAULT_SECURITY_POLICY_RULES,
    AuditLogSink,
    AuditPolicy,
    JudgedDecisionEngine,
)
from .judges import (
    AgentTrajectoryJudge,
    AnswerRelevanceJudge,
    FaithfulnessJudge,
    InstructionAdherenceJudge,
    PairwiseComparisonJudge,
    RedTeamVerdictJudge,
    SafetyGuardJudge,
)
from .model_router import ModelRouter
from .profiles import build_local_profile_engines
from .server import _pack_wire_answer, enforce_judged_policy_floors
from .tool_router import ToolRouter

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

_PRESET_JUDGES = {
    "faithfulness": FaithfulnessJudge,
    "relevance": AnswerRelevanceJudge,
    "instruction": InstructionAdherenceJudge,
    "safety": SafetyGuardJudge,
    "pairwise": PairwiseComparisonJudge,
    "agent": AgentTrajectoryJudge,
    "trajectory": AgentTrajectoryJudge,
    "redteam": RedTeamVerdictJudge,
}


def mcp_tool_definitions() -> List[Dict[str, Any]]:
    """Return MCP `tools/list` schema descriptors for all 7 zero-output-token Laya tools."""
    return [
        {
            "name": "laya_decide",
            "description": (
                "Evaluate typed decision questions (noul/bool, choice, score) over a state with zero output tokens, "
                "calibrated probability simplices, and preserved conformal/routing metadata."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "state": {"description": "Text or JSON object representing the context to evaluate."},
                    "questions": {
                        "type": "object",
                        "description": "Mapping of question_id -> {type: 'noul'|'choice'|'score', instructions, criteria}.",
                    },
                },
                "required": ["state", "questions"],
            },
        },
        {
            "name": "laya_judge",
            "description": (
                "Run a built-in zero-output-token evaluation preset (faithfulness, safety, relevance, "
                "instruction, pairwise, agent/trajectory, redteam) over an input state."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "judge": {
                        "type": "string",
                        "enum": list(_PRESET_JUDGES.keys()),
                        "default": "safety",
                        "description": "Built-in judge preset name.",
                    },
                    "state": {"description": "Input text or structured dict for the judge preset."},
                    "explain": {
                        "type": "string",
                        "enum": ["never", "on_fail", "on_uncertain", "always"],
                        "default": "never",
                        "description": "Optional explanation mode.",
                    },
                },
                "required": ["state"],
            },
        },
        {
            "name": "laya_judged_decision",
            "description": (
                "Hybrid governance gate (Decide -> Orthogonal Judge -> Deterministic Policy Rules) returning "
                "an explicit 4-way ActionGate (commit, fallback, abstain, block) and JSON audit_trace. "
                "Server-enforced policy floors block caller downgrade attempts."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "state": {"description": "Agent state or user request to decide and audit."},
                    "questions": {"type": "object", "description": "Typed operational decision questions."},
                    "high_stakes_actions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Action labels that force orthogonal judge auditing (unioned with server-locked actions).",
                    },
                    "fallback_map": {
                        "type": "object",
                        "description": "Optional safe substitute mapping (e.g. {'issue_refund': 'request_more_info'}).",
                    },
                    "audit_policy": {
                        "type": "string",
                        "enum": ["on_high_stakes", "always", "on_uncertain"],
                        "default": "on_high_stakes",
                    },
                    "min_top1_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "min_margin": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "cross_verify": {"type": "boolean"},
                },
                "required": ["state", "questions"],
            },
        },
        {
            "name": "laya_moderate",
            "description": (
                "OpenAI-compatible multi-category content moderation with deterministic prompt-injection "
                "and spoofed-audit detection (zero output tokens)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": {"description": "Single string or array of strings to moderate."},
                },
                "required": ["input"],
            },
        },
        {
            "name": "laya_rerank",
            "description": "Zero-output-token RAG document reranker returning documents sorted by relevance_score.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "documents": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Candidate documents to rank.",
                    },
                    "top_n": {"type": "integer", "minimum": 1, "description": "Optional top-N cutoff."},
                },
                "required": ["query", "documents"],
            },
        },
        {
            "name": "laya_route_tools",
            "description": (
                "3-stage Retrieve-then-Decide MCP tool router (RBAC/allowlist filter -> BM25 shortlist -> "
                "calibrated selection + ABSTAIN) supporting eager, defer_loading, and SEP-1821 output modes."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User query or agent task intent."},
                    "tools": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Candidate MCP tool definitions ({name, description, inputSchema/input_schema, ...}).",
                    },
                    "top_k": {"type": "integer", "minimum": 1, "default": 5},
                    "mode": {
                        "type": "string",
                        "enum": ["eager", "deferred", "defer_loading", "sep_1821"],
                        "default": "eager",
                    },
                    "user_scopes": {"type": "array", "items": {"type": "string"}},
                    "allowlist": {"type": "array", "items": {"type": "string"}},
                    "denylist": {"type": "array", "items": {"type": "string"}},
                    "min_relevance_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["query", "tools"],
            },
        },
        {
            "name": "laya_route_model",
            "description": (
                "Calibrated in-gateway LLM selector (Pareto cost/latency/SLO + LinUCB bandit + primal-dual "
                "budget pacer + reasoning_effort selection + ActionGate safety check)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User prompt or task to route to the optimal LLM."},
                    "input_tokens": {"type": "integer", "minimum": 0},
                    "expected_output_tokens": {"type": "integer", "minimum": 0},
                    "requires_tools": {"type": "boolean", "default": False},
                    "requires_vision": {"type": "boolean", "default": False},
                    "required_capabilities": {"type": "array", "items": {"type": "string"}},
                    "allowed_models": {"type": "array", "items": {"type": "string"}},
                    "excluded_models": {"type": "array", "items": {"type": "string"}},
                    "latency_slo_ms": {"type": "number"},
                    "max_cost_usd": {"type": "number"},
                    "shadow_mode": {"type": "boolean"},
                },
                "required": ["query"],
            },
        },
    ]


class LayaMCPServer:
    """In-process MCP JSON-RPC 2.0 dispatcher backed by any `laya-as-judge` engine profile."""

    def __init__(
        self,
        *,
        profile: str = "emulator",
        decider_engine: Optional[BaseDecisionEngine] = None,
        judge_engine: Optional[BaseDecisionEngine] = None,
        tier1_url: Optional[str] = None,
        tier2_url: Optional[str] = None,
        fallback_to_emulator: bool = True,
        rules_file: Optional[str] = None,
        auto_reload_rules: bool = True,
        policy_rules: Optional[Sequence[Any]] = None,
        enable_default_security_rules: bool = True,
        default_audit_policy: Union[str, AuditPolicy] = AuditPolicy.ON_HIGH_STAKES,
        enforce_policy_floors: bool = True,
        min_audit_policy: Optional[Union[str, AuditPolicy]] = None,
        floor_min_top1_prob: Optional[float] = None,
        floor_min_margin: Optional[float] = None,
        locked_high_stakes_actions: Optional[Sequence[str]] = None,
        require_cross_verify: bool = False,
        audit_log_path: Optional[Union[str, Path]] = None,
        audit_hmac_key: Optional[Union[str, bytes]] = None,
        audit_sink: Optional[Any] = None,
        model_router: Optional[ModelRouter] = None,
        tool_router: Optional[ToolRouter] = None,
    ):
        if decider_engine is None:
            decider, judge_eng, guard_eng, hw = build_local_profile_engines(
                profile_name=profile,
                tier1_url=tier1_url,
                tier2_url=tier2_url,
                fallback_to_emulator=fallback_to_emulator,
            )
            self.decider_engine = decider
            self.judge_engine = judge_engine or judge_eng
            self.guard_engine = guard_eng
            self.profile_name = hw.name
        else:
            self.decider_engine = decider_engine
            self.judge_engine = judge_engine or decider_engine
            self.guard_engine = None
            self.profile_name = profile

        resolved_audit_sink = audit_sink
        if resolved_audit_sink is None and (audit_log_path is not None or audit_hmac_key is not None):
            resolved_audit_sink = AuditLogSink(path=audit_log_path, hmac_key=audit_hmac_key)
        self.audit_sink = resolved_audit_sink

        parsed_default = (
            default_audit_policy
            if isinstance(default_audit_policy, AuditPolicy)
            else AuditPolicy(str(default_audit_policy).strip().lower())
        )
        self.enforce_policy_floors = bool(enforce_policy_floors)
        self.server_min_audit_policy = (
            (
                min_audit_policy
                if isinstance(min_audit_policy, AuditPolicy)
                else AuditPolicy(str(min_audit_policy).strip().lower())
            )
            if min_audit_policy is not None
            else parsed_default
        )
        self.server_locked_high_stakes = tuple(str(x) for x in (locked_high_stakes_actions or []) if str(x))
        self.server_require_cross_verify = bool(require_cross_verify)

        self._base_custom_rules = list(policy_rules or [])
        self._base_effective_rules = (
            list(DEFAULT_SECURITY_POLICY_RULES) if enable_default_security_rules else []
        ) + list(self._base_custom_rules)
        self._rules_lock = threading.RLock()
        self.rules_file: Optional[str] = str(rules_file) if rules_file else None
        self.auto_reload_rules = bool(auto_reload_rules)
        self._rules_mtime_ns: Optional[int] = None
        self.sixi_rules_loaded: int = 0

        self.judged_engine = JudgedDecisionEngine(
            decider_engine=self.decider_engine,
            judge_engine=self.judge_engine,
            guard_engine=self.guard_engine,
            audit_policy=parsed_default,
            high_stakes_actions=self.server_locked_high_stakes if self.server_locked_high_stakes else None,
            cross_verify=self.server_require_cross_verify,
            policy_rules=self._base_custom_rules,
            enable_default_security_rules=enable_default_security_rules,
            audit_sink=self.audit_sink,
        )
        self.server_floor_min_top1_prob = (
            float(floor_min_top1_prob)
            if floor_min_top1_prob is not None
            else float(self.judged_engine.min_top1_prob)
        )
        self.server_floor_min_margin = (
            float(floor_min_margin)
            if floor_min_margin is not None
            else float(self.judged_engine.min_margin)
        )

        if self.rules_file:
            self.reload_rules(force=True)

        self.moderation = ModerationAdapter(engine=self.judge_engine)
        self.ranker = CandidateRankerEngine(engine=self.judge_engine)
        self.tool_router = tool_router or ToolRouter(engine=self.decider_engine)
        self.model_router = model_router or ModelRouter(engine=self.decider_engine)
        self.preset_judges = {k: cls(engine=self.judge_engine) for k, cls in _PRESET_JUDGES.items()}

    def reload_rules(self, *, force: bool = False) -> int:
        """Load or hot-reload deterministic `sixi-scanner` rules from `self.rules_file`."""
        with self._rules_lock:
            if not self.rules_file:
                return self.sixi_rules_loaded
            p = Path(self.rules_file).expanduser()
            if not p.exists():
                if force:
                    raise FileNotFoundError(f"Rules file not found: {p}")
                return self.sixi_rules_loaded
            mtime_ns = p.stat().st_mtime_ns
            if not force and self._rules_mtime_ns == mtime_ns:
                return self.sixi_rules_loaded
            pack = load_sixi_scanner_rules(p)
            self.judged_engine.policy_rules = list(self._base_effective_rules) + list(pack.policy_rules())
            self._rules_mtime_ns = mtime_ns
            self.sixi_rules_loaded = len(pack.rules)
            return self.sixi_rules_loaded

    def _dispatch_tool(self, name: str, arguments: Mapping[str, Any]) -> Dict[str, Any]:
        if name == "laya_decide":
            raw_types = {
                qid: (qspec.get("type") if isinstance(qspec, Mapping) else None)
                for qid, qspec in arguments["questions"].items()
            }
            norm_q = normalize_decision_questions(arguments["questions"])
            raw = self.decider_engine.predict(arguments["state"], norm_q)
            answers: Dict[str, Any] = {}
            for qid, qspec in norm_q.items():
                raw_ans = (raw.get("answers") or {}).get(qid, {})
                answers[qid] = _pack_wire_answer(
                    raw_ans,
                    qspec,
                    include_bool_alias=True,
                    raw_type=raw_types.get(qid),
                )
            return {
                "model": raw.get("model", self.decider_engine.model_id),
                "answers": answers,
                "usage": {"input_tokens": int((raw.get("usage") or {}).get("input_tokens", 0)), "output_tokens": 0},
            }

        if name == "laya_judge":
            key = str(arguments.get("judge", "safety")).strip().lower()
            if key not in self.preset_judges:
                raise ValueError(f"Unknown judge preset '{key}'. Expected one of: {', '.join(self.preset_judges)}")
            state = arguments["state"]
            if not isinstance(state, dict):
                state = {"text": str(state)}
            explain_mode = str(arguments.get("explain", "never"))
            report = self.preset_judges[key].evaluate(state, explain=explain_mode)
            payload = report.to_dict()
            payload["passed"] = report.passed
            return payload

        if name == "laya_judged_decision":
            if self.auto_reload_rules and self.rules_file:
                self.reload_rules(force=False)
            norm_q = normalize_decision_questions(arguments["questions"])
            eff_policy, eff_hs, eff_top1, eff_margin, eff_cv, clamped = enforce_judged_policy_floors(
                enforce=self.enforce_policy_floors,
                server_min_audit_policy=self.server_min_audit_policy,
                server_floor_min_top1_prob=self.server_floor_min_top1_prob,
                server_floor_min_margin=self.server_floor_min_margin,
                server_locked_high_stakes=self.server_locked_high_stakes,
                server_require_cross_verify=self.server_require_cross_verify,
                default_audit_policy=self.judged_engine.audit_policy,
                default_min_top1_prob=self.judged_engine.min_top1_prob,
                default_min_margin=self.judged_engine.min_margin,
                default_cross_verify=self.judged_engine.cross_verify,
                req_audit_policy=arguments.get("audit_policy"),
                req_high_stakes_actions=arguments.get("high_stakes_actions"),
                req_min_top1_prob=arguments.get("min_top1_prob"),
                req_min_margin=arguments.get("min_margin"),
                req_cross_verify=arguments.get("cross_verify"),
            )
            meta: Dict[str, Any] = {}
            if clamped:
                meta["policy_floor_clamped"] = clamped
            rep = self.judged_engine.evaluate(
                arguments["state"],
                norm_q,
                audit_policy=eff_policy,
                high_stakes_actions=eff_hs,
                fallback_map=arguments.get("fallback_map"),
                min_top1_prob=eff_top1,
                min_margin=eff_margin,
                cross_verify=eff_cv,
                metadata=meta,
            )
            return rep.to_dict()

        if name == "laya_moderate":
            return self.moderation.moderate(arguments["input"])

        if name == "laya_rerank":
            return self.ranker.rerank(
                query=str(arguments["query"]),
                documents=list(arguments["documents"]),
                top_n=arguments.get("top_n"),
                return_documents=True,
            )

        if name == "laya_route_tools":
            raw_mode = str(arguments.get("mode", "eager")).strip().lower()
            eff_mode = "deferred" if raw_mode in ("deferred", "defer_loading", "sep_1821") else raw_mode
            res = self.tool_router.route(
                query=str(arguments["query"]),
                tools=list(arguments["tools"]),
                top_k=int(arguments.get("top_k", 5)),
                user_scopes=arguments.get("user_scopes"),
                mode=eff_mode,
                allowlist=arguments.get("allowlist"),
                denylist=arguments.get("denylist"),
                min_relevance_prob=arguments.get("min_relevance_prob"),
            )
            return res.to_dict()

        if name == "laya_route_model":
            res = self.model_router.route(
                query=str(arguments["query"]),
                input_tokens=arguments.get("input_tokens"),
                expected_output_tokens=arguments.get("expected_output_tokens"),
                requires_tools=bool(arguments.get("requires_tools", False)),
                requires_vision=bool(arguments.get("requires_vision", False)),
                required_capabilities=arguments.get("required_capabilities"),
                allowed_models=arguments.get("allowed_models"),
                excluded_models=arguments.get("excluded_models"),
                latency_slo_ms=arguments.get("latency_slo_ms"),
                max_cost_usd=arguments.get("max_cost_usd"),
                shadow_mode=arguments.get("shadow_mode"),
            )
            return res.to_dict()

        raise KeyError(f"Unknown MCP tool '{name}'")

    def handle_message(self, msg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request/notification dict; returns response dict or None for notifications."""
        from . import __version__

        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}

        # Notifications carry no id and expect no response
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[0]))
            proto = client_proto if client_proto in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "laya-as-judge", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": mcp_tool_definitions()}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            try:
                out = self._dispatch_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Run the blocking newline-delimited JSON-RPC 2.0 MCP stdio loop."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            if not isinstance(msg, dict):
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
