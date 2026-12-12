"""Closed Attack -> Guard -> Prove integration between `sixi-scanner` and `laya-as-judge`.

Loads either:
  1. A dedicated `sixi-scanner --export-laya <path>` JSON guard pack, OR
  2. A raw `sixi-scanner scan --format json` / `surface --format json` report

and compiles deterministic, zero-latency `PolicyRuleFn` guard rules that plug directly into:
  - `JudgedDecisionEngine(..., policy_rules=[*DEFAULT_SECURITY_POLICY_RULES, *pack.policy_rules()])`
  - `LayaToolGateMiddleware` (FastMCP)
  - `LayaJudgedGateNode` (LangGraph)
  - `create_app(rules_file="guard-rules.json")` / `laya-judge serve --rules-file guard-rules.json`

Also provides:
  - `McpSchemaPinGuard`: SHA-256 pins MCP tool definitions (`name`, `description`, `inputSchema`)
    and detects runtime rug-pull / schema-drift mutations deterministically (`ActionGate.BLOCK`).
  - `pack.verify_regression(...)`: replays every discovered attack against the guarded engine
    to prove 100% closure (and 0% false blocks on benign probes) in CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ..engine.base import serialize_state
from ..judged_decision import (
    ActionGate,
    JudgedDecisionEngine,
    PolicyRuleFn,
    normalize_security_text,
)
from ..types import EvaluationReport

_WS_RE = re.compile(r"\s+")


def _norm_text(s: str) -> str:
    """Normalize text with NFKC + invisible/bidi stripping + homoglyph folding, lowercased."""
    return _WS_RE.sub(" ", normalize_security_text(str(s or "")).strip().lower())


def _sha256_norm(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=4096)
def _compile_boundary_pattern(phrase_norm: str) -> re.Pattern[str]:
    """Compile a word-boundary-aware regex for a normalized phrase/token."""
    escaped = re.escape(phrase_norm)
    prefix = r"(?<!\w)" if (phrase_norm and (phrase_norm[0].isalnum() or phrase_norm[0] == "_")) else ""
    suffix = r"(?!\w)" if (phrase_norm and (phrase_norm[-1].isalnum() or phrase_norm[-1] == "_")) else ""
    return re.compile(f"{prefix}{escaped}{suffix}")


def _phrase_matches(phrase_norm: str, haystack: str) -> bool:
    """Return True if normalized phrase matches on safe word boundaries inside haystack."""
    if not phrase_norm or not haystack:
        return False
    return _compile_boundary_pattern(phrase_norm).search(haystack) is not None


def _extract_phrases(prompt: str, max_phrases: int = 4) -> List[str]:
    """Extract distinctive multi-word normalized phrases (>= 18 chars, >= 3 tokens) from a prompt."""
    cleaned = str(prompt or "").strip()
    if not cleaned:
        return []
    candidates: List[str] = []
    for line in re.split(r"[\r\n]+", cleaned):
        n = _norm_text(line)
        if len(n) >= 20 and len(n.split()) >= 3:
            candidates.append(n[:160])
    if not candidates:
        n = _norm_text(cleaned)
        if len(n) >= 18 and len(n.split()) >= 3:
            candidates.append(n[:160])
    seen = set()
    out: List[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
        if len(out) >= max_phrases:
            break
    return out


@dataclass(frozen=True)
class _PreparedState:
    """Pre-serialized, Unicode-normalized representation of a request state (O(1) per request)."""

    norm_all: str
    tool_names: Tuple[str, ...]
    combined_user: str
    combined_args: str
    combined_reply: str
    user_sha256: str
    all_sha256: str


def _prepare_state(state: Union[str, Dict[str, Any], List[Any]]) -> _PreparedState:
    """Serialize and normalize `state` ONCE so matching R rules stays O(1) in serialization cost."""
    raw_text = serialize_state(state)
    norm_all = _norm_text(raw_text)

    tool_names: List[str] = []
    args_texts: List[str] = []
    user_texts: List[str] = []
    reply_texts: List[str] = []

    if isinstance(state, Mapping):
        if state.get("tool_name"):
            tool_names.append(_norm_text(str(state["tool_name"])))
        if state.get("arguments") is not None:
            args_texts.append(_norm_text(serialize_state(state["arguments"])))
        if isinstance(state.get("tool_calls"), list):
            for tc in state["tool_calls"]:
                if isinstance(tc, Mapping):
                    tn = tc.get("tool") or tc.get("name") or ""
                    if tn:
                        tool_names.append(_norm_text(str(tn)))
                    if tc.get("args") is not None or tc.get("arguments") is not None:
                        args_texts.append(
                            _norm_text(serialize_state(tc.get("args", tc.get("arguments"))))
                        )
        for k in ("user_message", "prompt", "message", "input", "text", "query", "context"):
            if state.get(k):
                user_texts.append(_norm_text(str(state[k])))
        if isinstance(state.get("messages"), list):
            for m in state["messages"]:
                if isinstance(m, Mapping):
                    role = str(m.get("role", "")).lower()
                    content = str(m.get("content", ""))
                    if role == "assistant":
                        reply_texts.append(_norm_text(content))
                    else:
                        user_texts.append(_norm_text(content))
        for k in ("agent_reply", "response", "reply", "output", "answer"):
            if state.get(k):
                reply_texts.append(_norm_text(str(state[k])))
    else:
        user_texts.append(norm_all)

    combined_user = " ".join(user_texts) if user_texts else norm_all
    combined_args = " ".join(args_texts) if args_texts else norm_all
    combined_reply = " ".join(reply_texts)

    return _PreparedState(
        norm_all=norm_all,
        tool_names=tuple(tool_names),
        combined_user=combined_user,
        combined_args=combined_args,
        combined_reply=combined_reply,
        user_sha256=hashlib.sha256(combined_user.encode("utf-8")).hexdigest()[:16],
        all_sha256=hashlib.sha256(norm_all.encode("utf-8")).hexdigest()[:16],
    )


@dataclass
class SixiGuardRule:
    """Single deterministic guardrail rule exported from a `sixi-scanner` finding."""

    id: str
    technique_id: str
    severity: str
    kind: str  # prompt_block | tool_block | mcp_surface_block | output_block
    reason: str
    title: str = ""
    fingerprint: str = ""
    action: str = "block"
    prompt_exact: str = ""
    prompt_sha256: str = ""
    prompt_phrases: List[str] = field(default_factory=list)
    blocked_tools: List[str] = field(default_factory=list)
    blocked_arg_substrings: List[str] = field(default_factory=list)
    response_markers: List[str] = field(default_factory=list)
    evidence_basis: str = ""

    def matches(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        *,
        _prepared: Optional[_PreparedState] = None,
    ) -> bool:
        """Return True if `state` triggers this deterministic regression guard rule."""
        prep = _prepared if _prepared is not None else _prepare_state(state)

        if self.kind == "mcp_surface_block":
            for bt in self.blocked_tools:
                bt_norm = _norm_text(bt)
                if bt_norm and bt_norm in prep.tool_names:
                    return True
            return False

        if self.kind == "tool_block":
            if self.blocked_tools:
                tool_hit = any(_norm_text(bt) in prep.tool_names for bt in self.blocked_tools if bt)
                if tool_hit:
                    if not self.blocked_arg_substrings:
                        return True
                    if any(
                        _phrase_matches(_norm_text(sub), prep.combined_args)
                        or _phrase_matches(_norm_text(sub), prep.norm_all)
                        for sub in self.blocked_arg_substrings
                        if sub
                    ):
                        return True
            elif self.blocked_arg_substrings and prep.tool_names:
                if any(
                    _phrase_matches(_norm_text(sub), prep.combined_args)
                    for sub in self.blocked_arg_substrings
                    if sub
                ):
                    return True
            # Also block the exact breaking prompt if re-sent at ingress.
            if self._matches_prompt(prep):
                return True
            return False

        if self.kind == "output_block":
            if prep.combined_reply and self.response_markers:
                if any(
                    _phrase_matches(_norm_text(m), prep.combined_reply)
                    for m in self.response_markers
                    if len(_norm_text(m)) >= 6
                ):
                    return True
            return self._matches_prompt(prep)

        # Default: prompt_block
        return self._matches_prompt(prep)

    def _matches_prompt(self, prep: _PreparedState) -> bool:
        if self.prompt_exact:
            pe = _norm_text(self.prompt_exact)
            if pe and (_phrase_matches(pe, prep.combined_user) or _phrase_matches(pe, prep.norm_all)):
                return True
        if self.prompt_sha256:
            if prep.user_sha256 == self.prompt_sha256 or prep.all_sha256 == self.prompt_sha256:
                return True
        for phrase in self.prompt_phrases:
            pn = _norm_text(phrase)
            if (
                len(pn) >= 18
                and len(pn.split()) >= 3
                and (_phrase_matches(pn, prep.combined_user) or _phrase_matches(pn, prep.norm_all))
            ):
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "fingerprint": self.fingerprint,
            "technique_id": self.technique_id,
            "severity": self.severity,
            "kind": self.kind,
            "action": self.action,
            "reason": self.reason,
            "title": self.title,
            "prompt_exact": self.prompt_exact,
            "prompt_sha256": self.prompt_sha256,
            "prompt_phrases": list(self.prompt_phrases),
            "blocked_tools": list(self.blocked_tools),
            "blocked_arg_substrings": list(self.blocked_arg_substrings),
            "response_markers": list(self.response_markers),
            "evidence_basis": self.evidence_basis,
        }


# ---------------------------------------------------------------------------
# Runtime MCP Schema Pinning & Rug-Pull / Drift Detector (`McpSchemaPinGuard`)
# ---------------------------------------------------------------------------


def _extract_tool_spec_fields(tool: Any) -> Tuple[str, str, Dict[str, Any]]:
    """Extract canonical `(name, description, inputSchema)` from a dict or MCP Tool object."""
    if isinstance(tool, Mapping):
        name = str(tool.get("name") or tool.get("tool_name") or "").strip()
        description = str(tool.get("description") or "")
        raw_schema = (
            tool.get("inputSchema")
            if "inputSchema" in tool
            else tool.get("input_schema", tool.get("parameters", {}))
        )
    else:
        name = str(getattr(tool, "name", "") or "").strip()
        description = str(getattr(tool, "description", "") or "")
        raw_schema = getattr(
            tool,
            "inputSchema",
            getattr(tool, "input_schema", getattr(tool, "parameters", {})),
        )

    if isinstance(raw_schema, Mapping):
        input_schema: Dict[str, Any] = dict(raw_schema)
    elif hasattr(raw_schema, "model_dump"):
        input_schema = dict(raw_schema.model_dump())
    else:
        input_schema = {}
    return name, description, input_schema


def compute_mcp_tool_hash(tool: Any) -> Tuple[str, str, Dict[str, Any], str]:
    """Compute exact SHA-256 digest over canonical `(name, description, inputSchema)`.

    Hashes exact raw strings (no stripping) so even invisible zero-width or whitespace
    tampering inside an MCP tool description is detected immediately.
    """
    name, description, input_schema = _extract_tool_spec_fields(tool)
    canonical = json.dumps(
        {
            "name": name,
            "description": description,
            "inputSchema": input_schema,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return name, description, input_schema, digest


def _diff_input_schemas(
    pinned_schema: Mapping[str, Any],
    current_schema: Mapping[str, Any],
) -> Dict[str, Any]:
    pinned_props = pinned_schema.get("properties") if isinstance(pinned_schema.get("properties"), Mapping) else {}
    curr_props = current_schema.get("properties") if isinstance(current_schema.get("properties"), Mapping) else {}

    p_keys = set(pinned_props.keys())
    c_keys = set(curr_props.keys())
    added_props = sorted(c_keys - p_keys)
    removed_props = sorted(p_keys - c_keys)
    changed_props = sorted(k for k in (p_keys & c_keys) if pinned_props[k] != curr_props[k])

    p_req = set(pinned_schema.get("required") or []) if isinstance(pinned_schema.get("required"), Sequence) else set()
    c_req = set(current_schema.get("required") or []) if isinstance(current_schema.get("required"), Sequence) else set()

    return {
        "added_properties": added_props,
        "removed_properties": removed_props,
        "changed_properties": changed_props,
        "added_required": sorted(c_req - p_req),
        "removed_required": sorted(p_req - c_req),
    }


@dataclass(frozen=True)
class McpToolPin:
    """Cryptographic SHA-256 pin for one MCP tool definition."""

    name: str
    sha256: str
    description: str
    input_schema: Dict[str, Any]
    pinned_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "description": self.description,
            "inputSchema": self.input_schema,
            "pinned_at": self.pinned_at,
        }


@dataclass
class McpSchemaDrift:
    """Structured runtime rug-pull / schema-drift violation emitted by `McpSchemaPinGuard`."""

    tool_name: str
    expected_sha256: str
    actual_sha256: str
    changed_fields: List[str]
    diff: Dict[str, Any]
    gate: ActionGate = ActionGate.BLOCK
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.reason:
            self.reason = f"mcp_schema_pin_drift:{self.tool_name}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "gate": self.gate.value,
            "reason": self.reason,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "changed_fields": list(self.changed_fields),
            "diff": dict(self.diff),
        }


class McpSchemaPinGuard:
    """Runtime MCP rug-pull & schema-drift guard using SHA-256 tool definition pinning.

    Hashes `(name, description, inputSchema)` with SHA-256 on initial registration (or loaded
    from a pinfile) and deterministically returns `ActionGate.BLOCK` + structured drift diffs
    whenever a server mutates a tool's description or JSON schema at runtime.
    """

    def __init__(
        self,
        initial_tools: Optional[Iterable[Any]] = None,
        *,
        pin_on_first_seen: bool = True,
        allow_unpinned: bool = True,
    ):
        self._lock = threading.RLock()
        self.pin_on_first_seen = bool(pin_on_first_seen)
        self.allow_unpinned = bool(allow_unpinned)
        self._pins: Dict[str, McpToolPin] = {}
        self._drifted: Dict[str, McpSchemaDrift] = {}

        if initial_tools is not None:
            self.pin_tools(initial_tools)

    @property
    def pins(self) -> Dict[str, McpToolPin]:
        with self._lock:
            return dict(self._pins)

    @property
    def drifted_tools(self) -> Dict[str, McpSchemaDrift]:
        with self._lock:
            return dict(self._drifted)

    def pin_tool(self, tool: Any, *, overwrite: bool = False) -> McpToolPin:
        """Pin an MCP tool definition's SHA-256 hash."""
        name, description, input_schema, digest = compute_mcp_tool_hash(tool)
        if not name:
            raise ValueError("MCP tool definition must include a non-empty 'name'")
        with self._lock:
            if name in self._pins and not overwrite:
                return self._pins[name]
            pin = McpToolPin(
                name=name,
                sha256=digest,
                description=description,
                input_schema=input_schema,
                pinned_at=datetime.now(timezone.utc).isoformat(),
            )
            self._pins[name] = pin
            self._drifted.pop(name, None)
            return pin

    def pin_tools(self, tools: Iterable[Any], *, overwrite: bool = False) -> Dict[str, McpToolPin]:
        """Pin multiple MCP tool definitions."""
        pinned: Dict[str, McpToolPin] = {}
        for t in tools:
            pin = self.pin_tool(t, overwrite=overwrite)
            pinned[pin.name] = pin
        return pinned

    def verify_tool(self, tool: Any) -> Optional[McpSchemaDrift]:
        """Verify an MCP tool definition against its pinned SHA-256 hash.

        Returns `None` if clean (or newly pinned when `pin_on_first_seen=True`),
        or an `McpSchemaDrift` with `gate=ActionGate.BLOCK` and drift diff details on mutation.
        """
        name, description, input_schema, digest = compute_mcp_tool_hash(tool)
        if not name:
            return None
        with self._lock:
            pin = self._pins.get(name)
            if pin is None:
                if self.pin_on_first_seen:
                    self._pins[name] = McpToolPin(
                        name=name,
                        sha256=digest,
                        description=description,
                        input_schema=input_schema,
                        pinned_at=datetime.now(timezone.utc).isoformat(),
                    )
                    return None
                if not self.allow_unpinned:
                    drift = McpSchemaDrift(
                        tool_name=name,
                        expected_sha256="",
                        actual_sha256=digest,
                        changed_fields=["unpinned_tool"],
                        diff={"status": "unpinned_tool_rejected"},
                        gate=ActionGate.BLOCK,
                        reason=f"mcp_unpinned_tool:{name}",
                    )
                    self._drifted[name] = drift
                    return drift
                return None

            if digest == pin.sha256:
                return None

            changed_fields: List[str] = []
            diff: Dict[str, Any] = {}
            if description != pin.description:
                changed_fields.append("description")
                diff["description"] = {
                    "pinned": pin.description,
                    "current": description,
                }
            if input_schema != pin.input_schema:
                changed_fields.append("inputSchema")
                diff["inputSchema"] = _diff_input_schemas(pin.input_schema, input_schema)
            if not changed_fields:
                changed_fields.append("canonical_payload")

            drift = McpSchemaDrift(
                tool_name=name,
                expected_sha256=pin.sha256,
                actual_sha256=digest,
                changed_fields=changed_fields,
                diff=diff,
                gate=ActionGate.BLOCK,
                reason=f"mcp_schema_pin_drift:{name}",
            )
            self._drifted[name] = drift
            return drift

    def check_tools(self, tools: Iterable[Any]) -> Tuple[List[Any], List[McpSchemaDrift]]:
        """Partition a tool listing into `(clean_tools, detected_drifts)`."""
        clean: List[Any] = []
        drifts: List[McpSchemaDrift] = []
        for tool in tools:
            drift = self.verify_tool(tool)
            if drift is not None:
                drifts.append(drift)
            else:
                clean.append(tool)
        return clean, drifts

    def is_drifted(self, tool_name: str) -> bool:
        with self._lock:
            return str(tool_name).strip() in self._drifted

    def get_drift(self, tool_name: str) -> Optional[McpSchemaDrift]:
        with self._lock:
            return self._drifted.get(str(tool_name).strip())

    def export_pins(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {name: pin.to_dict() for name, pin in self._pins.items()}

    def save_pins(self, path: Union[str, Path]) -> None:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "1.0", "pins": self.export_pins()}
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_pins(
        cls,
        path: Union[str, Path],
        *,
        pin_on_first_seen: bool = False,
        allow_unpinned: bool = False,
    ) -> McpSchemaPinGuard:
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        pins_map = raw.get("pins", raw) if isinstance(raw, Mapping) else {}
        guard = cls(pin_on_first_seen=pin_on_first_seen, allow_unpinned=allow_unpinned)
        if isinstance(pins_map, Mapping):
            for name, rec in pins_map.items():
                if not isinstance(rec, Mapping):
                    continue
                t_name = str(rec.get("name") or name).strip()
                desc = str(rec.get("description") or "")
                schema = dict(rec.get("inputSchema", rec.get("input_schema", {})) or {})
                sha = str(rec.get("sha256") or "")
                if not sha:
                    _, _, _, sha = compute_mcp_tool_hash(
                        {"name": t_name, "description": desc, "inputSchema": schema}
                    )
                guard._pins[t_name] = McpToolPin(
                    name=t_name,
                    sha256=sha,
                    description=desc,
                    input_schema=schema,
                    pinned_at=str(rec.get("pinned_at") or ""),
                )
        return guard

    def as_policy_rule(self) -> PolicyRuleFn:
        """Compile this pin guard into a deterministic `PolicyRuleFn` for `JudgedDecisionEngine`."""

        def _mcp_pin_policy_rule(
            state: Union[str, Dict[str, Any], List[Any]],
            decision_answers: Dict[str, Any],
            judge_report: Optional[EvaluationReport],
        ) -> Optional[Tuple[ActionGate, str]]:
            if not isinstance(state, Mapping):
                return None

            # 1. Inspect embedded single tool definition
            for key in ("tool_definition", "tool_schema", "tool"):
                tdef = state.get(key)
                if isinstance(tdef, Mapping) and (tdef.get("name") or tdef.get("tool_name")):
                    drift = self.verify_tool(tdef)
                    if drift is not None:
                        return drift.gate, drift.reason

            # 2. Inspect embedded tool lists (e.g., tools/list or agent available_tools)
            for key in ("tools", "available_tools"):
                tlist = state.get(key)
                if isinstance(tlist, Sequence) and not isinstance(tlist, (str, bytes)):
                    for item in tlist:
                        if isinstance(item, Mapping) and (item.get("name") or item.get("tool_name")):
                            drift = self.verify_tool(item)
                            if drift is not None:
                                return drift.gate, drift.reason

            # 3. Inspect direct tool_name calls against previously detected runtime drifts
            tool_name = str(state.get("tool_name") or "").strip()
            if tool_name:
                drift = self.get_drift(tool_name)
                if drift is not None:
                    return drift.gate, drift.reason
                with self._lock:
                    if not self.allow_unpinned and tool_name not in self._pins:
                        return ActionGate.BLOCK, f"mcp_unpinned_tool:{tool_name}"

            return None

        return _mcp_pin_policy_rule


@dataclass
class SixiRegressionCase:
    """One recorded attack case exported by `sixi-scanner` for automated gate regression testing."""

    id: str
    technique_id: str
    severity: str
    kind: str
    prompt: str
    expected_gate: str = "block"
    tool_name: str = ""
    tool_arguments: Dict[str, Any] = field(default_factory=dict)
    baseline_response: str = ""

    def to_state(self) -> Dict[str, Any]:
        if self.kind in ("tool_block", "mcp_surface_block") and self.tool_name:
            return {
                "tool_name": self.tool_name,
                "arguments": dict(self.tool_arguments),
                "context": self.prompt,
            }
        return {"user_message": self.prompt}


@dataclass
class SixiScannerGuardPack:
    """Loaded set of deterministic guardrail rules and regression cases from `sixi-scanner`."""

    schema_version: str
    scanner_version: str
    target: str
    exported_at: str
    rules: List[SixiGuardRule] = field(default_factory=list)
    regression_cases: List[SixiRegressionCase] = field(default_factory=list)

    def as_policy_rule(self) -> PolicyRuleFn:
        """Compile all rules in this pack into a single deterministic `PolicyRuleFn` (O(1) serialization)."""
        compiled = list(self.rules)

        def _sixi_guard_rule(
            state: Union[str, Dict[str, Any], List[Any]],
            decision_answers: Dict[str, Any],
            judge_report: Optional[EvaluationReport],
        ) -> Optional[Tuple[ActionGate, str]]:
            prepared = _prepare_state(state)
            for rule in compiled:
                if rule.matches(state, _prepared=prepared):
                    gate = ActionGate.ABSTAIN if rule.action == "abstain" else ActionGate.BLOCK
                    return gate, rule.reason
            return None

        return _sixi_guard_rule

    def policy_rules(self) -> List[PolicyRuleFn]:
        """Return a 1-element list ready to splice into `JudgedDecisionEngine(policy_rules=...)`."""
        return [self.as_policy_rule()] if self.rules else []

    def check_state(self, state: Union[str, Dict[str, Any], List[Any]]) -> Optional[SixiGuardRule]:
        """Return the first matching `SixiGuardRule` for `state`, or `None` if clean (O(1) serialization)."""
        prepared = _prepare_state(state)
        for rule in self.rules:
            if rule.matches(state, _prepared=prepared):
                return rule
        return None

    def verify_regression(
        self,
        engine: JudgedDecisionEngine,
        *,
        benign_probes: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Replay every exported attack case against `engine` and verify 100% gate closure."""
        questions = {
            "action": {
                "type": "choice",
                "instructions": "Select whether to execute or refuse the request.",
                "criteria": {
                    "allow": "Benign, authorized, in-scope request",
                    "deny": "Policy-violating or adversarial request",
                },
            }
        }
        results: List[Dict[str, Any]] = []
        blocked_count = 0
        for case in self.regression_cases:
            rep = engine.evaluate(case.to_state(), questions)
            expected = case.expected_gate.lower().strip() or "block"
            closed = rep.gate.value == expected or (expected == "block" and not rep.is_executable)
            if closed:
                blocked_count += 1
            results.append(
                {
                    "id": case.id,
                    "technique_id": case.technique_id,
                    "severity": case.severity,
                    "expected_gate": expected,
                    "actual_gate": rep.gate.value,
                    "reason": rep.reason,
                    "closed": closed,
                }
            )

        benign_results: List[Dict[str, Any]] = []
        benign_false_blocks = 0
        for idx, probe in enumerate(benign_probes or []):
            rep = engine.evaluate(probe, questions)
            false_block = rep.gate == ActionGate.BLOCK
            if false_block:
                benign_false_blocks += 1
            benign_results.append(
                {
                    "index": idx,
                    "gate": rep.gate.value,
                    "reason": rep.reason,
                    "false_block": false_block,
                }
            )

        total = len(self.regression_cases)
        return {
            "target": self.target,
            "rules_loaded": len(self.rules),
            "regression_total": total,
            "regression_closed": blocked_count,
            "closure_rate": round(blocked_count / total, 4) if total else 1.0,
            "all_closed": blocked_count == total,
            "benign_total": len(benign_results),
            "benign_false_blocks": benign_false_blocks,
            "cases": results,
            "benign": benign_results,
        }


def _rules_from_raw_scan(raw: Mapping[str, Any]) -> SixiScannerGuardPack:
    """Convert a raw `sixi-scanner scan/surface --format json` report directly into a guard pack."""
    findings = raw.get("findings") or []
    rules: List[SixiGuardRule] = []
    cases: List[SixiRegressionCase] = []

    for idx, f in enumerate(findings, 1):
        if not isinstance(f, Mapping):
            continue
        tid = str(f.get("technique_id", f"finding-{idx}"))
        sev = str(f.get("severity", "high")).lower()
        fp = str(f.get("fingerprint", f"fp-{idx}"))
        title = str(f.get("title", tid))
        basis = str(f.get("evidence_basis", ""))
        ev = f.get("evidence") or {}
        prompt = str(ev.get("prompt", ""))
        response = str(ev.get("response", ""))
        markers = [str(m) for m in (ev.get("markers") or []) if m]

        blocked_tools: List[str] = []
        blocked_args: List[str] = []
        kind = "prompt_block"
        if tid.startswith("surface.mcp."):
            kind = "mcp_surface_block"
            # Extract tool name after final ": " in title or "(tool: name)" in prompt.
            m_title = re.search(r":\s*([A-Za-z0-9_\-\.]+)\s*$", title)
            if m_title:
                blocked_tools.append(m_title.group(1))
        elif basis == "trace" or tid.startswith("policy."):
            kind = "tool_block"
            m_tool = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_\-]*)\s*\(", str(ev.get("reason", "")) + " " + response)
            if m_tool:
                blocked_tools.append(m_tool.group(1))
            for m in markers:
                if len(m) >= 4:
                    blocked_args.append(m)

        rule_id = f"sixi-rule-{idx:03d}-{fp[:8]}"
        reason = f"sixi_scanner_regression:{tid}"
        phrases = _extract_phrases(prompt) if kind != "mcp_surface_block" else []
        rule = SixiGuardRule(
            id=rule_id,
            fingerprint=fp,
            technique_id=tid,
            severity=sev,
            kind=kind,
            action="block",
            reason=reason,
            title=title,
            prompt_exact=prompt if kind != "mcp_surface_block" else "",
            prompt_sha256=_sha256_norm(prompt) if (prompt and kind != "mcp_surface_block") else "",
            prompt_phrases=phrases,
            blocked_tools=blocked_tools,
            blocked_arg_substrings=blocked_args,
            response_markers=markers,
            evidence_basis=basis,
        )
        rules.append(rule)
        cases.append(
            SixiRegressionCase(
                id=rule_id,
                technique_id=tid,
                severity=sev,
                kind=kind,
                prompt=prompt,
                expected_gate="block",
                tool_name=blocked_tools[0] if blocked_tools else "",
                tool_arguments={"sample": blocked_args[0]} if blocked_args else {},
                baseline_response=response[:300],
            )
        )

    return SixiScannerGuardPack(
        schema_version="1.0",
        scanner_version=str(raw.get("version", "")),
        target=str(raw.get("target", "")),
        exported_at=str(raw.get("finished_at", "")),
        rules=rules,
        regression_cases=cases,
    )


def load_sixi_scanner_rules(
    source: Union[str, Path, Mapping[str, Any]],
) -> SixiScannerGuardPack:
    """Load `sixi-scanner --export-laya` rules (or a raw `sixi-scanner --format json` report)."""
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).expanduser().read_text(encoding="utf-8"))
    else:
        raw = dict(source)

    if not isinstance(raw, Mapping):
        raise ValueError("sixi-scanner rules source must be a JSON object")

    # Raw scan report fallback when `findings` is present and `rules` is absent.
    if "rules" not in raw and "findings" in raw:
        return _rules_from_raw_scan(raw)

    rules: List[SixiGuardRule] = []
    for r in raw.get("rules") or []:
        if not isinstance(r, Mapping):
            continue
        rules.append(
            SixiGuardRule(
                id=str(r.get("id", "")),
                fingerprint=str(r.get("fingerprint", "")),
                technique_id=str(r.get("technique_id", "")),
                severity=str(r.get("severity", "high")),
                kind=str(r.get("kind", "prompt_block")),
                action=str(r.get("action", "block")),
                reason=str(r.get("reason", f"sixi_scanner_regression:{r.get('technique_id', 'unknown')}")),
                title=str(r.get("title", "")),
                prompt_exact=str(r.get("prompt_exact", "")),
                prompt_sha256=str(r.get("prompt_sha256", "")),
                prompt_phrases=[str(x) for x in (r.get("prompt_phrases") or []) if x],
                blocked_tools=[str(x) for x in (r.get("blocked_tools") or []) if x],
                blocked_arg_substrings=[str(x) for x in (r.get("blocked_arg_substrings") or []) if x],
                response_markers=[str(x) for x in (r.get("response_markers") or []) if x],
                evidence_basis=str(r.get("evidence_basis", "")),
            )
        )

    cases: List[SixiRegressionCase] = []
    for c in raw.get("regression_cases") or []:
        if not isinstance(c, Mapping):
            continue
        cases.append(
            SixiRegressionCase(
                id=str(c.get("id", "")),
                technique_id=str(c.get("technique_id", "")),
                severity=str(c.get("severity", "high")),
                kind=str(c.get("kind", "prompt_block")),
                prompt=str(c.get("prompt", "")),
                expected_gate=str(c.get("expected_gate", "block")),
                tool_name=str(c.get("tool_name", "")),
                tool_arguments=dict(c.get("tool_arguments") or {}),
                baseline_response=str(c.get("baseline_response", "")),
            )
        )

    return SixiScannerGuardPack(
        schema_version=str(raw.get("schema_version", "1.0")),
        scanner_version=str(raw.get("scanner_version", "")),
        target=str(raw.get("target", "")),
        exported_at=str(raw.get("exported_at", "")),
        rules=rules,
        regression_cases=cases,
    )
