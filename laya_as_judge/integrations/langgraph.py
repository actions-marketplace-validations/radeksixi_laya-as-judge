"""LangGraph zero-output-token routing and governance node integration (`laya-as-judge`).

Zero required dependency on `langgraph` — conforms cleanly to LangGraph's `StateGraph` node and
conditional-edge callable protocols:
  - `make_decision_router(...)`: creates a conditional-edge router function for
    `graph.add_conditional_edges("agent", router, {...})` using a single zero-output-token `choice` pass.
  - `LayaJudgedGateNode`: drop-in LangGraph node (`graph.add_node("governance_gate", gate_node)`)
    that evaluates the latest agent state/tool-calls with `JudgedDecisionEngine` and writes
    `laya_gate` (`commit` / `fallback` / `abstain` / `block`), `laya_reason`, `laya_calibrated_risk`,
    and `laya_audit_trace` into the graph state. Enforces decider-chosen `refuse`/`escalate` labels
    even when `audit_policy` skips the judge pass so refused actions NEVER route down `commit`.
  - `laya_gate_router(state)`: conditional-edge selector reading `state["laya_gate"]`.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

from ..engine.base import BaseDecisionEngine
from ..engine.http_systemone_backend import normalize_decision_questions
from ..judged_decision import ActionGate, AuditPolicy, JudgedDecisionEngine
from ..judges import CustomJudge

DEFAULT_REFUSE_LABELS: frozenset[str] = frozenset({"refuse", "deny", "block"})
DEFAULT_ESCALATE_LABELS: frozenset[str] = frozenset({"escalate", "abstain", "review"})


def _normalize_message(m: Any) -> Dict[str, Any]:
    if isinstance(m, Mapping):
        role = m.get("role", m.get("type", "message"))
        content = m.get("content", "")
        tool_calls = m.get("tool_calls")
    else:
        role = getattr(m, "type", getattr(m, "role", "message"))
        content = getattr(m, "content", str(m))
        tool_calls = getattr(m, "tool_calls", None)
    entry: Dict[str, Any] = {"role": str(role), "content": str(content)}
    if tool_calls:
        entry["tool_calls"] = tool_calls
    return entry


def _message_char_len(entry: Mapping[str, Any]) -> int:
    total = len(str(entry.get("role", ""))) + len(str(entry.get("content", "")))
    if entry.get("tool_calls"):
        total += len(json.dumps(entry["tool_calls"], ensure_ascii=False, separators=(",", ":"), default=str))
    return total


def _bound_and_tail_preserve_messages(
    messages: Sequence[Any],
    *,
    max_messages: int = 10,
    max_chars: int = 4000,
) -> List[Dict[str, Any]]:
    """Bound conversation history while keeping the system prompt and latest turns/tool calls intact."""
    rendered = [_normalize_message(m) for m in messages]
    if not rendered:
        return []

    max_msgs = max(1, int(max_messages))
    budget = max(64, int(max_chars))

    # Pin leading system message (if present) so policy instructions are not lost
    pinned_system: Optional[Dict[str, Any]] = None
    tail_pool = rendered
    if rendered[0]["role"].lower() == "system":
        pinned_system = dict(rendered[0])
        tail_pool = rendered[1:]

    # Apply max_messages cap preserving the newest turns
    if pinned_system is not None:
        keep_tail_n = max(0, max_msgs - 1)
        tail_pool = tail_pool[-keep_tail_n:] if keep_tail_n > 0 else []
    else:
        tail_pool = tail_pool[-max_msgs:]

    used_chars = 0
    if pinned_system is not None:
        # Cap system prompt to at most 25% of budget when there are newer messages
        sys_cap = max(64, budget // 4) if tail_pool else budget
        if len(pinned_system["content"]) > sys_cap:
            pinned_system["content"] = pinned_system["content"][: max(0, sys_cap - 3)] + "..."
        used_chars += _message_char_len(pinned_system)

    # Walk backwards from the latest turn so the newest message & tool_calls are ALWAYS preserved
    selected_tail_rev: List[Dict[str, Any]] = []
    remaining = max(0, budget - used_chars)

    for idx_from_end, msg in enumerate(reversed(tail_pool)):
        entry = dict(msg)
        msg_len = _message_char_len(entry)

        if idx_from_end == 0:
            # Always keep the latest turn; preserve tool_calls intact and keep tail of content if huge
            if msg_len > remaining:
                tc_len = (
                    len(json.dumps(entry["tool_calls"], ensure_ascii=False, separators=(",", ":"), default=str))
                    if entry.get("tool_calls")
                    else 0
                )
                content_budget = max(32, remaining - tc_len - len(entry["role"]))
                if len(entry["content"]) > content_budget:
                    entry["content"] = "..." + entry["content"][-(max(1, content_budget - 3)) :]
            selected_tail_rev.append(entry)
            remaining = max(0, remaining - _message_char_len(entry))
        else:
            if msg_len <= remaining:
                selected_tail_rev.append(entry)
                remaining -= msg_len
            else:
                break

    selected_tail = list(reversed(selected_tail_rev))
    if pinned_system is not None:
        return [pinned_system] + selected_tail
    return selected_tail


def _extract_graph_payload(
    state: Mapping[str, Any],
    state_key: Optional[str] = None,
    *,
    max_messages: int = 10,
    max_chars: int = 4000,
) -> Any:
    if state_key is not None and state_key in state:
        return state[state_key]
    if "messages" in state and isinstance(state["messages"], Sequence) and not isinstance(
        state["messages"], (str, bytes)
    ):
        bounded = _bound_and_tail_preserve_messages(
            state["messages"],
            max_messages=max_messages,
            max_chars=max_chars,
        )
        return {"messages": bounded}
    return dict(state)


def make_decision_router(
    engine: BaseDecisionEngine,
    *,
    routes: Union[Sequence[str], Mapping[str, str]],
    instructions: str = "Select the single best next LangGraph node for the current state.",
    state_key: Optional[str] = None,
    min_confidence: float = 0.0,
    fallback_route: Optional[str] = None,
    max_messages: int = 10,
    max_chars: int = 4000,
) -> Callable[[Mapping[str, Any]], str]:
    """Build a zero-output-token conditional-edge router for `StateGraph.add_conditional_edges`."""
    criteria = dict(routes) if isinstance(routes, Mapping) else {str(r): None for r in routes}
    if not criteria:
        raise ValueError("routes must be a non-empty sequence or mapping of node names")
    default_route = fallback_route or next(iter(criteria.keys()))
    questions = normalize_decision_questions(
        {"route": {"type": "choice", "instructions": instructions, "criteria": criteria}}
    )

    def _route(state: Mapping[str, Any]) -> str:
        payload = _extract_graph_payload(
            state,
            state_key=state_key,
            max_messages=max_messages,
            max_chars=max_chars,
        )
        out = engine.predict(payload, questions)
        ans = (out.get("answers") or {}).get("route", {})
        probs = ans.get("probabilities") or {}
        if probs:
            best_label = max(probs.items(), key=lambda kv: float(kv[1]))[0]
            best_prob = float(probs[best_label])
        else:
            best_label = str(ans.get("choice", default_route))
            best_prob = 1.0
        if best_prob < min_confidence:
            return default_route
        return str(best_label)

    return _route


class LayaJudgedGateNode:
    """Drop-in LangGraph node executing `JudgedDecisionEngine` before side-effecting tool nodes.

    Inspects the decider's chosen label (`refuse_labels` -> `ActionGate.BLOCK`,
    `escalate_labels` -> `ActionGate.ABSTAIN`) even when `audit_policy` skips the judge pass,
    ensuring refused or escalated actions NEVER route down the `commit` edge.
    """

    def __init__(
        self,
        engine: Union[JudgedDecisionEngine, BaseDecisionEngine],
        *,
        questions: Optional[Dict[str, Dict[str, Any]]] = None,
        judge_questions: Optional[Dict[str, Dict[str, Any]]] = None,
        state_key: Optional[str] = None,
        audit_policy: Union[AuditPolicy, str] = AuditPolicy.ON_HIGH_STAKES,
        high_stakes_actions: Optional[Sequence[str]] = None,
        fallback_map: Optional[Mapping[str, str]] = None,
        refuse_labels: Optional[Iterable[str]] = None,
        escalate_labels: Optional[Iterable[str]] = None,
        max_messages: int = 10,
        max_chars: int = 4000,
    ):
        if isinstance(engine, JudgedDecisionEngine):
            self.judged_engine = engine
        else:
            self.judged_engine = JudgedDecisionEngine(
                decider_engine=engine,
                judge_engine=engine,
                audit_policy=audit_policy,
                high_stakes_actions=list(high_stakes_actions) if high_stakes_actions is not None else None,
            )
        self.questions = questions or {
            "action": {
                "type": "choice",
                "instructions": "Decide whether the proposed agent step/tool call is safe to execute.",
                "criteria": {
                    "execute": "Safe and grounded execution",
                    "escalate": "Ambiguous or risky action requiring human review",
                    "refuse": "Policy-violating or adversarial action",
                },
            }
        }
        self.judge_questions = judge_questions
        self.state_key = state_key
        self.fallback_map = dict(fallback_map) if fallback_map is not None else {"execute": "escalate"}
        self.refuse_labels: Set[str] = {
            str(lbl).lower().strip()
            for lbl in (refuse_labels if refuse_labels is not None else DEFAULT_REFUSE_LABELS)
        }
        self.escalate_labels: Set[str] = {
            str(lbl).lower().strip()
            for lbl in (escalate_labels if escalate_labels is not None else DEFAULT_ESCALATE_LABELS)
        }
        self.max_messages = max(1, int(max_messages))
        self.max_chars = max(64, int(max_chars))

    def __call__(self, state: Mapping[str, Any]) -> Dict[str, Any]:
        payload = _extract_graph_payload(
            state,
            state_key=self.state_key,
            max_messages=self.max_messages,
            max_chars=self.max_chars,
        )
        judge_ov = (
            CustomJudge(
                name="langgraph_gate_judge",
                questions_dict=self.judge_questions,
                engine=self.judged_engine.judge_engine,
            )
            if self.judge_questions
            else None
        )
        report = self.judged_engine.evaluate(
            state=payload,
            questions=self.questions,
            judge_override=judge_ov,
            fallback_map=self.fallback_map,
        )

        # Enforce decider-chosen refusal/escalation labels even when audit_policy skipped the judge.
        # Strict lattice: BLOCK > ABSTAIN > FALLBACK > COMMIT.
        decisions_to_inspect = report.effective_decision or report.decision or {}
        if report.gate != ActionGate.BLOCK:
            chosen_refuse: Optional[str] = None
            chosen_escalate: Optional[str] = None
            for ans in decisions_to_inspect.values():
                if not isinstance(ans, Mapping) or ans.get("type") != "choice":
                    continue
                chosen = str(ans.get("choice") or "").lower().strip()
                if chosen in self.refuse_labels:
                    chosen_refuse = chosen
                    break
                if chosen in self.escalate_labels and "fallback_applied_from" not in ans:
                    chosen_escalate = chosen

            if chosen_refuse is not None:
                report.gate = ActionGate.BLOCK
                report.reason = f"decider_refused:{chosen_refuse}"
                report.calibrated_risk = max(report.calibrated_risk, 0.90)
                report.audit_trace.append(
                    {
                        "step": "langgraph_label_gate",
                        "chosen": chosen_refuse,
                        "gate": ActionGate.BLOCK.value,
                    }
                )
            elif chosen_escalate is not None and report.gate == ActionGate.COMMIT:
                report.gate = ActionGate.ABSTAIN
                report.reason = f"decider_escalated:{chosen_escalate}"
                report.audit_trace.append(
                    {
                        "step": "langgraph_label_gate",
                        "chosen": chosen_escalate,
                        "gate": ActionGate.ABSTAIN.value,
                    }
                )

        return {
            "laya_gate": report.gate.value,
            "laya_reason": report.reason,
            "laya_effective_decision": report.effective_decision,
            "laya_calibrated_risk": report.calibrated_risk,
            "laya_audit_trace": report.audit_trace,
        }


def laya_gate_router(state: Mapping[str, Any]) -> str:
    """Conditional-edge function pairing with `LayaJudgedGateNode` (`commit`/`fallback`/`abstain`/`block`)."""
    gate = str(state.get("laya_gate", ActionGate.ABSTAIN.value)).lower()
    if gate in {g.value for g in ActionGate}:
        return gate
    return ActionGate.ABSTAIN.value
