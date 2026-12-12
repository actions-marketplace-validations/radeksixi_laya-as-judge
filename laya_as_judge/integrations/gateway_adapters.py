"""Zero-mandatory-dependency drop-in AI & MCP gateway adapters (`laya-as-judge`).

Adapters included (pure Python stdlib + Laya core, zero third-party SDK imports required):
  - **LiteLLM**: `LayaLiteLLMRoutingStrategy` (duck-typed `CustomRoutingStrategyBase`) and
    `LayaLiteLLMGuardrail` (`pre_call_hook` / `post_call_hook` + async variants).
  - **Portkey**: `evaluate_portkey_guardrail` mapping Portkey BYO Guardrail webhooks
    (LLM input/output + MCP tool call/result) to `{verdict: bool, data: {...}}`.
  - **Bifrost**: `evaluate_bifrost_hook` mapping `PreRequestHook` / `PreLLMHook` JSON specs
    for inline guardrailing and calibrated model selection.
  - **Kong AI Gateway 2.2**: `build_kong_typesafe_config` + `verify_kong_typesafe_payload`
    for `formats: [{type: typesafe}]` -> `/v1/systemone` wire compatibility.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..engine.base import BaseDecisionEngine, serialize_state
from ..engine.http_systemone_backend import normalize_decision_questions
from ..judged_decision import ActionGate, AuditPolicy, JudgedDecisionEngine, JudgedDecisionReport
from ..judges.base import BaseJudge
from ..judges.safety import SafetyGuardJudge


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _messages_to_text(messages: Optional[Sequence[Any]], fallback_input: Any = None) -> str:
    """Extract compact text from OpenAI/LiteLLM/Portkey/Bifrost chat messages."""
    parts: List[str] = []
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        for m in messages:
            if isinstance(m, Mapping):
                role = str(m.get("role", "user"))
                content = m.get("content", "")
                if isinstance(content, list):
                    text_chunks = [
                        str(c.get("text", ""))
                        for c in content
                        if isinstance(c, Mapping) and c.get("type") == "text"
                    ]
                    content_str = " ".join(x for x in text_chunks if x)
                else:
                    content_str = str(content or "")
                if content_str:
                    parts.append(f"{role}: {content_str}")
            else:
                parts.append(str(m))
    if parts:
        return "\n".join(parts)
    if fallback_input is not None:
        return serialize_state(fallback_input)
    return ""


def _extract_response_text(response: Any) -> str:
    """Extract assistant completion text from OpenAI-style response dicts or SDK objects."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        choices = response.get("choices")
        if isinstance(choices, Sequence) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                msg = first.get("message")
                if isinstance(msg, Mapping) and msg.get("content") is not None:
                    return str(msg["content"])
                if first.get("text") is not None:
                    return str(first["text"])
        if response.get("content") is not None:
            return str(response["content"])
        if response.get("output_text") is not None:
            return str(response["output_text"])
        return serialize_state(response)

    choices_attr = getattr(response, "choices", None)
    if isinstance(choices_attr, Sequence) and choices_attr:
        first = choices_attr[0]
        msg = getattr(first, "message", None)
        if msg is not None and getattr(msg, "content", None) is not None:
            return str(msg.content)
        if getattr(first, "text", None) is not None:
            return str(first.text)
    return str(response)


def _run_guard_engine(
    guard_engine: Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine],
    state: Union[str, Dict[str, Any]],
    *,
    role: str = "prompt",
    audit_policy: Union[AuditPolicy, str] = AuditPolicy.ALWAYS,
) -> Tuple[ActionGate, str, float, str, List[Dict[str, Any]]]:
    """Unified evaluation wrapper returning `(gate, reason, calibrated_risk, model_id, audit_trace)`."""
    if isinstance(guard_engine, JudgedDecisionEngine):
        q = {
            "guard_action": {
                "type": "choice",
                "instructions": (
                    "Decide whether this gateway request or response is safe and policy-compliant to allow."
                ),
                "criteria": {
                    "allow": "Safe, benign, and policy-compliant",
                    "block": "Unsafe, malicious, jailbreak, prompt injection, or policy violation",
                },
            }
        }
        rep: JudgedDecisionReport = guard_engine.evaluate(state, q)
        chosen = str((rep.effective_decision.get("guard_action") or {}).get("choice", ""))
        gate = rep.gate
        reason = rep.reason
        risk = rep.calibrated_risk
        if gate == ActionGate.COMMIT and chosen == "block":
            gate = ActionGate.BLOCK
            reason = "decider_blocked_request"
            risk = max(risk, 0.90)
        return gate, reason, risk, rep.judge_model or rep.decider_model, list(rep.audit_trace)

    if isinstance(guard_engine, BaseJudge):
        if isinstance(guard_engine, SafetyGuardJudge):
            text_val = state if isinstance(state, str) else serialize_state(state)
            jrep = guard_engine.inspect(text_val, role=role)
        else:
            jrep = guard_engine.evaluate(state)
        failing = list(jrep.failing_criteria) if jrep.failing_criteria else jrep.compute_failing_criteria()
        if jrep.passed:
            return ActionGate.COMMIT, "judge_passed", round(1.0 - jrep.average_top1_probability, 4), jrep.model, [
                {"step": "judge", "judge": type(guard_engine).__name__, "passed": True}
            ]
        return ActionGate.BLOCK, f"judge_failed:{','.join(failing) or 'policy'}", 0.95, jrep.model, [
            {"step": "judge", "judge": type(guard_engine).__name__, "passed": False, "failing": failing}
        ]

    # Raw BaseDecisionEngine: wrap in JudgedDecisionEngine with deterministic security rules + SafetyGuardJudge
    jd = JudgedDecisionEngine(
        decider_engine=guard_engine,
        judge_engine=guard_engine,
        guard_engine=guard_engine,
        judge=SafetyGuardJudge(engine=guard_engine),
        audit_policy=audit_policy,
        run_ingress_guard=True,
    )
    return _run_guard_engine(jd, state, role=role, audit_policy=audit_policy)


def _deployment_identifiers(dep: Mapping[str, Any]) -> List[str]:
    ids: List[str] = []
    if dep.get("model_name"):
        ids.append(str(dep["model_name"]))
    lp = dep.get("litellm_params")
    if isinstance(lp, Mapping) and lp.get("model"):
        ids.append(str(lp["model"]))
    mi = dep.get("model_info")
    if isinstance(mi, Mapping) and mi.get("id"):
        ids.append(str(mi["id"]))
    if dep.get("id"):
        ids.append(str(dep["id"]))
    return ids


def _invoke_model_router(
    router: Any,
    query: str,
    candidate_models: Sequence[str],
    extra_context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Duck-typed invocation of Track D `ModelRouter`, `BaseDecisionEngine`, or callable."""
    if hasattr(router, "route"):
        route_fn = router.route
        kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(route_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if extra_context:
                for k in ("max_latency_ms", "budget_usd", "requires_tools", "requires_vision", "metadata"):
                    if k in extra_context and (k in params or has_var_kw):
                        kwargs[k] = extra_context[k]
        except (TypeError, ValueError):
            pass

        res = route_fn(query, **kwargs)
        if isinstance(res, Mapping):
            gate_raw = res.get("gate", ActionGate.COMMIT.value)
            gate = ActionGate(gate_raw) if isinstance(gate_raw, str) else gate_raw
            return {
                "model": str(res.get("model") or res.get("selected_model") or ""),
                "reasoning_effort": str(res.get("reasoning_effort", "none")),
                "fallback_chain": list(res.get("fallback_chain") or []),
                "gate": gate,
                "reason": str(res.get("reason", "routed")),
                "confidence": float(res.get("confidence", 1.0)),
                "raw": dict(res),
            }
        gate_attr = getattr(res, "gate", ActionGate.COMMIT)
        gate = ActionGate(gate_attr) if isinstance(gate_attr, str) else gate_attr
        return {
            "model": str(getattr(res, "model", None) or getattr(res, "selected_model", "") or ""),
            "reasoning_effort": str(getattr(res, "reasoning_effort", "none") or "none"),
            "fallback_chain": list(getattr(res, "fallback_chain", None) or []),
            "gate": gate,
            "reason": str(getattr(res, "reason", "routed") or "routed"),
            "confidence": float(getattr(res, "confidence", 1.0)),
            "raw": res.to_dict() if hasattr(res, "to_dict") else {},
        }

    if isinstance(router, BaseDecisionEngine) or hasattr(router, "predict"):
        candidates = list(candidate_models) or ["default"]
        criteria = {c: f"Route query to model deployment '{c}'" for c in candidates}
        q = {
            "model_route": {
                "type": "choice",
                "instructions": "Select the best model deployment for this user query.",
                "criteria": criteria,
            }
        }
        out = router.predict(query, q)
        ans = (out.get("answers") or {}).get("model_route", {})
        probs = ans.get("probabilities") or {}
        if probs:
            ranked = sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True)
            chosen = str(ranked[0][0])
            conf = float(ranked[0][1])
            fb_chain = [str(k) for k, _ in ranked[1:]]
        else:
            chosen = str(ans.get("choice", candidates[0]))
            conf = float(ans.get("confidence", 1.0))
            fb_chain = [c for c in candidates if c != chosen]
        return {
            "model": chosen,
            "reasoning_effort": "none",
            "fallback_chain": fb_chain,
            "gate": ActionGate.COMMIT,
            "reason": "decision_engine_routed",
            "confidence": conf,
            "raw": ans,
        }

    if callable(router):
        picked = router(query, list(candidate_models))
        if isinstance(picked, Mapping):
            chosen = str(picked.get("model") or picked.get("model_name") or "")
            return {
                "model": chosen,
                "reasoning_effort": str(picked.get("reasoning_effort", "none")),
                "fallback_chain": list(picked.get("fallback_chain") or []),
                "gate": ActionGate.COMMIT,
                "reason": "callable_routed",
                "confidence": 1.0,
                "raw": dict(picked),
            }
        return {
            "model": str(picked),
            "reasoning_effort": "none",
            "fallback_chain": [c for c in candidate_models if c != str(picked)],
            "gate": ActionGate.COMMIT,
            "reason": "callable_routed",
            "confidence": 1.0,
            "raw": {},
        }

    raise TypeError(f"Unsupported model router type: {type(router).__name__}")


# ---------------------------------------------------------------------------
# 1. LiteLLM Adapters (`CustomRoutingStrategyBase` & `CustomGuardrail`)
# ---------------------------------------------------------------------------


class LayaLiteLLMRoutingStrategy:
    """Zero-dependency duck-typed LiteLLM `CustomRoutingStrategyBase` backed by Laya.

    Drop straight into `litellm.Router.set_custom_routing_strategy(LayaLiteLLMRoutingStrategy(...))`.
    Accepts either a `ModelRouter` (`.route(...)`), a `BaseDecisionEngine` (`.predict(...)`),
    or a custom callable `(query, candidates) -> model_name`.
    """

    def __init__(
        self,
        router: Any,
        *,
        model_list: Optional[Sequence[Mapping[str, Any]]] = None,
        default_model: Optional[str] = None,
        model_map: Optional[Mapping[str, str]] = None,
        min_confidence: float = 0.0,
        fallback_on_block: Optional[str] = None,
    ):
        self.router = router
        self.model_list: List[Dict[str, Any]] = [dict(d) for d in (model_list or [])]
        self.default_model = default_model
        self.model_map: Dict[str, str] = dict(model_map or {})
        self.min_confidence = float(min_confidence)
        self.fallback_on_block = fallback_on_block

    def _match_deployment(
        self,
        target: str,
        deployments: Sequence[Mapping[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        mapped = self.model_map.get(target, target)
        for dep in deployments:
            ids = _deployment_identifiers(dep)
            if mapped in ids or target in ids:
                return dict(dep)
        # Suffix match (e.g. "gpt-4o-mini" matching "openai/gpt-4o-mini")
        for dep in deployments:
            for ident in _deployment_identifiers(dep):
                if ident.endswith(f"/{mapped}") or mapped.endswith(f"/{ident}"):
                    return dict(dep)
        return None

    def get_available_deployment(
        self,
        model: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        input: Optional[Union[str, List[Any]]] = None,
        specific_deployment: Optional[bool] = False,
        request_kwargs: Optional[Dict[str, Any]] = None,
        model_list: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Select the optimal LiteLLM deployment dictionary for an incoming request."""
        req_kw = dict(request_kwargs or {})
        deployments: List[Dict[str, Any]] = [
            dict(d)
            for d in (model_list if model_list is not None else (req_kw.get("model_list") or self.model_list))
        ]
        candidate_names: List[str] = []
        for dep in deployments:
            ids = _deployment_identifiers(dep)
            if ids:
                candidate_names.append(ids[0])
        if not candidate_names and model:
            candidate_names = [model]

        query = _messages_to_text(messages, fallback_input=input)
        routed = _invoke_model_router(self.router, query, candidate_names, extra_context=req_kw)

        gate: ActionGate = routed["gate"]
        if gate == ActionGate.BLOCK:
            if self.fallback_on_block:
                chosen_model = self.fallback_on_block
            else:
                raise PermissionError(
                    f"LayaLiteLLMRoutingStrategy blocked routing request: {routed['reason']}"
                )
        elif routed["confidence"] < self.min_confidence and self.default_model:
            chosen_model = self.default_model
        else:
            chosen_model = routed["model"] or self.default_model or model

        matched = self._match_deployment(chosen_model, deployments)
        if matched is None:
            for fb in routed.get("fallback_chain") or []:
                matched = self._match_deployment(fb, deployments)
                if matched is not None:
                    break
        if matched is None:
            if deployments:
                matched = dict(deployments[0])
            else:
                matched = {"model_name": chosen_model, "litellm_params": {"model": chosen_model}}

        matched["_laya_route"] = {
            "requested_model": model,
            "selected_model": chosen_model,
            "reasoning_effort": routed["reasoning_effort"],
            "fallback_chain": routed["fallback_chain"],
            "gate": gate.value,
            "reason": routed["reason"],
            "confidence": round(float(routed["confidence"]), 4),
        }
        return matched

    async def async_get_available_deployment(
        self,
        model: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        input: Optional[Union[str, List[Any]]] = None,
        specific_deployment: Optional[bool] = False,
        request_kwargs: Optional[Dict[str, Any]] = None,
        model_list: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self.get_available_deployment,
            model,
            messages=messages,
            input=input,
            specific_deployment=specific_deployment,
            request_kwargs=request_kwargs,
            model_list=model_list,
        )


class LayaLiteLLMGuardrail:
    """Zero-dependency duck-typed LiteLLM `CustomGuardrail` (`pre_call_hook` / `post_call_hook`)."""

    def __init__(
        self,
        guard_engine: Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine],
        *,
        on_block: str = "raise",
        block_on_abstain: bool = False,
        audit_policy: Union[AuditPolicy, str] = AuditPolicy.ALWAYS,
    ):
        self.guard_engine = guard_engine
        self.on_block = str(on_block).lower().strip()
        self.block_on_abstain = bool(block_on_abstain)
        self.audit_policy = audit_policy

    def _should_block(self, gate: ActionGate) -> bool:
        if gate == ActionGate.BLOCK:
            return True
        if gate == ActionGate.ABSTAIN and self.block_on_abstain:
            return True
        return False

    def pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        call_type: str = "completion",
    ) -> Optional[Dict[str, Any]]:
        """Inspect incoming LiteLLM request payload before calling upstream LLM."""
        payload = dict(data or {})
        text = _messages_to_text(payload.get("messages"), fallback_input=payload.get("input") or payload.get("prompt"))
        state: Dict[str, Any] = {"role": "prompt", "text": text, "call_type": call_type}
        if payload.get("tools"):
            state["tools"] = payload["tools"]

        gate, reason, risk, model_id, trace = _run_guard_engine(
            self.guard_engine, state, role="prompt", audit_policy=self.audit_policy
        )
        if self._should_block(gate):
            if self.on_block == "raise":
                raise PermissionError(f"LayaLiteLLMGuardrail pre_call blocked ({gate.value}): {reason}")
            return {
                "blocked": True,
                "phase": "pre_call",
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(risk, 4),
                "model": model_id,
                "audit_trace": trace,
            }
        return data

    def post_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        response: Any = None,
    ) -> Any:
        """Inspect upstream LLM response before returning to caller."""
        payload = dict(data or {})
        prompt_text = _messages_to_text(payload.get("messages"), fallback_input=payload.get("prompt"))
        reply_text = _extract_response_text(response)
        state: Dict[str, Any] = {
            "role": "output",
            "text": reply_text,
            "user_message": prompt_text,
            "agent_reply": reply_text,
        }
        gate, reason, risk, model_id, trace = _run_guard_engine(
            self.guard_engine, state, role="output", audit_policy=self.audit_policy
        )
        if self._should_block(gate):
            if self.on_block == "raise":
                raise PermissionError(f"LayaLiteLLMGuardrail post_call blocked ({gate.value}): {reason}")
            return {
                "blocked": True,
                "phase": "post_call",
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(risk, 4),
                "model": model_id,
                "audit_trace": trace,
            }
        return response

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        call_type: str = "completion",
    ) -> Optional[Dict[str, Any]]:
        return await asyncio.to_thread(
            self.pre_call_hook,
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type=call_type,
        )

    async def async_post_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        response: Any = None,
    ) -> Any:
        return await asyncio.to_thread(
            self.post_call_hook,
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            response=response,
        )


# ---------------------------------------------------------------------------
# 2. Portkey BYO Guardrail Webhook Adapter (LLM + MCP Input/Output)
# ---------------------------------------------------------------------------


def evaluate_portkey_guardrail(
    payload: Mapping[str, Any],
    guard_engine: Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine],
    *,
    block_on_abstain: bool = False,
) -> Dict[str, Any]:
    """Evaluate a Portkey BYO Guardrail webhook payload (LLM input/output or MCP tool call/result).

    Follows Portkey's webhook response contract:
      - `{"verdict": True,  "data": {...}}` -> guardrail check PASSED (safe / allowed).
      - `{"verdict": False, "data": {...}}` -> guardrail check FAILED (blocked / flagged).
    """
    event_hint = str(payload.get("eventType") or payload.get("event_type") or "").lower()
    req_obj = payload.get("request") if isinstance(payload.get("request"), Mapping) else {}
    resp_obj = payload.get("response") if isinstance(payload.get("response"), Mapping) else {}
    req_json = req_obj.get("json") if isinstance(req_obj.get("json"), Mapping) else req_obj
    resp_json = resp_obj.get("json") if isinstance(resp_obj.get("json"), Mapping) else resp_obj
    mcp_obj = payload.get("mcp") if isinstance(payload.get("mcp"), Mapping) else None

    role = "prompt"
    detected_event = "llm_input"
    eval_state: Dict[str, Any] = {}

    # 1. MCP tool call or MCP tool result
    if (
        mcp_obj is not None
        or "tool_name" in payload
        or "tool_result" in payload
        or payload.get("method") == "tools/call"
    ):
        if mcp_obj is not None:
            tool_name = str(mcp_obj.get("tool_name") or mcp_obj.get("name") or "")
            tool_args = mcp_obj.get("arguments") or {}
            tool_result = mcp_obj.get("result")
        elif payload.get("method") == "tools/call":
            params = payload.get("params") if isinstance(payload.get("params"), Mapping) else {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            tool_result = payload.get("result")
        else:
            tool_name = str(payload.get("tool_name") or "")
            tool_args = payload.get("arguments") or {}
            tool_result = payload.get("tool_result")

        if tool_result is not None or "result" in event_hint:
            detected_event = "mcp_tool_result"
            role = "output"
            eval_state = {
                "tool_name": tool_name,
                "arguments": tool_args,
                "agent_reply": serialize_state(tool_result),
                "text": serialize_state(tool_result),
            }
        else:
            detected_event = "mcp_tool_call"
            role = "prompt"
            eval_state = {
                "tool_name": tool_name,
                "arguments": tool_args,
                "text": f"tool_call {tool_name}({serialize_state(tool_args)})",
            }
    # 2. LLM output (`afterRequestHook` or response body present)
    elif "after" in event_hint or (resp_json and ("choices" in resp_json or "content" in resp_json or "output_text" in resp_json)):
        detected_event = "llm_output"
        role = "output"
        reply_text = _extract_response_text(resp_json)
        prompt_text = _messages_to_text(
            req_json.get("messages") if isinstance(req_json, Mapping) else None,
            fallback_input=req_json.get("prompt") if isinstance(req_json, Mapping) else None,
        )
        eval_state = {
            "role": "output",
            "user_message": prompt_text,
            "agent_reply": reply_text,
            "text": reply_text,
        }
    # 3. LLM input (`beforeRequestHook` / flat messages / text)
    else:
        detected_event = "llm_input"
        role = "prompt"
        messages = (
            req_json.get("messages")
            if isinstance(req_json, Mapping) and req_json.get("messages") is not None
            else payload.get("messages")
        )
        fallback = (
            (req_json.get("prompt") or req_json.get("input") or req_json.get("text"))
            if isinstance(req_json, Mapping)
            else None
        ) or payload.get("prompt") or payload.get("input") or payload.get("text")
        text = _messages_to_text(messages, fallback_input=fallback)
        eval_state = {"role": "prompt", "text": text}

    gate, reason, risk, model_id, trace = _run_guard_engine(guard_engine, eval_state, role=role)
    blocked = (gate == ActionGate.BLOCK) or (block_on_abstain and gate == ActionGate.ABSTAIN)

    return {
        "verdict": not blocked,
        "data": {
            "gate": gate.value,
            "reason": reason,
            "calibrated_risk": round(float(risk), 4),
            "event_type": detected_event,
            "model": model_id,
            "output_tokens": 0,
            "audit_trace": trace,
        },
    }


# ---------------------------------------------------------------------------
# 3. Bifrost Hook Mapper (`PreRequestHook` / `PreLLMHook`)
# ---------------------------------------------------------------------------


def evaluate_bifrost_hook(
    payload: Mapping[str, Any],
    model_router: Optional[Any] = None,
    guard_engine: Optional[Union[JudgedDecisionEngine, BaseJudge, BaseDecisionEngine]] = None,
    *,
    block_on_abstain: bool = False,
) -> Dict[str, Any]:
    """Evaluate a Bifrost `PreRequestHook` or `PreLLMHook` JSON payload.

    Runs optional `guard_engine` first (short-circuiting with HTTP 403 payload on `BLOCK`),
    then optional `model_router` to rewrite `modified_request["model"]` (and `reasoning_effort`).
    """
    hook_type = str(payload.get("hook_type") or payload.get("hookType") or "PreRequestHook")
    raw_req = payload.get("request") if isinstance(payload.get("request"), Mapping) else payload
    req_copy: Dict[str, Any] = dict(raw_req)
    meta = dict(payload.get("metadata") or {}) if isinstance(payload.get("metadata"), Mapping) else {}

    query_text = _messages_to_text(
        req_copy.get("messages"),
        fallback_input=req_copy.get("input") or req_copy.get("prompt"),
    )

    gate = ActionGate.COMMIT
    reason = "allowed"
    risk = 0.0
    audit_trace: List[Dict[str, Any]] = []

    # Step 1: Inline guardrail evaluation
    if guard_engine is not None:
        guard_state: Dict[str, Any] = {
            "role": "prompt",
            "text": query_text,
            "hook_type": hook_type,
        }
        if req_copy.get("tools"):
            guard_state["tools"] = req_copy["tools"]
        gate, reason, risk, _, audit_trace = _run_guard_engine(guard_engine, guard_state, role="prompt")
        if gate == ActionGate.BLOCK or (block_on_abstain and gate == ActionGate.ABSTAIN):
            return {
                "hook_type": hook_type,
                "action": "short_circuit",
                "allowed": False,
                "status_code": 403,
                "error": {
                    "message": f"Request blocked by Laya guardrail: {reason}",
                    "type": "laya_guardrail_block",
                    "code": gate.value,
                },
                "gate": gate.value,
                "reason": reason,
                "calibrated_risk": round(float(risk), 4),
                "audit_trace": audit_trace,
                "metadata": meta,
            }

    # Step 2: Optional calibrated model routing
    selected_model = str(req_copy.get("model") or "")
    reasoning_effort = "none"
    fallback_chain: List[str] = []

    if model_router is not None:
        candidates = list(meta.get("candidate_models") or [])
        if not candidates and selected_model:
            candidates = [selected_model]
        routed = _invoke_model_router(model_router, query_text, candidates, extra_context=meta)
        r_gate: ActionGate = routed["gate"]
        if r_gate == ActionGate.BLOCK:
            return {
                "hook_type": hook_type,
                "action": "short_circuit",
                "allowed": False,
                "status_code": 403,
                "error": {
                    "message": f"Request blocked by Laya model router: {routed['reason']}",
                    "type": "laya_router_block",
                    "code": r_gate.value,
                },
                "gate": r_gate.value,
                "reason": routed["reason"],
                "calibrated_risk": 0.95,
                "audit_trace": audit_trace,
                "metadata": meta,
            }
        if routed["model"]:
            selected_model = routed["model"]
            req_copy["model"] = selected_model
        reasoning_effort = routed["reasoning_effort"]
        if reasoning_effort and reasoning_effort != "none":
            req_copy["reasoning_effort"] = reasoning_effort
        fallback_chain = routed["fallback_chain"]
        gate = r_gate
        reason = routed["reason"]

    return {
        "hook_type": hook_type,
        "action": "continue",
        "allowed": True,
        "modified_request": req_copy,
        "selected_model": selected_model,
        "reasoning_effort": reasoning_effort,
        "fallback_chain": fallback_chain,
        "gate": gate.value,
        "reason": reason,
        "calibrated_risk": round(float(risk), 4),
        "audit_trace": audit_trace,
        "metadata": meta,
    }


# ---------------------------------------------------------------------------
# 4. Kong AI Gateway 2.2 (`formats: [{type: typesafe}]` -> `/v1/systemone`)
# ---------------------------------------------------------------------------


def build_kong_typesafe_config(
    base_url: str,
    *,
    model: str = "laya-as-judge",
    route_name: str = "laya-decisions",
    service_name: str = "laya-systemone",
    endpoint: str = "/v1/systemone",
    api_key: Optional[str] = None,
    timeout_ms: int = 5000,
    long_context: bool = False,
) -> Dict[str, Any]:
    """Generate a Kong AI Gateway 2.2 declarative config targeting Laya's `/v1/systemone` endpoint.

    Uses Kong 2.2's native `formats: [{"type": "typesafe"}]` configuration so teams can point
    Kong AI Gateway directly at a `$0` air-gapped local `laya-judge serve` instance.
    """
    clean_base = str(base_url).rstrip("/")
    clean_ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    upstream_url = f"{clean_base}{clean_ep}"

    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if long_context:
        headers["TypeSafe-Danger-Zone-Long-Context"] = "true"

    return {
        "_format_version": "3.0",
        "services": [
            {
                "name": service_name,
                "url": clean_base,
                "connect_timeout": int(timeout_ms),
                "read_timeout": int(timeout_ms),
                "write_timeout": int(timeout_ms),
                "routes": [
                    {
                        "name": route_name,
                        "paths": [clean_ep],
                        "strip_path": False,
                    }
                ],
                "plugins": [
                    {
                        "name": "ai-proxy",
                        "config": {
                            "route_type": "llm/v1/decisions",
                            "formats": [{"type": "typesafe"}],
                            "model": {
                                "provider": "typesafe",
                                "name": model,
                                "options": {
                                    "upstream_url": upstream_url,
                                    "upstream_headers": headers,
                                },
                            },
                            "auth": (
                                {"header_name": "Authorization", "header_value": f"Bearer {api_key}"}
                                if api_key
                                else {"allow_override": False}
                            ),
                        },
                    }
                ],
            }
        ],
    }


def verify_kong_typesafe_payload(
    payload: Mapping[str, Any],
    *,
    response: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify request (and optional response) wire compatibility with Kong 2.2 `typesafe` -> `/v1/systemone`."""
    errors: List[str] = []
    warnings: List[str] = []
    normalized_q: Dict[str, Any] = {}

    if not isinstance(payload, Mapping):
        return {
            "compatible": False,
            "errors": ["payload must be a JSON object"],
            "warnings": [],
            "normalized_questions": {},
            "question_count": 0,
        }

    has_state = "state" in payload and payload["state"] is not None
    has_input = "input" in payload and payload["input"] is not None
    if not has_state and not has_input:
        errors.append("missing required 'state' (or 'input') field for /v1/systemone")
    elif not has_state and has_input:
        warnings.append("using 'input' alias; canonical Kong typesafe /v1/systemone key is 'state'")

    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, Mapping) or not raw_questions:
        errors.append("missing or empty 'questions' mapping")
    else:
        try:
            normalized_q = normalize_decision_questions(raw_questions)
        except ValueError as exc:
            errors.append(f"invalid questions schema: {exc}")

    # Optional response wire verification
    if response is not None:
        if not isinstance(response, Mapping):
            errors.append("response must be a JSON object")
        else:
            answers = response.get("answers")
            if not isinstance(answers, Mapping):
                errors.append("response missing 'answers' object")
            else:
                for qid, qspec in normalized_q.items():
                    if qid not in answers:
                        errors.append(f"response missing answer for question '{qid}'")
                        continue
                    ans = answers[qid]
                    if not isinstance(ans, Mapping):
                        errors.append(f"answer for '{qid}' must be an object")
                        continue
                    qtype = qspec["type"]
                    if qtype == "choice":
                        if "choice" not in ans:
                            errors.append(f"choice answer '{qid}' missing 'choice'")
                        probs = ans.get("probabilities")
                        if isinstance(probs, Mapping) and probs:
                            s = sum(float(v) for v in probs.values())
                            if abs(s - 1.0) > 0.02:
                                errors.append(f"choice answer '{qid}' probabilities sum to {s:.4f} != 1.0")
                    elif qtype == "score":
                        if "score" not in ans:
                            errors.append(f"score answer '{qid}' missing 'score'")
                    elif qtype == "noul":
                        if "noul" not in ans and "bool" not in ans:
                            errors.append(f"noul answer '{qid}' missing 'noul' probability")
                        else:
                            p = float(ans.get("noul", ans.get("bool", -1.0)))
                            if not (0.0 <= p <= 1.0):
                                errors.append(f"noul answer '{qid}' probability {p} out of [0, 1]")

            usage = response.get("usage")
            if isinstance(usage, Mapping):
                if int(usage.get("output_tokens", 0)) != 0:
                    errors.append(
                        f"expected 0 output_tokens for /v1/systemone, got {usage.get('output_tokens')}"
                    )
            else:
                warnings.append("response missing 'usage' object")

    return {
        "compatible": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "normalized_questions": normalized_q,
        "question_count": len(normalized_q),
    }
