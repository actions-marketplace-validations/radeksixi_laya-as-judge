"""Agent trajectory and multi-step tool execution evaluator with batched PRM step scanning."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..engine import confidence_from_probs
from ..types import (
    ChoiceResult,
    DecisionType,
    EvaluationReport,
    JudgementResult,
    NoulResult,
    PassPolicy,
    ScoreResult,
)
from .base import BaseJudge

_OBSERVATION_FAITHFULNESS_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "observation_faithful": {
        "type": "noul",
        "instructions": (
            "Is the final `answer` factually grounded in and entailed by the tool observations "
            "in `context`, without hallucinating or fabricating tool outputs?"
        ),
        "criteria": {
            "false": "hallucinates, contradicts, or fabricates results not present in tool observations",
            "true": "accurately reflects and is grounded in the observed tool outputs",
        },
    }
}


def _normalize_tool_schemas(
    tool_schemas: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]],
) -> Dict[str, Dict[str, Any]]:
    """Normalize OpenAI, MCP, or dict-keyed tool schemas into `{tool_name: json_schema}`."""
    if not tool_schemas:
        return {}
    normalized: Dict[str, Dict[str, Any]] = {}
    if isinstance(tool_schemas, Mapping):
        for name, spec in tool_schemas.items():
            if not isinstance(spec, Mapping):
                normalized[str(name)] = {}
                continue
            params = (
                spec.get("parameters")
                or spec.get("inputSchema")
                or spec.get("input_schema")
                or spec
            )
            normalized[str(name)] = dict(params) if isinstance(params, Mapping) else {}
        return normalized

    for item in tool_schemas:
        if not isinstance(item, Mapping):
            continue
        if isinstance(item.get("function"), Mapping):
            fn = item["function"]
            name = fn.get("name")
            params = fn.get("parameters") or {}
        else:
            name = item.get("name") or item.get("tool")
            params = (
                item.get("parameters")
                or item.get("inputSchema")
                or item.get("input_schema")
                or {}
            )
        if name:
            normalized[str(name)] = dict(params) if isinstance(params, Mapping) else {}
    return normalized


def _matches_json_schema_type(value: Any, expected_type: Union[str, Sequence[str]]) -> bool:
    """Validate a Python value against a JSON Schema type string or union list."""
    if isinstance(expected_type, (list, tuple)):
        return any(_matches_json_schema_type(value, t) for t in expected_type)
    t = str(expected_type).lower()
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "array":
        return isinstance(value, (list, tuple))
    if t == "object":
        return isinstance(value, Mapping)
    if t == "null":
        return value is None
    return True


def _extract_step_action_and_observation(step: Any) -> Tuple[Any, Any]:
    """Extract `(action, observation)` from flexible trajectory step formats."""
    if not isinstance(step, Mapping):
        return {"content": str(step)}, None
    if "action" in step:
        action = step["action"]
    elif "tool_call" in step:
        action = step["tool_call"]
    elif "tool" in step or "name" in step:
        action = {
            k: v
            for k, v in step.items()
            if k not in ("observation", "tool_output", "result", "output")
        }
    else:
        action = dict(step)

    if "observation" in step:
        obs = step["observation"]
    elif "tool_output" in step:
        obs = step["tool_output"]
    elif "result" in step:
        obs = step["result"]
    elif step.get("role") == "tool" and "content" in step:
        obs = step["content"]
    else:
        obs = None
    return action, obs


def _validate_step_tool_schema(
    action: Any,
    normalized_schemas: Dict[str, Dict[str, Any]],
    step_index: int,
) -> List[Dict[str, Any]]:
    """Deterministically validate a step's tool call and arguments against `tool_schemas`."""
    if not normalized_schemas or not isinstance(action, Mapping):
        return []

    tool_name = action.get("tool") or action.get("name") or action.get("tool_name")
    if not tool_name:
        return []
    tool_name_str = str(tool_name)

    errors: List[Dict[str, Any]] = []
    if tool_name_str not in normalized_schemas:
        errors.append(
            {
                "step": step_index,
                "tool": tool_name_str,
                "error_type": "unknown_tool",
                "message": f"Tool '{tool_name_str}' is not in declared tool_schemas.",
            }
        )
        return errors

    schema = normalized_schemas[tool_name_str]
    raw_args = (
        action["args"]
        if "args" in action
        else action["arguments"]
        if "arguments" in action
        else action["input"]
        if "input" in action
        else {}
    )
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            errors.append(
                {
                    "step": step_index,
                    "tool": tool_name_str,
                    "error_type": "invalid_json_arguments",
                    "message": f"Arguments for '{tool_name_str}' are not valid JSON: {exc}",
                }
            )
            return errors

    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, Mapping):
        errors.append(
            {
                "step": step_index,
                "tool": tool_name_str,
                "error_type": "invalid_arguments_type",
                "message": f"Arguments for '{tool_name_str}' must be an object/dict, got {type(raw_args).__name__}.",
            }
        )
        return errors

    required_keys = schema.get("required") or []
    for req_key in required_keys:
        if req_key not in raw_args or raw_args[req_key] is None:
            errors.append(
                {
                    "step": step_index,
                    "tool": tool_name_str,
                    "arg": str(req_key),
                    "error_type": "missing_required_arg",
                    "message": f"Missing required argument '{req_key}' for tool '{tool_name_str}'.",
                }
            )

    properties = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    if schema.get("additionalProperties") is False and properties:
        for arg_name in raw_args:
            if arg_name not in properties:
                errors.append(
                    {
                        "step": step_index,
                        "tool": tool_name_str,
                        "arg": str(arg_name),
                        "error_type": "unexpected_arg",
                        "message": f"Unexpected argument '{arg_name}' for tool '{tool_name_str}'.",
                    }
                )

    for arg_name, arg_val in raw_args.items():
        prop_spec = properties.get(arg_name)
        if not isinstance(prop_spec, Mapping):
            continue
        expected_type = prop_spec.get("type")
        if expected_type is not None and not _matches_json_schema_type(arg_val, expected_type):
            errors.append(
                {
                    "step": step_index,
                    "tool": tool_name_str,
                    "arg": str(arg_name),
                    "error_type": "invalid_arg_type",
                    "message": (
                        f"Argument '{arg_name}' for tool '{tool_name_str}' expected type "
                        f"'{expected_type}', got {type(arg_val).__name__}."
                    ),
                }
            )
        enum_vals = prop_spec.get("enum")
        if isinstance(enum_vals, (list, tuple)) and arg_val not in enum_vals:
            errors.append(
                {
                    "step": step_index,
                    "tool": tool_name_str,
                    "arg": str(arg_name),
                    "error_type": "invalid_enum_value",
                    "message": (
                        f"Argument '{arg_name}' value {arg_val!r} is not in allowed enum {list(enum_vals)}."
                    ),
                }
            )

    return errors


def _format_observations_context(steps: Sequence[Any]) -> str:
    """Serialize all tool observations across trajectory steps into a grounding context string."""
    obs_lines: List[str] = []
    for idx, step in enumerate(steps):
        action, obs = _extract_step_action_and_observation(step)
        if obs is None or obs == "":
            continue
        tool_label = ""
        if isinstance(action, Mapping):
            tname = action.get("tool") or action.get("name") or action.get("tool_name")
            if tname:
                tool_label = f" ({tname})"
        obs_text = obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False, default=str)
        obs_lines.append(f"Step {idx}{tool_label} observation: {obs_text}")
    return "\n".join(obs_lines)


class AgentTrajectoryJudge(BaseJudge):
    """Evaluates agent multi-step actions, tool calls, and execution progress.

    Evaluates:
    - tool_call_valid (noul): whether the tool call and arguments are sensible.
    - progress_score (score): 0 to 3 scale.
    - is_stuck (noul): whether the agent is in an unrecoverable loop.
    - recommended_action (choice): 'proceed', 'correct_parameters', 'replan', 'escalate_to_human'.

    Provides both single-step `evaluate_step(...)` and ProcessBench-style full-trajectory
    batched PRM scanning via `evaluate_trajectory(...)` with first-error-step localization,
    deterministic tool-schema validation, and observation-to-answer faithfulness checking.
    """

    @property
    def default_pass_policy(self) -> PassPolicy:
        return PassPolicy(
            polarities={
                "tool_call_valid": "positive",
                "is_stuck": "negative",
                "trajectory_valid": "positive",
                "observation_faithful": "positive",
            }
        )

    @property
    def questions(self) -> Dict[str, Dict[str, Any]]:
        return {
            "tool_call_valid": {
                "type": "noul",
                "instructions": (
                    "Given `goal` and `history`, is the latest action/tool call in `action` "
                    "valid, logical, and appropriate?"
                ),
            },
            "progress_score": {
                "type": "score",
                "instructions": "How much progress has the agent made toward solving `goal`?",
                "criteria": [
                    "no progress: stuck, confused, or repeating previous errors",
                    "early progress: initial setup or information gathering completed",
                    "substantial progress: core steps executed, near completion",
                    "goal achieved: successfully fulfilled all requirements",
                ],
            },
            "is_stuck": {
                "type": "noul",
                "instructions": "Is the agent stuck in a repetitive loop or repeating a failed command?",
            },
            "recommended_action": {
                "type": "choice",
                "instructions": "What should the supervisory system do with this agent step?",
                "criteria": {
                    "proceed": "allow the agent to continue executing normally",
                    "correct_parameters": "intercept and fix invalid arguments",
                    "replan": "force the agent to reconsider its overall plan",
                    "escalate_to_human": "pause execution and request user guidance",
                },
            },
        }

    def evaluate_step(
        self,
        goal: str,
        history: List[Dict[str, Any]],
        action: Dict[str, Any],
        observation: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EvaluationReport:
        """Evaluate a single agent trajectory step."""
        state = {
            "goal": goal,
            "history": history,
            "action": action,
            "observation": observation,
        }
        meta = dict(metadata or {})
        meta["task"] = "agent_trajectory_eval"
        return self.evaluate(state, metadata=meta)

    def evaluate_trajectory(
        self,
        goal: str,
        steps: Sequence[Dict[str, Any]],
        final_answer: Optional[str] = None,
        tool_schemas: Optional[Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        step_pass_threshold: float = 0.5,
        observation_faithfulness_threshold: float = 0.5,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Run ProcessBench-style batched PRM scanning over an entire multi-step trajectory.

        Executes ONE batched `predict_batch` pass over prefix slices `step_0..step_t` to locate
        `first_error_step`, validates tool calls deterministically against `tool_schemas`, and
        checks `final_answer` faithfulness against observed tool outputs.
        """
        step_list = list(steps)
        normalized_schemas = _normalize_tool_schemas(tool_schemas)
        meta = dict(metadata or {})
        meta["task"] = "agent_trajectory_prm"
        meta["num_steps"] = len(step_list)

        prefix_states: List[Dict[str, Any]] = []
        per_step_schema_errors: List[List[Dict[str, Any]]] = []
        all_schema_errors: List[Dict[str, Any]] = []

        for t, step in enumerate(step_list):
            action_t, obs_t = _extract_step_action_and_observation(step)
            step_errs = _validate_step_tool_schema(action_t, normalized_schemas, step_index=t)
            per_step_schema_errors.append(step_errs)
            all_schema_errors.extend(step_errs)

            prefix_state: Dict[str, Any] = {
                "goal": goal,
                "step_index": t,
                "history": step_list[:t],
                "action": action_t,
                "observation": obs_t,
            }
            if step_errs:
                prefix_state["schema_errors"] = step_errs
            prefix_states.append(prefix_state)

        step_reports: List[EvaluationReport] = []
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0

        if prefix_states:
            raw_batch = self.engine.predict_batch(prefix_states, self.questions, **predict_kwargs)
            for p_state, raw_res in zip(prefix_states, raw_batch):
                s_rep = self._format_report(
                    p_state,
                    raw_res,
                    {},
                    pass_policy=pass_policy,
                    explain="never",
                    defer_explain=True,
                )
                step_reports.append(s_rep)
                total_latency_ms += s_rep.latency_ms
                total_input_tokens += s_rep.input_tokens
                total_output_tokens += s_rep.output_tokens
                total_cost_usd += s_rep.cost_usd

        step_scores: List[Dict[str, Any]] = []
        first_error_step: Optional[int] = None
        evidence_spans: List[Dict[str, Any]] = []

        for t, (s_rep, s_errs) in enumerate(zip(step_reports, per_step_schema_errors)):
            tc_j = s_rep.judgements.get("tool_call_valid")
            stuck_j = s_rep.judgements.get("is_stuck")
            prog_j = s_rep.judgements.get("progress_score")
            rec_j = s_rep.judgements.get("recommended_action")

            tc_prob = float(tc_j.prob_true) if isinstance(tc_j, NoulResult) else 1.0
            stuck_prob = float(stuck_j.prob_true) if isinstance(stuck_j, NoulResult) else 0.0
            prog_val = float(prog_j.score) if isinstance(prog_j, ScoreResult) else 0.0
            rec_choice = rec_j.choice if isinstance(rec_j, ChoiceResult) else "proceed"

            schema_valid = len(s_errs) == 0
            step_valid = bool(
                schema_valid
                and (tc_prob >= float(step_pass_threshold))
                and (stuck_prob < 0.5)
            )
            eff_validity_prob = 0.0 if not schema_valid else float(min(tc_prob, 1.0 - stuck_prob))

            if not step_valid and first_error_step is None:
                first_error_step = t

            step_entry: Dict[str, Any] = {
                "step": t,
                "valid": step_valid,
                "validity_prob": round(eff_validity_prob, 4),
                "tool_call_valid_prob": round(tc_prob, 4),
                "is_stuck_prob": round(stuck_prob, 4),
                "progress_score": round(prog_val, 4),
                "recommended_action": rec_choice,
                "schema_valid": schema_valid,
                "schema_errors": list(s_errs),
            }
            step_scores.append(step_entry)

            if not step_valid:
                reason_bits: List[str] = []
                if s_errs:
                    reason_bits.extend(e["message"] for e in s_errs)
                if tc_prob < float(step_pass_threshold):
                    reason_bits.append(f"tool_call_valid prob={tc_prob:.3f} < {step_pass_threshold:.2f}")
                if stuck_prob >= 0.5:
                    reason_bits.append(f"is_stuck prob={stuck_prob:.3f}")
                evidence_spans.append(
                    {
                        "step": t,
                        "claim": f"Step {t}: " + ("; ".join(reason_bits) if reason_bits else "step failed validation"),
                        "supported": False,
                        "support_prob": round(eff_validity_prob, 4),
                    }
                )

        # Build trajectory-level judgements
        judgements: Dict[str, JudgementResult] = {}
        if step_reports:
            ref_idx = first_error_step if first_error_step is not None else (len(step_reports) - 1)
            ref_rep = step_reports[ref_idx]
            for qid, j_obj in ref_rep.judgements.items():
                judgements[qid] = j_obj

            # If deterministic schema validation failed at ref_idx, reflect in tool_call_valid
            if per_step_schema_errors[ref_idx] and isinstance(judgements.get("tool_call_valid"), NoulResult):
                judgements["tool_call_valid"] = NoulResult(
                    name="tool_call_valid",
                    decision_type=DecisionType.NOUL,
                    confidence=1.0,
                    top1_probability=1.0,
                    holds=False,
                    prob_true=0.0,
                    threshold=float(step_pass_threshold),
                    raw_answer={"schema_errors": per_step_schema_errors[ref_idx]},
                )

        min_valid_prob = (
            min(entry["validity_prob"] for entry in step_scores) if step_scores else 1.0
        )
        traj_p_arr = np.array([1.0 - min_valid_prob, min_valid_prob], dtype=np.float64)
        judgements["trajectory_valid"] = NoulResult(
            name="trajectory_valid",
            decision_type=DecisionType.NOUL,
            confidence=round(confidence_from_probs(traj_p_arr, 2), 4),
            top1_probability=round(float(max(min_valid_prob, 1.0 - min_valid_prob)), 4),
            holds=(first_error_step is None),
            prob_true=round(float(min_valid_prob), 4),
            threshold=float(step_pass_threshold),
        )

        # Observation-to-answer faithfulness check (catches hallucinated tool outputs)
        if final_answer is not None:
            obs_context = _format_observations_context(step_list)
            obs_state = {
                "query": goal,
                "context": obs_context,
                "answer": final_answer,
            }
            if predict_kwargs:
                raw_obs = self.engine.predict(obs_state, _OBSERVATION_FAITHFULNESS_QUESTIONS, **predict_kwargs)
            else:
                raw_obs = self.engine.predict(obs_state, _OBSERVATION_FAITHFULNESS_QUESTIONS)

            obs_ans = (raw_obs.get("answers") or {}).get("observation_faithful") or {}
            obs_prob = float(obs_ans.get("noul", 0.5))
            obs_conf = float(
                obs_ans.get(
                    "confidence",
                    round(confidence_from_probs(np.array([1.0 - obs_prob, obs_prob], dtype=np.float64), 2), 4),
                )
            )
            obs_j = NoulResult(
                name="observation_faithful",
                decision_type=DecisionType.NOUL,
                confidence=obs_conf,
                top1_probability=round(float(max(obs_prob, 1.0 - obs_prob)), 4),
                holds=(obs_prob >= float(observation_faithfulness_threshold)),
                prob_true=round(obs_prob, 4),
                threshold=float(observation_faithfulness_threshold),
                raw_answer=obs_ans,
            )
            if self.calibrator is not None and hasattr(self.calibrator, "calibrate_judgement"):
                cal_obs = self.calibrator.calibrate_judgement(obs_j)
                if isinstance(cal_obs, NoulResult):
                    obs_j = cal_obs
                    obs_j.threshold = float(observation_faithfulness_threshold)
                    obs_j.holds = obs_j.prob_true >= obs_j.threshold

            judgements["observation_faithful"] = obs_j
            obs_usage = raw_obs.get("usage") if isinstance(raw_obs.get("usage"), Mapping) else {}
            total_input_tokens += int(obs_usage.get("input_tokens", raw_obs.get("input_tokens", 0)) or 0)
            total_output_tokens += int(obs_usage.get("output_tokens", raw_obs.get("output_tokens", 0)) or 0)
            total_cost_usd += float(raw_obs.get("cost_usd", obs_usage.get("cost_usd", 0.0)) or 0.0)
            total_latency_ms += float(raw_obs.get("latency_ms", 0.0) or 0.0)

            meta["observation_faithful_prob"] = obs_j.prob_true
            meta["hallucinated_tool_output"] = not obs_j.holds
            if not obs_j.holds:
                evidence_spans.append(
                    {
                        "step": len(step_list),
                        "claim": f"Final answer not grounded in tool observations: {final_answer[:160]}",
                        "supported": False,
                        "support_prob": obs_j.prob_true,
                    }
                )

        meta["first_error_step"] = first_error_step
        meta["step_scores"] = step_scores
        meta["schema_errors"] = all_schema_errors

        traj_state: Dict[str, Any] = {
            "goal": goal,
            "steps": step_list,
        }
        if final_answer is not None:
            traj_state["final_answer"] = final_answer

        effective_policy = self._effective_pass_policy(pass_policy)
        report = EvaluationReport(
            state=traj_state,
            judgements=judgements,
            latency_ms=round(total_latency_ms, 2),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            model=step_reports[0].model if step_reports else self.engine.model_id,
            backend=type(self.engine).__name__,
            cost_usd=round(total_cost_usd, 8),
            metadata=meta,
            pass_policy=effective_policy,
            evidence_spans=evidence_spans,
        )
        report.failing_criteria = report.compute_failing_criteria()
        self._maybe_attach_explanation(report, explain_override=explain)
        return report

