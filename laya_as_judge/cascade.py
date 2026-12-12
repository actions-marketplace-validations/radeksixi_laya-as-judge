"""Speculative / Cascaded judging combining fast local Laya with Tier 2 Decision/LLM fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple, Union

import numpy as np

from .calibration import PRICING_PROFILES, PricingProfile
from .engine.base import confidence_from_probs
from .judges.base import (
    VALID_EXPLAIN_MODES,
    BaseJudge,
    build_structured_rationale,
    invoke_explainer_hook,
)
from .types import ChoiceResult, DecisionType, EvaluationReport, NoulResult, ScoreResult

logger = logging.getLogger("laya_as_judge")

VALID_ROUTING_METRICS = frozenset(
    {"min_top1_prob", "min_margin", "mean", "mean_top1_prob", "top1_prob", "entropy", "action_head"}
)

MULTIMODAL_STATE_KEYS: Set[str] = {
    "image",
    "images",
    "screenshot",
    "screenshots",
    "audio",
    "video",
    "frames",
    "pixel_values",
}


def has_unsupported_modality(state: Any) -> bool:
    """Detect whether `state` carries non-text media (images, audio, video) unsupported by text-only models."""
    if isinstance(state, dict):
        for k, v in state.items():
            if str(k).lower() in MULTIMODAL_STATE_KEYS and v not in (None, "", [], {}):
                return True
    return False


def _judgement_margin(j: Any) -> float:
    """Compute top-1 minus top-2 probability margin p_(1) - p_(2) in [0, 1]."""
    if isinstance(j, NoulResult):
        return float(abs(2.0 * float(j.prob_true) - 1.0))
    if isinstance(j, ChoiceResult) and j.probabilities:
        vals = sorted((float(v) for v in j.probabilities.values()), reverse=True)
        return float(np.clip(vals[0] - (vals[1] if len(vals) > 1 else 0.0), 0.0, 1.0))
    if isinstance(j, ScoreResult) and j.level_probabilities:
        vals = sorted((float(v) for v in j.level_probabilities.values()), reverse=True)
        return float(np.clip(vals[0] - (vals[1] if len(vals) > 1 else 0.0), 0.0, 1.0))
    top1 = float(j.top1_probability if j.top1_probability is not None else j.confidence)
    return float(np.clip(2.0 * top1 - 1.0, 0.0, 1.0))


class CascadedJudge:
    """Speculative / Cascaded Judge architecture.

    Tier 1 (Laya): Evaluates locally in ~7-35ms at $0.00 cost.
    Tier 2 (Cloud Decision API e.g. Gemini Decision 1 / Jev 1.14, Reasoning Judge, or Frontier LLM):
    Invoked only when:
      1. `state` contains non-text modalities (`image`/`audio`/`video`) AND Tier-1 engine
         does not declare `supports_multimodal=True`, OR
      2. Laya's calibrated routing score falls below `confidence_threshold`.

    Supported `routing_metric` modes:
      - `"min_top1_prob"` (default): Minimum Top-1 probability (`min_q max_i p_{q,i}`) across
        all criteria so an easy `0.99` criterion never masks an uncertain `0.50` coin-flip criterion.
      - `"min_margin"`: Minimum probability margin (`min_q (p_(1) - p_(2))`) across all criteria.
      - `"mean"` / `"mean_top1_prob"`: Opt-in legacy average Top-1 probability across criteria.
      - `"top1_prob"`: Alias for `"min_top1_prob"`.
      - `"entropy"`: Routes on normalized Shannon entropy `1 - H(p)/ln(K)`.
      - `"action_head"`: Routes on `1 - max(act_probability)` from Laya's RL escalation head.
    """

    def __init__(
        self,
        tier1_judge: BaseJudge,
        tier2_llm_judge_fn: Optional[
            Union[
                Callable[[Union[str, Dict[str, Any], List[Any]], Dict[str, Any]], Dict[str, Any]],
                Any,
            ]
        ] = None,
        confidence_threshold: float = 0.75,
        estimated_llm_cost_per_eval: float = 0.03,
        estimated_llm_latency_ms: float = 2000.0,
        routing_metric: str = "min_top1_prob",
        escalate_multimodal: bool = True,
        tier2_pricing: Optional[Union[str, PricingProfile]] = None,
        tier2_batch_fn: Optional[
            Callable[[List[Union[str, Dict[str, Any], List[Any]]], Dict[str, Any]], List[Dict[str, Any]]]
        ] = None,
        tier2_max_workers: int = 8,
        explain: str = "never",
        explainer: Optional[Any] = None,
    ):
        if routing_metric not in VALID_ROUTING_METRICS:
            raise ValueError(
                f"Unknown routing_metric '{routing_metric}'; expected one of {sorted(VALID_ROUTING_METRICS)}"
            )
        if explain not in VALID_EXPLAIN_MODES:
            raise ValueError(
                f"Unknown explain mode '{explain}'; expected one of {sorted(VALID_EXPLAIN_MODES)}"
            )
        self.tier1_judge = tier1_judge
        self.tier2_llm_judge_fn = tier2_llm_judge_fn
        self.tier2_batch_fn = tier2_batch_fn
        self.tier2_max_workers = max(1, int(tier2_max_workers))
        self.confidence_threshold = float(confidence_threshold)
        self.estimated_llm_cost_per_eval = float(estimated_llm_cost_per_eval)
        self.estimated_llm_latency_ms = float(estimated_llm_latency_ms)
        self.routing_metric = routing_metric
        self.escalate_multimodal = bool(escalate_multimodal)
        self.explain = explain
        self.explainer = explainer

        if isinstance(tier2_pricing, str):
            if tier2_pricing not in PRICING_PROFILES:
                raise ValueError(f"Unknown tier2_pricing profile '{tier2_pricing}'")
            self.tier2_pricing: Optional[PricingProfile] = PRICING_PROFILES[tier2_pricing]
        else:
            self.tier2_pricing = tier2_pricing

        self._stats_lock = threading.RLock()
        self.stats: Dict[str, Any] = {
            "total_evals": 0,
            "tier1_resolved": 0,
            "tier2_escalated": 0,
            "multimodal_escalated": 0,
            "total_input_tokens": 0,
            "tier2_input_tokens": 0,
            "total_output_tokens": 0,
            "tier2_output_tokens": 0,
            "total_cost_usd": 0.0,
            "total_cost_saved_usd": 0.0,
            "total_latency_ms": 0.0,
        }

    def _tier1_supports_multimodal(self) -> bool:
        engine = getattr(self.tier1_judge, "engine", None)
        return bool(getattr(engine, "supports_multimodal", False))

    def _has_tier2(self) -> bool:
        return self.tier2_llm_judge_fn is not None or self.tier2_batch_fn is not None

    def _should_route_multimodal_direct(self, state: Any) -> bool:
        return bool(
            self.escalate_multimodal
            and not self._tier1_supports_multimodal()
            and self._has_tier2()
            and has_unsupported_modality(state)
        )

    def _compute_routing_score(self, report: EvaluationReport) -> float:
        """Compute scalar confidence score in [0, 1] according to `self.routing_metric`."""
        if not report.judgements:
            return 0.0
        if self.routing_metric == "entropy":
            return report.average_confidence
        if self.routing_metric in ("mean", "mean_top1_prob"):
            return report.average_top1_probability
        if self.routing_metric == "min_margin":
            return min(_judgement_margin(j) for j in report.judgements.values())
        if self.routing_metric == "action_head":
            act_probs = [
                j.action_probability for j in report.judgements.values() if j.action_probability is not None
            ]
            if act_probs:
                return float(np.clip(1.0 - max(act_probs), 0.0, 1.0))
        # Default ("min_top1_prob" and "top1_prob"): worst-case criterion top-1 probability
        return min(
            float(j.top1_probability if j.top1_probability is not None else j.confidence)
            for j in report.judgements.values()
        )

    def _estimate_baseline_cost(self, input_tokens: int, output_tokens: Optional[int] = None) -> float:
        if self.tier2_pricing is not None:
            return self.tier2_pricing.compute_cost(input_tokens, output_tokens=output_tokens, eval_count=1)
        return self.estimated_llm_cost_per_eval

    def _invoke_tier2_single(self, state: Union[str, Dict[str, Any], List[Any]]) -> Tuple[Dict[str, Any], float]:
        """Invoke Tier-2 for a single item, supporting callable or DecisionEngine objects."""
        t0 = time.perf_counter()
        if self.tier2_llm_judge_fn is not None:
            if hasattr(self.tier2_llm_judge_fn, "predict") and callable(self.tier2_llm_judge_fn.predict):
                res = self.tier2_llm_judge_fn.predict(state, self.tier1_judge.questions)
            else:
                res = self.tier2_llm_judge_fn(state, self.tier1_judge.questions)
        elif self.tier2_batch_fn is not None:
            batch_res = self.tier2_batch_fn([state], self.tier1_judge.questions)
            res = batch_res[0] if batch_res else {}
        else:
            res = {}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(res, Mapping) and res.get("latency_ms") is not None:
            reported_lat = float(res["latency_ms"])
            if reported_lat > 0.0:
                elapsed_ms = max(elapsed_ms, reported_lat)
        return dict(res) if isinstance(res, Mapping) else {}, elapsed_ms

    def _invoke_tier2_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Execute Tier-2 escalations in a batch (native batch fn / predict_batch / concurrent pool)."""
        if not states:
            return []

        if self.tier2_batch_fn is not None:
            t0 = time.perf_counter()
            raw_list = self.tier2_batch_fn(states, self.tier1_judge.questions)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = wall_ms / max(1, len(states))
            out: List[Tuple[Dict[str, Any], float]] = []
            for item in raw_list:
                d = dict(item) if isinstance(item, Mapping) else {}
                lat = float(d.get("latency_ms", per_item_ms) or per_item_ms)
                out.append((d, lat))
            return out

        if (
            self.tier2_llm_judge_fn is not None
            and hasattr(self.tier2_llm_judge_fn, "predict_batch")
            and callable(self.tier2_llm_judge_fn.predict_batch)
        ):
            t0 = time.perf_counter()
            raw_list = self.tier2_llm_judge_fn.predict_batch(states, self.tier1_judge.questions)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = wall_ms / max(1, len(states))
            out = []
            for item in raw_list:
                d = dict(item) if isinstance(item, Mapping) else {}
                lat = float(d.get("latency_ms", per_item_ms) or per_item_ms)
                out.append((d, lat))
            return out

        if len(states) == 1 or self.tier2_max_workers <= 1:
            return [self._invoke_tier2_single(st) for st in states]

        workers = min(len(states), self.tier2_max_workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(self._invoke_tier2_single, st) for st in states]
            return [f.result() for f in futs]

    @staticmethod
    def _extract_tier2_usage(llm_result: Mapping[str, Any]) -> Tuple[int, int, Optional[float]]:
        usage = llm_result.get("usage") if isinstance(llm_result.get("usage"), Mapping) else {}
        in_toks = int(usage.get("input_tokens", llm_result.get("input_tokens", 0)) or 0)
        out_toks = int(usage.get("output_tokens", llm_result.get("output_tokens", 0)) or 0)
        cost_val: Optional[float] = None
        if llm_result.get("cost_usd") is not None:
            cost_val = float(llm_result["cost_usd"])
        elif usage.get("cost_usd") is not None:
            cost_val = float(usage["cost_usd"])
        return in_toks, out_toks, cost_val

    def _apply_tier2_answers(self, report: EvaluationReport, llm_result: Dict[str, Any]) -> None:
        """If Tier 2 returns typed Jev/Decision-API `answers`, merge them into `report.judgements`."""
        answers = llm_result.get("answers")
        if isinstance(answers, dict):
            policy = report.pass_policy
            for qid, qdef in self.tier1_judge.questions.items():
                ans = answers.get(qid)
                if not isinstance(ans, dict):
                    continue
                qtype = qdef["type"]
                if qtype == "choice":
                    probs = ans.get("probabilities", {})
                    p_arr = (
                        np.array(list(probs.values()), dtype=np.float32)
                        if probs
                        else np.array([1.0], dtype=np.float32)
                    )
                    conf = float(ans.get("confidence", confidence_from_probs(p_arr, len(p_arr))))
                    top1 = float(max(probs.values())) if probs else conf
                    report.judgements[qid] = ChoiceResult(
                        name=qid,
                        decision_type=DecisionType.CHOICE,
                        confidence=conf,
                        top1_probability=top1,
                        choice=str(ans.get("choice", "")),
                        probabilities=probs,
                        raw_answer=ans,
                    )
                elif qtype == "score":
                    probs = ans.get("probabilities", {})
                    p_arr = (
                        np.array(list(probs.values()), dtype=np.float32)
                        if probs
                        else np.array([1.0], dtype=np.float32)
                    )
                    conf = float(ans.get("confidence", confidence_from_probs(p_arr, len(p_arr))))
                    top1 = float(max(probs.values())) if probs else conf
                    report.judgements[qid] = ScoreResult(
                        name=qid,
                        decision_type=DecisionType.SCORE,
                        confidence=conf,
                        top1_probability=top1,
                        score=float(ans.get("score", 0.0)),
                        legend=ans.get("legend", {}),
                        level_probabilities=probs,
                        raw_answer=ans,
                    )
                elif qtype == "noul":
                    p_true = float(ans.get("noul", 0.5))
                    p_arr = np.array([1.0 - p_true, p_true], dtype=np.float32)
                    conf = float(ans.get("confidence", round(confidence_from_probs(p_arr, 2), 4)))
                    thr = (
                        float(policy.thresholds[qid])
                        if policy is not None and qid in policy.thresholds
                        else 0.5
                    )
                    report.judgements[qid] = NoulResult(
                        name=qid,
                        decision_type=DecisionType.NOUL,
                        confidence=conf,
                        top1_probability=float(max(p_true, 1.0 - p_true)),
                        holds=(p_true >= thr),
                        prob_true=p_true,
                        threshold=thr,
                        raw_answer=ans,
                    )

        rationale_val = llm_result.get("rationale") or llm_result.get("explanation")
        if rationale_val is not None:
            report.rationale = str(rationale_val)
        report.failing_criteria = report.compute_failing_criteria()

    def _maybe_attach_explanation(
        self,
        report: EvaluationReport,
        routing_score: Optional[float] = None,
    ) -> None:
        """Optionally attach a rationale on failure/uncertainty/always without touching passing traffic."""
        if self.explain == "never":
            return
        should_run = False
        if self.explain == "always":
            should_run = True
        elif self.explain == "on_fail":
            should_run = (not report.passed) or bool(report.failing_criteria)
        elif self.explain == "on_uncertain":
            score = routing_score if routing_score is not None else self._compute_routing_score(report)
            should_run = (not report.passed) or (score < self.confidence_threshold)

        if not should_run or report.rationale is not None:
            return

        if self.explainer is not None:
            prev_in = report.input_tokens
            prev_out = report.output_tokens
            prev_cost = report.cost_usd
            prev_lat = report.latency_ms
            rationale = invoke_explainer_hook(self.explainer, report.state, report)
            if rationale is not None:
                report.rationale = rationale
                report.metadata["explanation_source"] = "cascade_explainer_hook"
                delta_in = report.input_tokens - prev_in
                delta_out = report.output_tokens - prev_out
                delta_cost = report.cost_usd - prev_cost
                delta_lat = report.latency_ms - prev_lat
                if delta_in or delta_out or delta_cost or delta_lat:
                    with self._stats_lock:
                        self.stats["total_input_tokens"] += delta_in
                        self.stats["total_output_tokens"] += delta_out
                        self.stats["total_cost_usd"] += delta_cost
                        self.stats["total_latency_ms"] += delta_lat
                return

        report.rationale = build_structured_rationale(report)
        report.metadata["explanation_source"] = "structured_zero_token"

    def _build_direct_multimodal_report(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        llm_result: Dict[str, Any],
        llm_latency_ms: float,
        metadata: Optional[Dict[str, Any]],
    ) -> EvaluationReport:
        t2_in, t2_out, explicit_cost = self._extract_tier2_usage(llm_result)
        cost_basis_in = t2_in if t2_in > 0 else 512
        cost = (
            explicit_cost
            if explicit_cost is not None
            else self._estimate_baseline_cost(cost_basis_in, output_tokens=t2_out if t2_out > 0 else None)
        )
        with self._stats_lock:
            self.stats["total_evals"] += 1
            self.stats["tier2_escalated"] += 1
            self.stats["multimodal_escalated"] += 1
            self.stats["total_input_tokens"] += t2_in
            self.stats["tier2_input_tokens"] += t2_in
            self.stats["total_output_tokens"] += t2_out
            self.stats["tier2_output_tokens"] += t2_out
            self.stats["total_latency_ms"] += llm_latency_ms
            self.stats["total_cost_usd"] += cost

        meta = dict(metadata or {})
        meta.update(
            {
                "speculative_tier": "tier2_llm",
                "escalated_to_llm": True,
                "escalation_reason": "unsupported_modality",
                "routing_metric": self.routing_metric,
                "confidence_threshold": self.confidence_threshold,
                "tier2_llm_result": llm_result,
                "tier2_input_tokens": t2_in,
                "tier2_output_tokens": t2_out,
            }
        )
        rep = EvaluationReport(
            state=state,
            judgements={},
            latency_ms=round(llm_latency_ms, 2),
            input_tokens=t2_in,
            output_tokens=t2_out,
            model=str(llm_result.get("model", "cascaded (tier2=multimodal-judge)")),
            backend="Tier2Escalation",
            cost_usd=round(cost, 8),
            metadata=meta,
            pass_policy=self.tier1_judge._effective_pass_policy(),
        )
        self._apply_tier2_answers(rep, llm_result)
        self._maybe_attach_explanation(rep, routing_score=0.0)
        return rep

    def _finalize_escalated_report(
        self,
        report: EvaluationReport,
        llm_result: Dict[str, Any],
        llm_latency_ms: float,
        routing_score: float,
    ) -> EvaluationReport:
        t1_in = int(report.input_tokens)
        t1_out = int(report.output_tokens)
        t1_cost = float(report.cost_usd)

        t2_in, t2_out, explicit_cost = self._extract_tier2_usage(llm_result)
        t2_cost = (
            explicit_cost
            if explicit_cost is not None
            else self._estimate_baseline_cost(
                t2_in if t2_in > 0 else t1_in,
                output_tokens=t2_out if t2_out > 0 else None,
            )
        )
        total_latency = float(report.latency_ms) + float(llm_latency_ms)
        total_cost = round(t1_cost + t2_cost, 8)

        with self._stats_lock:
            self.stats["tier2_escalated"] += 1
            self.stats["total_input_tokens"] += t2_in
            self.stats["tier2_input_tokens"] += t2_in
            self.stats["total_output_tokens"] += t2_out
            self.stats["tier2_output_tokens"] += t2_out
            self.stats["total_latency_ms"] += total_latency
            self.stats["total_cost_usd"] += total_cost

        self._apply_tier2_answers(report, llm_result)
        report.input_tokens = t1_in + t2_in
        report.output_tokens = t1_out + t2_out
        report.latency_ms = round(total_latency, 2)
        report.cost_usd = total_cost
        t2_model = llm_result.get("model", "llm-judge")
        report.model = f"cascaded (tier1={report.model}, tier2={t2_model})"
        report.metadata["speculative_tier"] = "tier2_llm"
        report.metadata["escalated_to_llm"] = True
        report.metadata["escalation_reason"] = "low_confidence"
        report.metadata["tier2_llm_result"] = llm_result
        report.metadata["tier2_input_tokens"] = t2_in
        report.metadata["tier2_output_tokens"] = t2_out
        report.metadata["tier2_cost_usd"] = round(t2_cost, 8)
        self._maybe_attach_explanation(report, routing_score=routing_score)
        return report

    def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        metadata: Optional[Dict[str, Any]] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Run speculative cascaded evaluation."""
        # Step 0: Direct modality gate for image/audio/video states when Tier-1 is text-only
        if self._should_route_multimodal_direct(state):
            llm_result, llm_latency_ms = self._invoke_tier2_single(state)
            return self._build_direct_multimodal_report(state, llm_result, llm_latency_ms, metadata)

        # Step 1: Run fast local Tier-1 judge
        report = self.tier1_judge.evaluate(state, metadata=metadata, **predict_kwargs)
        routing_score = self._compute_routing_score(report)
        baseline_cost = self._estimate_baseline_cost(report.input_tokens)

        with self._stats_lock:
            self.stats["total_evals"] += 1
            self.stats["total_input_tokens"] += report.input_tokens
            self.stats["total_output_tokens"] += report.output_tokens

        report.metadata["speculative_tier"] = "tier1_laya"
        report.metadata["average_confidence"] = report.average_confidence
        report.metadata["average_top1_probability"] = report.average_top1_probability
        report.metadata["routing_metric"] = self.routing_metric
        report.metadata["routing_score"] = routing_score
        report.metadata["confidence_threshold"] = self.confidence_threshold

        # Step 2: Check calibrated routing threshold
        if routing_score >= self.confidence_threshold or not self._has_tier2():
            with self._stats_lock:
                self.stats["tier1_resolved"] += 1
                self.stats["total_cost_usd"] += report.cost_usd
                self.stats["total_cost_saved_usd"] += max(0.0, baseline_cost - report.cost_usd)
                self.stats["total_latency_ms"] += report.latency_ms
            report.metadata["escalated_to_llm"] = False
            self._maybe_attach_explanation(report, routing_score=routing_score)
            return report

        # Step 3: Low confidence -> Escalate to Tier 2 judge
        logger.info(
            "Low %s score (%.2f < %.2f). Escalating state to Tier 2 judge...",
            self.routing_metric,
            routing_score,
            self.confidence_threshold,
        )
        llm_result, llm_latency_ms = self._invoke_tier2_single(state)
        return self._finalize_escalated_report(report, llm_result, llm_latency_ms, routing_score)

    def evaluate_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        **predict_kwargs: Any,
    ) -> List[EvaluationReport]:
        """Batched speculative cascade: batch Tier-1 first, then batch all Tier-2 escalations."""
        if not states:
            return []

        results: List[Optional[EvaluationReport]] = [None] * len(states)
        mm_indices: List[int] = []
        mm_states: List[Union[str, Dict[str, Any], List[Any]]] = []
        mm_metas: List[Dict[str, Any]] = []

        t1_indices: List[int] = []
        t1_states: List[Union[str, Dict[str, Any], List[Any]]] = []
        t1_metas: List[Dict[str, Any]] = []

        for idx, st in enumerate(states):
            meta = dict(metadatas[idx]) if metadatas and idx < len(metadatas) else {}
            if self._should_route_multimodal_direct(st):
                mm_indices.append(idx)
                mm_states.append(st)
                mm_metas.append(meta)
            else:
                t1_indices.append(idx)
                t1_states.append(st)
                t1_metas.append(meta)

        # 1. Batch all direct multimodal Tier-2 escalations
        if mm_states:
            mm_t2_results = self._invoke_tier2_batch(mm_states)
            for orig_idx, st, meta, (llm_res, llm_lat) in zip(mm_indices, mm_states, mm_metas, mm_t2_results):
                results[orig_idx] = self._build_direct_multimodal_report(st, llm_res, llm_lat, meta)

        # 2. Batch Tier-1 evaluations, then batch all low-confidence Tier-2 escalations together
        if t1_states:
            t1_reports = self.tier1_judge.evaluate_batch(t1_states, metadatas=t1_metas, **predict_kwargs)
            esc_indices: List[int] = []
            esc_states: List[Union[str, Dict[str, Any], List[Any]]] = []
            esc_reports: List[EvaluationReport] = []
            esc_scores: List[float] = []

            for orig_idx, st, report in zip(t1_indices, t1_states, t1_reports):
                routing_score = self._compute_routing_score(report)
                baseline_cost = self._estimate_baseline_cost(report.input_tokens)

                with self._stats_lock:
                    self.stats["total_evals"] += 1
                    self.stats["total_input_tokens"] += report.input_tokens
                    self.stats["total_output_tokens"] += report.output_tokens

                report.metadata["speculative_tier"] = "tier1_laya"
                report.metadata["average_confidence"] = report.average_confidence
                report.metadata["average_top1_probability"] = report.average_top1_probability
                report.metadata["routing_metric"] = self.routing_metric
                report.metadata["routing_score"] = routing_score
                report.metadata["confidence_threshold"] = self.confidence_threshold

                if routing_score >= self.confidence_threshold or not self._has_tier2():
                    with self._stats_lock:
                        self.stats["tier1_resolved"] += 1
                        self.stats["total_cost_usd"] += report.cost_usd
                        self.stats["total_cost_saved_usd"] += max(0.0, baseline_cost - report.cost_usd)
                        self.stats["total_latency_ms"] += report.latency_ms
                    report.metadata["escalated_to_llm"] = False
                    self._maybe_attach_explanation(report, routing_score=routing_score)
                    results[orig_idx] = report
                else:
                    esc_indices.append(orig_idx)
                    esc_states.append(st)
                    esc_reports.append(report)
                    esc_scores.append(routing_score)

            if esc_states:
                esc_t2_results = self._invoke_tier2_batch(esc_states)
                for orig_idx, report, score, (llm_res, llm_lat) in zip(
                    esc_indices, esc_reports, esc_scores, esc_t2_results
                ):
                    results[orig_idx] = self._finalize_escalated_report(report, llm_res, llm_lat, score)

        return [r for r in results if r is not None]

    def summary(self) -> Dict[str, Any]:
        """Thread-safe summary of cascade performance and cost savings."""
        with self._stats_lock:
            snap = dict(self.stats)

        total = max(1, int(snap["total_evals"]))
        tier1_pct = (snap["tier1_resolved"] / total) * 100.0
        escalation_pct = (snap["tier2_escalated"] / total) * 100.0

        return {
            "total_evaluations": snap["total_evals"],
            "routing_metric": self.routing_metric,
            "confidence_threshold": self.confidence_threshold,
            "tier1_resolved_count": snap["tier1_resolved"],
            "tier1_resolved_percent": round(tier1_pct, 1),
            "tier2_escalated_count": snap["tier2_escalated"],
            "tier2_escalation_percent": round(escalation_pct, 1),
            "multimodal_escalated_count": snap["multimodal_escalated"],
            "total_input_tokens": snap["total_input_tokens"],
            "tier2_input_tokens": snap["tier2_input_tokens"],
            "total_output_tokens": snap["total_output_tokens"],
            "tier2_output_tokens": snap["tier2_output_tokens"],
            "total_cost_usd": round(float(snap["total_cost_usd"]), 6),
            "total_cost_saved_usd": round(float(snap["total_cost_saved_usd"]), 6),
            "average_latency_ms": round(float(snap["total_latency_ms"]) / total, 2),
        }

