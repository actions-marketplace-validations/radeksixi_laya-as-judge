"""Base judge class, result transformation, PassPolicy, explainability hooks, and `.align()`."""

from __future__ import annotations

import abc
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..engine import BaseDecisionEngine, confidence_from_probs, get_engine
from ..types import (
    ChoiceResult,
    DecisionType,
    EvaluationReport,
    JudgementResult,
    NoulResult,
    PassPolicy,
    ScoreResult,
)

VALID_EXPLAIN_MODES = frozenset({"never", "on_fail", "on_uncertain", "always"})


def _min_top1_probability(report: EvaluationReport) -> float:
    """Return minimum Top-1 probability across all criteria in a report."""
    if not report.judgements:
        return 0.0
    return min(
        float(j.top1_probability if j.top1_probability is not None else j.confidence)
        for j in report.judgements.values()
    )


def build_structured_rationale(report: EvaluationReport) -> str:
    """Zero-token deterministic summary rationale derived purely from typed judgements and evidence spans."""
    verdict = "PASS" if report.passed else "FAIL"
    failing = list(report.failing_criteria) if report.failing_criteria else report.compute_failing_criteria()
    parts: List[str] = [f"Verdict: {verdict}."]
    if failing:
        parts.append(f"Failing criteria: {', '.join(failing)}.")

    details: List[str] = []
    for qid, j in report.judgements.items():
        if isinstance(j, NoulResult):
            details.append(f"{qid}={j.holds} (p_true={j.prob_true:.3f}, thr={j.threshold:.2f})")
        elif isinstance(j, ScoreResult):
            details.append(f"{qid}={j.score:.2f} (top1={float(j.top1_probability or j.confidence):.3f})")
        elif isinstance(j, ChoiceResult):
            details.append(f"{qid}='{j.choice}' (top1={float(j.top1_probability or j.confidence):.3f})")
    if details:
        parts.append("Judgements: " + "; ".join(details) + ".")

    if report.evidence_spans:
        unsupported = [sp for sp in report.evidence_spans if sp.get("supported") is False]
        if unsupported:
            snippets = [
                f"\"{str(sp.get('claim', ''))[:120]}\" (p_support={float(sp.get('support_prob', 0.0)):.2f})"
                for sp in unsupported[:5]
            ]
            parts.append(f"Unsupported claims ({len(unsupported)}): " + "; ".join(snippets) + ".")

    return " ".join(parts)


def invoke_explainer_hook(
    explainer: Any,
    state: Any,
    report: EvaluationReport,
) -> Optional[str]:
    """Invoke a user-supplied explainer callable or `.explain(state, report)` object.

    Supports returning either a plain `str` or a structured `dict` containing
    `"rationale"` (plus optional `"output_tokens"`, `"input_tokens"`, `"cost_usd"`, `"latency_ms"`),
    accounting any explainer usage into `report`.
    """
    if explainer is None:
        return None
    if hasattr(explainer, "explain") and callable(explainer.explain):
        res = explainer.explain(state, report)
    elif callable(explainer):
        res = explainer(state, report)
    else:
        raise TypeError("explainer must be a callable (state, report) -> str|dict or implement .explain(state, report)")

    if res is None:
        return None
    if isinstance(res, str):
        return res
    if isinstance(res, Mapping):
        rationale = res.get("rationale") or res.get("explanation") or res.get("text")
        usage = res.get("usage") if isinstance(res.get("usage"), Mapping) else {}
        extra_in = int(res.get("input_tokens", usage.get("input_tokens", 0)) or 0)
        extra_out = int(res.get("output_tokens", usage.get("output_tokens", 0)) or 0)
        extra_cost = float(res.get("cost_usd", usage.get("cost_usd", 0.0)) or 0.0)
        extra_lat = float(res.get("latency_ms", 0.0) or 0.0)
        report.input_tokens += extra_in
        report.output_tokens += extra_out
        report.cost_usd = round(float(report.cost_usd) + extra_cost, 8)
        if extra_lat > 0.0:
            report.latency_ms = round(float(report.latency_ms) + extra_lat, 2)
        if extra_out > 0 or extra_cost > 0.0:
            report.metadata["explainer_usage"] = {
                "input_tokens": extra_in,
                "output_tokens": extra_out,
                "cost_usd": extra_cost,
                "latency_ms": extra_lat,
            }
        return str(rationale) if rationale is not None else None
    return str(res)


def _extract_labeled_example(
    example: Union[Mapping[str, Any], Tuple[Any, Any]],
    criterion: str,
) -> Tuple[Any, float]:
    """Parse one labeled alignment example into `(state, numeric_human_label)`."""
    if isinstance(example, tuple) and len(example) == 2:
        state, raw_label = example
    elif isinstance(example, Mapping):
        if "state" in example:
            state = example["state"]
        elif "input" in example:
            state = example["input"]
        else:
            state = {
                k: v
                for k, v in example.items()
                if k not in ("label", "human_label", "gold", "target", "y", "labels")
            }
        if "label" in example:
            raw_label = example["label"]
        elif "human_label" in example:
            raw_label = example["human_label"]
        elif "gold" in example:
            raw_label = example["gold"]
        elif "target" in example:
            raw_label = example["target"]
        elif "y" in example:
            raw_label = example["y"]
        elif "labels" in example:
            raw_label = example["labels"]
        else:
            raise ValueError(
                "Labeled example dict must include 'label', 'human_label', 'gold', 'target', 'y', or 'labels'"
            )
    else:
        raise TypeError("Each labeled example must be a `(state, label)` tuple or a mapping")

    if isinstance(raw_label, Mapping):
        if criterion not in raw_label:
            raise KeyError(f"Criterion '{criterion}' not found in labeled example labels {list(raw_label.keys())}")
        raw_label = raw_label[criterion]

    if isinstance(raw_label, bool):
        return state, 1.0 if raw_label else 0.0
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        if low in ("true", "yes", "pass", "passed", "1", "faithful", "safe", "valid"):
            return state, 1.0
        if low in ("false", "no", "fail", "failed", "0", "hallucinated", "unsafe", "invalid"):
            return state, 0.0
    return state, float(raw_label)


class BaseJudge(abc.ABC):
    """Abstract base class for all Laya-as-a-Judge evaluators."""

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        backend: str = "auto",
        model_id: Optional[str] = None,
        pass_policy: Optional[PassPolicy] = None,
        explain: str = "never",
        explainer: Optional[Any] = None,
        uncertain_threshold: float = 0.75,
        calibrator: Optional[Any] = None,
        **engine_kwargs: Any,
    ):
        if explain not in VALID_EXPLAIN_MODES:
            raise ValueError(
                f"Invalid explain mode '{explain}'; expected one of {sorted(VALID_EXPLAIN_MODES)}"
            )
        self.pass_policy: Optional[PassPolicy] = pass_policy
        self.explain: str = explain
        self.explainer: Optional[Any] = explainer
        self.uncertain_threshold: float = float(uncertain_threshold)
        self.calibrator: Optional[Any] = calibrator

        if engine is not None:
            self.engine = engine
        else:
            self.engine = get_engine(backend=backend, model_id=model_id, **engine_kwargs)

    @property
    @abc.abstractmethod
    def questions(self) -> Dict[str, Dict[str, Any]]:
        """Dictionary of question specifications evaluated by this judge."""
        pass

    @property
    def default_pass_policy(self) -> Optional[PassPolicy]:
        """Optional judge-level default PassPolicy used when no explicit `pass_policy` is set."""
        return None

    def _effective_pass_policy(self, override: Optional[PassPolicy] = None) -> Optional[PassPolicy]:
        if override is not None:
            return override
        if self.pass_policy is not None:
            return self.pass_policy
        return self.default_pass_policy

    def _should_explain(self, report: EvaluationReport, mode: str) -> bool:
        if mode == "never":
            return False
        if mode == "always":
            return True
        if mode == "on_fail":
            return (not report.passed) or bool(report.failing_criteria)
        if mode == "on_uncertain":
            return (not report.passed) or (_min_top1_probability(report) < self.uncertain_threshold)
        return False

    def _maybe_attach_explanation(
        self,
        report: EvaluationReport,
        explain_override: Optional[str] = None,
        force_refresh_structured: bool = False,
    ) -> None:
        """Populate `report.rationale` when `explain` mode triggers."""
        mode = self.explain if explain_override is None else explain_override
        if mode not in VALID_EXPLAIN_MODES:
            raise ValueError(
                f"Invalid explain mode '{mode}'; expected one of {sorted(VALID_EXPLAIN_MODES)}"
            )
        if not self._should_explain(report, mode):
            return
        if report.rationale is not None and not force_refresh_structured:
            return

        if self.explainer is not None:
            rationale = invoke_explainer_hook(self.explainer, report.state, report)
            if rationale is not None:
                report.rationale = rationale
                report.metadata["explanation_source"] = "explainer_hook"
                return

        report.rationale = build_structured_rationale(report)
        report.metadata["explanation_source"] = "structured_zero_token"

    def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        metadata: Optional[Dict[str, Any]] = None,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Run all typed evaluation questions on the provided state.

        Args:
            state: The state / context / prompt to evaluate.
            metadata: Optional additional metadata to store in report.
            pass_policy: Optional PassPolicy override for this call.
            explain: Optional explain mode override (`"never"|"on_fail"|"on_uncertain"|"always"`).
            **predict_kwargs: Optional engine overrides (e.g. max_len, head_max_len).

        Returns:
            EvaluationReport containing typed results for every question.
        """
        defer_explain = bool(predict_kwargs.pop("_defer_explain", False))
        if predict_kwargs:
            raw_result = self.engine.predict(state, self.questions, **predict_kwargs)
        else:
            raw_result = self.engine.predict(state, self.questions)
        return self._format_report(
            state,
            raw_result,
            dict(metadata or {}),
            pass_policy=pass_policy,
            explain=explain,
            defer_explain=defer_explain,
        )

    def evaluate_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        **predict_kwargs: Any,
    ) -> List[EvaluationReport]:
        """Run all typed evaluation questions over a batch of states."""
        if not states:
            return []
        defer_explain = bool(predict_kwargs.pop("_defer_explain", False))
        raw_results = self.engine.predict_batch(states, self.questions, **predict_kwargs)
        reports: List[EvaluationReport] = []
        for idx, (state, raw_res) in enumerate(zip(states, raw_results)):
            meta = dict(metadatas[idx]) if metadatas and idx < len(metadatas) else {}
            reports.append(
                self._format_report(
                    state,
                    raw_res,
                    meta,
                    pass_policy=pass_policy,
                    explain=explain,
                    defer_explain=defer_explain,
                )
            )
        return reports

    def _format_report(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        raw_result: Dict[str, Any],
        metadata: Dict[str, Any],
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        defer_explain: bool = False,
    ) -> EvaluationReport:
        """Convert raw Laya answers into strictly typed JudgementResults with accurate accounting."""
        answers = raw_result.get("answers", {})
        judgements: Dict[str, JudgementResult] = {}
        effective_policy = self._effective_pass_policy(pass_policy)

        for qid, qdef in self.questions.items():
            ans = answers.get(qid)
            if ans is None:
                continue

            qtype = qdef["type"]
            act_prob = ans.get("action", {}).get("act_probability")
            if act_prob is None:
                act_prob = ans.get("rl_agent", {}).get("act_probability")
            if act_prob is not None:
                act_prob = float(act_prob)

            if qtype == "choice":
                probs_dict = ans.get("probabilities", {})
                if "confidence" in ans:
                    conf = float(ans["confidence"])
                elif probs_dict:
                    p_arr = np.array(list(probs_dict.values()), dtype=np.float32)
                    conf = confidence_from_probs(p_arr, len(p_arr))
                else:
                    conf = 0.5
                top1 = float(
                    ans["answer_confidence"]
                    if "answer_confidence" in ans
                    else (max(probs_dict.values()) if probs_dict else conf)
                )
                j_res: JudgementResult = ChoiceResult(
                    name=qid,
                    decision_type=DecisionType.CHOICE,
                    confidence=conf,
                    top1_probability=top1,
                    choice=ans.get("choice", ""),
                    probabilities=probs_dict,
                    action_probability=act_prob,
                    raw_answer=ans,
                )
            elif qtype == "score":
                probs_dict = ans.get("probabilities", {})
                if "confidence" in ans:
                    conf = float(ans["confidence"])
                elif probs_dict:
                    p_arr = np.array(list(probs_dict.values()), dtype=np.float32)
                    conf = confidence_from_probs(p_arr, len(p_arr))
                else:
                    conf = 0.5
                top1 = float(
                    ans["answer_confidence"]
                    if "answer_confidence" in ans
                    else (max(probs_dict.values()) if probs_dict else conf)
                )
                j_res = ScoreResult(
                    name=qid,
                    decision_type=DecisionType.SCORE,
                    confidence=conf,
                    top1_probability=top1,
                    score=float(ans.get("score", 0.0)),
                    legend=ans.get("legend", {}),
                    level_probabilities=probs_dict,
                    action_probability=act_prob,
                    raw_answer=ans,
                )
            elif qtype == "noul":
                prob_true = float(ans.get("noul", 0.5))
                if "confidence" in ans:
                    conf = float(ans["confidence"])
                else:
                    # Upstream Laya returns {"type": "noul", "noul": p_true} without "confidence"
                    conf = round(
                        confidence_from_probs(np.array([1.0 - prob_true, prob_true], dtype=np.float32), 2),
                        4,
                    )
                top1 = float(max(prob_true, 1.0 - prob_true))
                noul_thresh = 0.5
                if effective_policy is not None and qid in effective_policy.thresholds:
                    noul_thresh = float(effective_policy.thresholds[qid])
                j_res = NoulResult(
                    name=qid,
                    decision_type=DecisionType.NOUL,
                    confidence=conf,
                    top1_probability=top1,
                    holds=(prob_true >= noul_thresh),
                    prob_true=prob_true,
                    threshold=noul_thresh,
                    action_probability=act_prob,
                    raw_answer=ans,
                )
            else:
                continue

            if self.calibrator is not None and hasattr(self.calibrator, "calibrate_judgement"):
                j_res = self.calibrator.calibrate_judgement(j_res)
                if isinstance(j_res, NoulResult) and effective_policy is not None and qid in effective_policy.thresholds:
                    noul_thresh = float(effective_policy.thresholds[qid])
                    j_res.threshold = noul_thresh
                    j_res.holds = j_res.prob_true >= noul_thresh

            judgements[qid] = j_res

        meta = dict(metadata)
        if self.calibrator is not None:
            meta["temperature_calibrated"] = True

        usage = raw_result.get("usage") if isinstance(raw_result.get("usage"), Mapping) else {}
        latency_ms = float(raw_result.get("latency_ms", 0.0) or 0.0)
        input_tokens = int(usage.get("input_tokens", raw_result.get("input_tokens", 0)) or 0)
        output_tokens = int(usage.get("output_tokens", raw_result.get("output_tokens", 0)) or 0)

        cost_raw = raw_result.get("cost_usd")
        if cost_raw is None:
            cost_raw = usage.get("cost_usd")
        if cost_raw is None:
            cost_raw = getattr(self.engine, "last_cost_usd", None)
        cost_usd = float(cost_raw) if cost_raw is not None else 0.0

        rationale_raw = raw_result.get("rationale")
        if rationale_raw is None:
            rationale_raw = raw_result.get("explanation")
        rationale = str(rationale_raw) if rationale_raw is not None else None

        raw_spans = raw_result.get("evidence_spans")
        evidence_spans = list(raw_spans) if isinstance(raw_spans, list) else []

        report = EvaluationReport(
            state=state,
            judgements=judgements,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=str(raw_result.get("model", self.engine.model_id)),
            backend=type(self.engine).__name__,
            cost_usd=cost_usd,
            metadata=meta,
            pass_policy=effective_policy,
            rationale=rationale,
            evidence_spans=evidence_spans,
        )
        report.failing_criteria = report.compute_failing_criteria()

        if not defer_explain:
            self._maybe_attach_explanation(report, explain_override=explain)

        return report

    def align(
        self,
        labeled_examples: Sequence[Union[Mapping[str, Any], Tuple[Any, Any]]],
        criterion: Optional[str] = None,
        unlabeled_examples: Optional[Sequence[Any]] = None,
        fit_temperature: bool = True,
        optimize_metric: str = "f1",
        alpha: float = 0.05,
        attach: bool = True,
    ) -> Tuple[Any, float]:
        """Align judge decision threshold (and optional TemperatureScaler) against human gold labels.

        Args:
            labeled_examples: Sequence of `(state, label)` tuples or dicts containing
                state and human binary/numeric label (`"label"`, `"human_label"`, `"gold"`).
            criterion: Target question key in `self.questions`. Defaults to the first `noul`
                criterion (or first criterion if none are `noul`).
            unlabeled_examples: Optional unlabeled states scored by the judge to tighten
                PPI++ confidence intervals and Rogan-Gladen prevalence estimates.
            fit_temperature: When True (default), fits a `TemperatureScaler` on the labeled
                examples and applies it before threshold optimization.
            optimize_metric: Threshold selection objective: `"f1"` (default), `"kappa"`,
                `"youden"` (TPR + TNR - 1), or `"accuracy"`.
            alpha: Significance level for PPI++ CI (default 0.05 -> 95% CI).
            attach: When True (default), attaches the optimal threshold to `self.pass_policy`
                and the fitted `TemperatureScaler` (when `fit_temperature=True`) to `self.calibrator`.

        Returns:
            Tuple `(JudgeAlignmentReport, calibrated_threshold)`.
        """
        from ..calibration import (
            TemperatureScaler,
            bucket_key_for_question,
            cohens_kappa,
            compute_judge_alignment,
            rescale_probabilities,
        )

        if not labeled_examples:
            raise ValueError("labeled_examples cannot be empty")
        if optimize_metric not in ("f1", "kappa", "youden", "accuracy"):
            raise ValueError(
                f"optimize_metric must be one of 'f1', 'kappa', 'youden', 'accuracy'; got {optimize_metric!r}"
            )

        qmap = self.questions
        if criterion is None:
            noul_keys = [k for k, q in qmap.items() if q.get("type") == "noul"]
            criterion = noul_keys[0] if noul_keys else next(iter(qmap.keys()))
        if criterion not in qmap:
            raise KeyError(f"Criterion '{criterion}' not found in judge questions: {list(qmap.keys())}")

        states: List[Any] = []
        y_vals: List[float] = []
        for ex in labeled_examples:
            st, lbl = _extract_labeled_example(ex, criterion)
            states.append(st)
            y_vals.append(lbl)

        # Evaluate raw (uncalibrated) predictions so repeated .align() calls are idempotent
        prev_calibrator = self.calibrator
        try:
            self.calibrator = None
            raw_reports = self.evaluate_batch(states, explain="never")
            unlab_reports = (
                self.evaluate_batch(list(unlabeled_examples), explain="never")
                if unlabeled_examples
                else []
            )
        finally:
            self.calibrator = prev_calibrator

        qtype = qmap[criterion]["type"]

        def _extract_prob_and_simplex(rep: EvaluationReport) -> Tuple[float, np.ndarray, int]:
            j = rep.judgements.get(criterion)
            if isinstance(j, NoulResult):
                p = float(np.clip(j.prob_true, 0.0, 1.0))
                return p, np.array([1.0 - p, p], dtype=np.float64), 2
            if isinstance(j, ScoreResult):
                max_s = max(1.0, float(len(j.legend) - 1) if j.legend else float(len(j.level_probabilities) - 1) if j.level_probabilities else 3.0)
                p = float(np.clip(j.score / max_s, 0.0, 1.0))
                if j.level_probabilities:
                    keys = sorted(j.level_probabilities.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
                    arr = np.array([j.level_probabilities[k] for k in keys], dtype=np.float64)
                    return p, arr, len(keys)
                return p, np.array([1.0 - p, p], dtype=np.float64), 2
            if isinstance(j, ChoiceResult):
                p = float(j.top1_probability if j.top1_probability is not None else j.confidence)
                arr = np.array(list(j.probabilities.values()), dtype=np.float64) if j.probabilities else np.array([1.0 - p, p], dtype=np.float64)
                return p, arr, max(2, len(arr))
            return 0.5, np.array([0.5, 0.5], dtype=np.float64), 2

        extracted = [_extract_prob_and_simplex(r) for r in raw_reports]
        raw_probs = [e[0] for e in extracted]
        simplexes = [e[1] for e in extracted]
        k_opts = [e[2] for e in extracted]
        y_bin = [1 if y >= 0.5 else 0 for y in y_vals]

        fitted_scaler: Optional[TemperatureScaler] = None
        cal_probs = list(raw_probs)

        if fit_temperature and qtype == "noul" and len(simplexes) >= 5:
            buckets = [bucket_key_for_question(DecisionType.NOUL, k) for k in k_opts]
            fitted_scaler = TemperatureScaler().fit(simplexes, y_bin, buckets=buckets)
            t_val = fitted_scaler.temperature_for(DecisionType.NOUL, 2)
            cal_probs = [float(rescale_probabilities(s, t_val)[1]) for s in simplexes]

        cal_unlab_probs: Optional[List[float]] = None
        if unlab_reports:
            unlab_ext = [_extract_prob_and_simplex(r) for r in unlab_reports]
            if fitted_scaler is not None and qtype == "noul":
                t_val = fitted_scaler.temperature_for(DecisionType.NOUL, 2)
                cal_unlab_probs = [float(rescale_probabilities(e[1], t_val)[1]) for e in unlab_ext]
            else:
                cal_unlab_probs = [e[0] for e in unlab_ext]

        # Optimize decision threshold over grid + probability midpoints
        p_arr = np.asarray(cal_probs, dtype=np.float64)
        y_arr = np.asarray(y_bin, dtype=np.int64)
        uniq = np.unique(p_arr)
        midpoints = [float(0.5 * (a + b)) for a, b in zip(uniq[:-1], uniq[1:])] if len(uniq) > 1 else []
        candidates = sorted(
            {
                round(float(t), 4)
                for t in list(np.linspace(0.05, 0.95, 91)) + midpoints
                if 0.05 <= t <= 0.95
            }
        )

        best_threshold = 0.5
        best_score = -float("inf")
        for cand in candidates:
            preds = (p_arr >= cand).astype(np.int64)
            tp = int(np.sum((y_arr == 1) & (preds == 1)))
            tn = int(np.sum((y_arr == 0) & (preds == 0)))
            fp = int(np.sum((y_arr == 0) & (preds == 1)))
            fn = int(np.sum((y_arr == 1) & (preds == 0)))
            if optimize_metric == "f1":
                denom = 2 * tp + fp + fn
                score = (2.0 * tp / denom) if denom > 0 else 0.0
            elif optimize_metric == "kappa":
                score = cohens_kappa(y_arr.tolist(), preds.tolist())
            elif optimize_metric == "youden":
                tpr_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                tnr_c = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                score = tpr_c + tnr_c - 1.0
            else:  # accuracy
                score = (tp + tn) / float(len(y_arr))

            # Tie-break toward 0.5 for stability
            if score > best_score + 1e-9 or (
                abs(score - best_score) <= 1e-9 and abs(cand - 0.5) < abs(best_threshold - 0.5)
            ):
                best_score = score
                best_threshold = float(cand)

        alignment_report = compute_judge_alignment(
            human_labels=y_vals,
            judge_probs=cal_probs,
            threshold=best_threshold,
            unlabeled_probs=cal_unlab_probs,
            alpha=alpha,
        )

        if attach:
            base_policy = self._effective_pass_policy()
            if base_policy is not None:
                new_policy = PassPolicy.from_dict(base_policy.to_dict())
            else:
                new_policy = PassPolicy()

            if qtype == "score":
                max_s = max(1.0, float(len(qmap[criterion].get("criteria", [])) - 1))
                new_policy.thresholds[criterion] = round(best_threshold * max_s, 4)
            else:
                new_policy.thresholds[criterion] = round(best_threshold, 4)

            self.pass_policy = new_policy
            if fitted_scaler is not None:
                self.calibrator = fitted_scaler

        return alignment_report, round(best_threshold, 4)

