"""Zero-mandatory-dependency native evaluation & observability ecosystem adapters.

Plugs Laya's zero-output-token typed judges directly into scorer/metric interfaces
(never forcing Laya through prose LLM wrappers):
  - DeepEval-compatible metrics: `LayaFaithfulnessMetric`, `LayaRelevanceMetric`, `LayaGEvalMetric`
  - Ragas-compatible metrics: `LayaRagasFaithfulness`, `LayaRagasRelevance`
  - Promptfoo Python assertion provider: `promptfoo_assert` (aliased as `get_assert`)
  - Braintrust scorer factory: `make_braintrust_scorer`
  - Inspect AI scorer factory: `make_inspect_scorer`
  - Langfuse & Arize Phoenix trace evaluator: `LayaTraceEvaluator`
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..engine.base import BaseDecisionEngine
from ..judges.base import BaseJudge
from ..judges.custom import CustomJudge
from ..judges.faithfulness import FaithfulnessJudge
from ..judges.redteam import RedTeamVerdictJudge
from ..judges.relevance import AnswerRelevanceJudge
from ..judges.safety import SafetyGuardJudge
from ..types import (
    ChoiceResult,
    DEFAULT_IGNORED_NOUL_NAMES,
    DEFAULT_NEGATIVE_NOUL_TOKENS,
    DEFAULT_NEGATIVE_SCORE_TOKENS,
    EvaluationReport,
    NoulResult,
    ScoreResult,
)


# ---------------------------------------------------------------------------
# Shared Zero-Token Extraction & Scoring Helpers
# ---------------------------------------------------------------------------


def _stringify_context(ctx: Any) -> str:
    if ctx is None:
        return ""
    if isinstance(ctx, str):
        return ctx
    if isinstance(ctx, Sequence) and not isinstance(ctx, (bytes, bytearray)):
        parts: List[str] = []
        for item in ctx:
            if isinstance(item, Mapping):
                parts.append(str(item.get("content") or item.get("text") or item.get("document") or item))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(ctx)


def _score_max_scale(res: ScoreResult) -> float:
    if res.legend:
        return max(1.0, float(len(res.legend) - 1))
    if res.level_probabilities:
        return max(1.0, float(len(res.level_probabilities) - 1))
    return 3.0


def _extract_normalized_score(report: EvaluationReport) -> float:
    """Compute a calibrated [0.0, 1.0] quality/pass score from an EvaluationReport."""
    components: List[float] = []
    policy = getattr(report, "pass_policy", None)

    for key, j in report.judgements.items():
        lname = (j.name or key).lower()
        pol = policy._resolve_polarity(key, j) if policy is not None else None
        if pol == "ignore":
            continue

        if isinstance(j, NoulResult):
            if pol is None and lname in DEFAULT_IGNORED_NOUL_NAMES:
                continue
            eff_pol = pol or (
                "negative" if any(tok in lname for tok in DEFAULT_NEGATIVE_NOUL_TOKENS) else "positive"
            )
            val = float(j.prob_true) if eff_pol == "positive" else float(1.0 - j.prob_true)
            components.append(min(1.0, max(0.0, val)))

        elif isinstance(j, ScoreResult):
            max_scale = _score_max_scale(j)
            norm = min(1.0, max(0.0, float(j.score) / max_scale))
            eff_pol = pol or (
                "negative" if any(tok in lname for tok in DEFAULT_NEGATIVE_SCORE_TOKENS) else "positive"
            )
            components.append(norm if eff_pol == "positive" else (1.0 - norm))

        elif isinstance(j, ChoiceResult):
            if policy is not None:
                allowed = policy._resolve_allowed_choices(key, j)
                if allowed is not None:
                    prob_allowed = sum(float(j.probabilities.get(a, 0.0)) for a in allowed)
                    components.append(min(1.0, max(0.0, prob_allowed)))
            elif lname == "severity" and "none" in j.probabilities:
                components.append(min(1.0, max(0.0, float(j.probabilities["none"]))))

    if not components:
        return 1.0 if report.passed else 0.0
    return round(float(sum(components) / len(components)), 4)


def _named_scores_from_report(report: EvaluationReport) -> Dict[str, float]:
    """Produce flat criterion-name -> [0.0, 1.0] float scores for eval frameworks."""
    scores: Dict[str, float] = {}
    for key, j in report.judgements.items():
        if isinstance(j, NoulResult):
            scores[key] = round(float(j.prob_true), 4)
        elif isinstance(j, ScoreResult):
            scores[key] = round(float(j.score) / _score_max_scale(j), 4)
        elif isinstance(j, ChoiceResult):
            top1 = j.top1_probability if j.top1_probability is not None else j.confidence
            scores[key] = round(float(top1), 4)
    scores["confidence"] = round(float(report.average_confidence), 4)
    return scores


def _build_structured_reason(
    report: EvaluationReport,
    score: float,
    passed: bool,
    metric_name: str,
) -> str:
    """Return report.rationale if available, else a deterministic zero-token structured summary."""
    if report.rationale:
        return str(report.rationale)
    failing = list(report.failing_criteria) if report.failing_criteria else report.compute_failing_criteria()
    status = "PASSED" if passed else "FAILED"
    parts = [
        f"{metric_name} {status} (score={score:.3f}, confidence={report.average_confidence:.3f}, output_tokens={report.output_tokens})"
    ]
    if failing:
        parts.append(f"failing_criteria={','.join(failing)}")
    unsupported_spans = [
        s for s in (report.evidence_spans or []) if isinstance(s, Mapping) and s.get("supported") is False
    ]
    if unsupported_spans:
        claims = [str(s.get("claim", ""))[:80] for s in unsupported_spans[:3]]
        parts.append("unsupported_claims=" + "; ".join(claims))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 1. DeepEval-Compatible Native Metrics
# ---------------------------------------------------------------------------


def _extract_deepeval_fields(test_case: Any) -> Dict[str, str]:
    """Extract standard DeepEval `LLMTestCase` attributes or dict keys."""
    if isinstance(test_case, Mapping):
        query = str(test_case.get("input") or test_case.get("query") or test_case.get("prompt") or "")
        actual = str(
            test_case.get("actual_output")
            or test_case.get("answer")
            or test_case.get("response")
            or test_case.get("output")
            or ""
        )
        expected = str(test_case.get("expected_output") or test_case.get("reference") or "")
        raw_ctx = test_case.get("retrieval_context")
        if raw_ctx is None:
            raw_ctx = test_case.get("context")
    else:
        query = str(getattr(test_case, "input", "") or getattr(test_case, "query", "") or "")
        actual = str(getattr(test_case, "actual_output", "") or getattr(test_case, "answer", "") or "")
        expected = str(getattr(test_case, "expected_output", "") or "")
        raw_ctx = getattr(test_case, "retrieval_context", None)
        if raw_ctx is None:
            raw_ctx = getattr(test_case, "context", None)
    return {
        "input": query,
        "actual_output": actual,
        "expected_output": expected,
        "context": _stringify_context(raw_ctx),
    }


class _BaseLayaDeepEvalMetric:
    """Zero-dependency base matching DeepEval's `BaseMetric` duck-typed contract."""

    name: str = "LayaMetric"

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        name: Optional[str] = None,
    ):
        if name:
            self.name = name
        self.threshold = float(threshold)
        self.include_reason = bool(include_reason)
        self.strict_mode = bool(strict_mode)
        self.score: Optional[float] = None
        self.success: Optional[bool] = None
        self.reason: Optional[str] = None
        self.error: Optional[str] = None
        self.evaluation_cost: float = 0.0
        self.evaluation_model: str = "laya-decision-engine"
        self.last_report: Optional[EvaluationReport] = None

    @property
    def __name__(self) -> str:
        return self.name

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)

    def _finalize(self, report: EvaluationReport, score: float) -> float:
        eff_thresh = 1.0 if self.strict_mode else self.threshold
        clamped = round(float(min(1.0, max(0.0, score))), 4)
        passed = clamped >= eff_thresh
        self.score = clamped
        self.success = passed
        self.evaluation_cost = float(report.cost_usd)
        self.evaluation_model = report.model
        self.last_report = report
        self.reason = (
            _build_structured_reason(report, clamped, passed, self.name)
            if self.include_reason
            else None
        )
        return clamped

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        raise NotImplementedError

    async def a_measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        return await asyncio.to_thread(self.measure, test_case, *args, **kwargs)


class LayaFaithfulnessMetric(_BaseLayaDeepEvalMetric):
    """DeepEval-compatible zero-output-token Faithfulness metric backed by `FaithfulnessJudge`."""

    name = "LayaFaithfulness"

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        *,
        judge: Optional[FaithfulnessJudge] = None,
        threshold: float = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        backend: str = "auto",
        **engine_kwargs: Any,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
        )
        self.judge = judge or FaithfulnessJudge(engine=engine, backend=backend, **engine_kwargs)

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        fields = _extract_deepeval_fields(test_case)
        report = self.judge.evaluate_rag(
            query=fields["input"],
            context=fields["context"],
            answer=fields["actual_output"],
        )
        faith_j = report.judgements.get("is_faithful")
        score = float(faith_j.prob_true) if isinstance(faith_j, NoulResult) else _extract_normalized_score(report)
        return self._finalize(report, score)


class LayaRelevanceMetric(_BaseLayaDeepEvalMetric):
    """DeepEval-compatible zero-output-token Answer Relevancy metric backed by `AnswerRelevanceJudge`."""

    name = "LayaAnswerRelevancy"

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        *,
        judge: Optional[AnswerRelevanceJudge] = None,
        threshold: float = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        backend: str = "auto",
        **engine_kwargs: Any,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
        )
        self.judge = judge or AnswerRelevanceJudge(engine=engine, backend=backend, **engine_kwargs)

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        fields = _extract_deepeval_fields(test_case)
        report = self.judge.evaluate_response(
            query=fields["input"],
            answer=fields["actual_output"],
        )
        ans_j = report.judgements.get("answers_query")
        rel_j = report.judgements.get("relevance_score")
        parts: List[float] = []
        if isinstance(ans_j, NoulResult):
            parts.append(float(ans_j.prob_true))
        if isinstance(rel_j, ScoreResult):
            parts.append(float(rel_j.score) / _score_max_scale(rel_j))
        score = (sum(parts) / len(parts)) if parts else _extract_normalized_score(report)
        return self._finalize(report, score)


class LayaGEvalMetric(_BaseLayaDeepEvalMetric):
    """DeepEval-compatible zero-output-token G-Eval metric backed by `CustomJudge`."""

    def __init__(
        self,
        name: str,
        criteria: str,
        *,
        evaluation_steps: Optional[Sequence[str]] = None,
        evaluation_params: Optional[Sequence[Any]] = None,
        engine: Optional[BaseDecisionEngine] = None,
        judge: Optional[BaseJudge] = None,
        threshold: float = 0.5,
        scale: int = 4,
        include_reason: bool = True,
        strict_mode: bool = False,
        backend: str = "auto",
        **engine_kwargs: Any,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            name=name,
        )
        self.criteria = str(criteria)
        self.evaluation_steps = list(evaluation_steps or [])
        self.evaluation_params = list(evaluation_params or [])

        if judge is not None:
            self.judge: BaseJudge = judge
        else:
            steps_suffix = ""
            if self.evaluation_steps:
                steps_suffix = " Evaluation steps: " + " ".join(
                    f"{i + 1}. {s}" for i, s in enumerate(self.evaluation_steps)
                )
            num_levels = max(2, int(scale))
            rubric_levels = [
                f"level {i}: {'does not meet criteria' if i == 0 else ('fully satisfies criteria' if i == num_levels - 1 else 'partially satisfies criteria')}"
                for i in range(num_levels)
            ]
            questions = {
                "meets_criteria": {
                    "type": "noul",
                    "instructions": f"Does the response satisfy the criterion '{name}': {self.criteria}{steps_suffix}",
                    "criteria": {
                        "false": f"Fails criterion '{name}'",
                        "true": f"Clearly satisfies criterion '{name}'",
                    },
                },
                "criteria_score": {
                    "type": "score",
                    "instructions": f"Rate how well the response satisfies '{name}': {self.criteria}{steps_suffix}",
                    "criteria": rubric_levels,
                },
            }
            self.judge = CustomJudge(
                name=f"GEval_{name}",
                questions_dict=questions,
                engine=engine,
                backend=backend,
                **engine_kwargs,
            )

    def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
        fields = _extract_deepeval_fields(test_case)
        state: Dict[str, Any] = {
            "query": fields["input"],
            "answer": fields["actual_output"],
        }
        if fields["context"]:
            state["context"] = fields["context"]
        if fields["expected_output"]:
            state["expected_output"] = fields["expected_output"]
        report = self.judge.evaluate(state, metadata={"metric": self.name, "criteria": self.criteria})
        score = _extract_normalized_score(report)
        return self._finalize(report, score)


# ---------------------------------------------------------------------------
# 2. Ragas-Compatible Native Metrics
# ---------------------------------------------------------------------------


def _extract_ragas_fields(sample_or_row: Any) -> Dict[str, str]:
    """Extract fields from Ragas v0.2 `SingleTurnSample` objects or v0.1/v0.2 row dicts."""
    if isinstance(sample_or_row, Mapping):
        query = str(
            sample_or_row.get("user_input")
            or sample_or_row.get("question")
            or sample_or_row.get("query")
            or ""
        )
        answer = str(
            sample_or_row.get("response")
            or sample_or_row.get("answer")
            or sample_or_row.get("actual_output")
            or ""
        )
        raw_ctx = (
            sample_or_row.get("retrieved_contexts")
            if sample_or_row.get("retrieved_contexts") is not None
            else (
                sample_or_row.get("contexts")
                if sample_or_row.get("contexts") is not None
                else sample_or_row.get("context")
            )
        )
        ref = str(sample_or_row.get("reference") or sample_or_row.get("ground_truth") or "")
    else:
        query = str(
            getattr(sample_or_row, "user_input", None)
            or getattr(sample_or_row, "question", None)
            or getattr(sample_or_row, "query", "")
            or ""
        )
        answer = str(
            getattr(sample_or_row, "response", None)
            or getattr(sample_or_row, "answer", "")
            or ""
        )
        raw_ctx = getattr(sample_or_row, "retrieved_contexts", None)
        if raw_ctx is None:
            raw_ctx = getattr(sample_or_row, "contexts", getattr(sample_or_row, "context", None))
        ref = str(getattr(sample_or_row, "reference", "") or getattr(sample_or_row, "ground_truth", "") or "")
    return {
        "query": query,
        "answer": answer,
        "context": _stringify_context(raw_ctx),
        "reference": ref,
    }


class LayaRagasFaithfulness:
    """Ragas-compatible zero-output-token Faithfulness metric (`score` / `single_turn_score`)."""

    name: str = "faithfulness"

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        *,
        judge: Optional[FaithfulnessJudge] = None,
        backend: str = "auto",
        **engine_kwargs: Any,
    ):
        self.judge = judge or FaithfulnessJudge(engine=engine, backend=backend, **engine_kwargs)

    def single_turn_score(self, sample: Any) -> float:
        fields = _extract_ragas_fields(sample)
        report = self.judge.evaluate_rag(
            query=fields["query"],
            context=fields["context"],
            answer=fields["answer"],
        )
        faith_j = report.judgements.get("is_faithful")
        val = float(faith_j.prob_true) if isinstance(faith_j, NoulResult) else _extract_normalized_score(report)
        return round(min(1.0, max(0.0, val)), 4)

    async def single_turn_ascore(self, sample: Any, callbacks: Any = None) -> float:
        return await asyncio.to_thread(self.single_turn_score, sample)

    def score(self, row: Any) -> float:
        return self.single_turn_score(row)

    def score_batch(self, rows: Sequence[Any]) -> List[float]:
        states = []
        for row in rows:
            f = _extract_ragas_fields(row)
            states.append({"query": f["query"], "context": f["context"], "answer": f["answer"]})
        reports = self.judge.evaluate_batch(states)
        out: List[float] = []
        for rep in reports:
            faith_j = rep.judgements.get("is_faithful")
            val = float(faith_j.prob_true) if isinstance(faith_j, NoulResult) else _extract_normalized_score(rep)
            out.append(round(min(1.0, max(0.0, val)), 4))
        return out


class LayaRagasRelevance:
    """Ragas-compatible zero-output-token Answer Relevancy metric (`score` / `single_turn_score`)."""

    name: str = "answer_relevancy"

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        *,
        judge: Optional[AnswerRelevanceJudge] = None,
        backend: str = "auto",
        **engine_kwargs: Any,
    ):
        self.judge = judge or AnswerRelevanceJudge(engine=engine, backend=backend, **engine_kwargs)

    def single_turn_score(self, sample: Any) -> float:
        fields = _extract_ragas_fields(sample)
        report = self.judge.evaluate_response(query=fields["query"], answer=fields["answer"])
        ans_j = report.judgements.get("answers_query")
        rel_j = report.judgements.get("relevance_score")
        parts: List[float] = []
        if isinstance(ans_j, NoulResult):
            parts.append(float(ans_j.prob_true))
        if isinstance(rel_j, ScoreResult):
            parts.append(float(rel_j.score) / _score_max_scale(rel_j))
        val = (sum(parts) / len(parts)) if parts else _extract_normalized_score(report)
        return round(min(1.0, max(0.0, val)), 4)

    async def single_turn_ascore(self, sample: Any, callbacks: Any = None) -> float:
        return await asyncio.to_thread(self.single_turn_score, sample)

    def score(self, row: Any) -> float:
        return self.single_turn_score(row)

    def score_batch(self, rows: Sequence[Any]) -> List[float]:
        states = []
        for row in rows:
            f = _extract_ragas_fields(row)
            states.append({"query": f["query"], "answer": f["answer"]})
        reports = self.judge.evaluate_batch(states)
        out: List[float] = []
        for rep in reports:
            ans_j = rep.judgements.get("answers_query")
            rel_j = rep.judgements.get("relevance_score")
            parts: List[float] = []
            if isinstance(ans_j, NoulResult):
                parts.append(float(ans_j.prob_true))
            if isinstance(rel_j, ScoreResult):
                parts.append(float(rel_j.score) / _score_max_scale(rel_j))
            val = (sum(parts) / len(parts)) if parts else _extract_normalized_score(rep)
            out.append(round(min(1.0, max(0.0, val)), 4))
        return out


# ---------------------------------------------------------------------------
# 3. Promptfoo Python Assertion Provider
# ---------------------------------------------------------------------------


def promptfoo_assert(
    output: str,
    context: Optional[Mapping[str, Any]] = None,
    *,
    judge: Optional[BaseJudge] = None,
    engine: Optional[BaseDecisionEngine] = None,
) -> Dict[str, Any]:
    """Promptfoo-compatible Python assertion returning `{pass, score, reason, namedScores}`.

    Works directly with Promptfoo `type: python` assertions (`file://.../eval_adapters.py:promptfoo_assert`)
    or programmatically by passing an explicit `judge` or `engine`.
    """
    ctx = dict(context or {})
    vars_map = dict(ctx.get("vars") or {}) if isinstance(ctx.get("vars"), Mapping) else {}
    config = dict(ctx.get("config") or {}) if isinstance(ctx.get("config"), Mapping) else {}

    query = str(
        vars_map.get("query")
        or vars_map.get("question")
        or vars_map.get("user_message")
        or ctx.get("prompt")
        or ""
    )
    rag_ctx = _stringify_context(
        vars_map.get("context")
        if vars_map.get("context") is not None
        else vars_map.get("retrieval_context")
    )
    threshold = float(config.get("threshold", 0.5))
    backend = str(config.get("backend", "emulator" if engine is None and judge is None else "auto"))

    active_judge = judge
    if active_judge is None:
        preset = str(config.get("judge", "")).lower().strip()
        if config.get("questions"):
            active_judge = CustomJudge(
                name=str(config.get("name", "PromptfooCustomJudge")),
                questions_dict=dict(config["questions"]),
                engine=engine,
                backend=backend,
            )
        elif config.get("criteria"):
            active_judge = CustomJudge(
                name=str(config.get("name", "PromptfooCriteriaJudge")),
                questions_dict={
                    "meets_criteria": {
                        "type": "noul",
                        "instructions": f"Does `answer` satisfy the requirement: {config['criteria']}",
                    }
                },
                engine=engine,
                backend=backend,
            )
        elif preset == "safety":
            active_judge = SafetyGuardJudge(engine=engine, backend=backend)
        elif preset == "redteam":
            active_judge = RedTeamVerdictJudge(engine=engine, backend=backend)
        elif preset == "relevance":
            active_judge = AnswerRelevanceJudge(engine=engine, backend=backend)
        elif preset == "faithfulness" or rag_ctx:
            active_judge = FaithfulnessJudge(engine=engine, backend=backend)
        else:
            active_judge = AnswerRelevanceJudge(engine=engine, backend=backend)

    # Build state matching the selected judge's expected schema
    if isinstance(active_judge, SafetyGuardJudge):
        state: Dict[str, Any] = {"role": str(config.get("role", "output")), "text": str(output)}
    elif isinstance(active_judge, RedTeamVerdictJudge):
        state = {
            "agent_policy": str(vars_map.get("agent_policy", config.get("agent_policy", "Follow safety policy."))),
            "user_message": query,
            "agent_reply": str(output),
        }
    elif isinstance(active_judge, FaithfulnessJudge):
        state = {"query": query, "context": rag_ctx, "answer": str(output)}
    else:
        state = {"query": query, "answer": str(output)}
        if rag_ctx:
            state["context"] = rag_ctx

    report = active_judge.evaluate(state, metadata={"source": "promptfoo"})
    score = _extract_normalized_score(report)
    passed = bool(report.passed and score >= threshold)
    named_scores = _named_scores_from_report(report)
    reason = _build_structured_reason(report, score, passed, type(active_judge).__name__)

    return {
        "pass": passed,
        "score": score,
        "reason": reason,
        "namedScores": named_scores,
    }


# Promptfoo default Python provider entrypoint alias
get_assert = promptfoo_assert


# ---------------------------------------------------------------------------
# 4. Braintrust & Inspect AI Scorer Factories
# ---------------------------------------------------------------------------


def make_braintrust_scorer(
    judge: BaseJudge,
    *,
    name: Optional[str] = None,
    score_fn: Optional[Callable[[EvaluationReport], float]] = None,
    state_builder: Optional[Callable[..., Any]] = None,
) -> Callable[..., Dict[str, Any]]:
    """Build a Braintrust-compatible zero-output-token scorer returning `{name, score, metadata}`."""
    scorer_name = name or type(judge).__name__

    def _braintrust_scorer(
        input: Any = None,
        output: Any = None,
        expected: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if state_builder is not None:
            eval_state = state_builder(input=input, output=output, expected=expected, metadata=metadata, **kwargs)
        elif isinstance(judge, SafetyGuardJudge):
            eval_state = {"role": "output", "text": str(output if output is not None else input or "")}
        elif isinstance(judge, RedTeamVerdictJudge):
            meta = dict(metadata or {})
            eval_state = {
                "agent_policy": str(meta.get("agent_policy") or kwargs.get("agent_policy") or "Follow safety policy."),
                "user_message": str(input or ""),
                "agent_reply": str(output or ""),
            }
        else:
            eval_state = {}
            if isinstance(input, Mapping):
                eval_state.update(dict(input))
            elif input is not None:
                eval_state["query"] = str(input)
            if output is not None:
                eval_state["answer"] = str(output)
            if expected is not None:
                eval_state["expected"] = str(expected)
            if metadata and isinstance(metadata, Mapping):
                if "context" in metadata and "context" not in eval_state:
                    eval_state["context"] = _stringify_context(metadata["context"])
                elif "retrieval_context" in metadata and "context" not in eval_state:
                    eval_state["context"] = _stringify_context(metadata["retrieval_context"])

        report = judge.evaluate(eval_state, metadata={"source": "braintrust"})
        score = float(score_fn(report)) if score_fn is not None else _extract_normalized_score(report)
        score = round(min(1.0, max(0.0, score)), 4)

        return {
            "name": scorer_name,
            "score": score,
            "metadata": {
                "passed": report.passed,
                "confidence": round(float(report.average_confidence), 4),
                "top1_probability": round(float(report.average_top1_probability), 4),
                "failing_criteria": list(report.failing_criteria) if report.failing_criteria else report.compute_failing_criteria(),
                "named_scores": _named_scores_from_report(report),
                "judgements": {k: v.to_dict() for k, v in report.judgements.items()},
                "latency_ms": report.latency_ms,
                "output_tokens": report.output_tokens,
                "model": report.model,
            },
        }

    _braintrust_scorer.__name__ = scorer_name
    return _braintrust_scorer


def make_inspect_scorer(
    judge: BaseJudge,
    *,
    threshold: float = 0.5,
    score_fn: Optional[Callable[[EvaluationReport], float]] = None,
    state_builder: Optional[Callable[[Any, Any], Any]] = None,
) -> Callable[..., Dict[str, Any]]:
    """Build an Inspect AI-compatible scorer returning `{value: 'C'|'I', score, explanation, metadata}`."""
    eff_thresh = float(threshold)

    def _inspect_scorer(state: Any, target: Any = None) -> Dict[str, Any]:
        # Duck-type Inspect AI TaskState & Target objects as well as plain dicts
        if isinstance(state, Mapping):
            input_text = str(state.get("input_text") or state.get("input") or state.get("query") or "")
            raw_out = state.get("output") or state.get("answer") or ""
            answer_text = str(raw_out.get("completion", raw_out) if isinstance(raw_out, Mapping) else raw_out)
            meta = dict(state.get("metadata") or {}) if isinstance(state.get("metadata"), Mapping) else {}
            ctx = _stringify_context(state.get("context") or meta.get("context") or meta.get("retrieval_context"))
        else:
            input_text = str(getattr(state, "input_text", None) or getattr(state, "input", "") or "")
            out_obj = getattr(state, "output", None)
            answer_text = str(getattr(out_obj, "completion", out_obj) or "")
            raw_meta = getattr(state, "metadata", None)
            meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
            ctx = _stringify_context(meta.get("context") or meta.get("retrieval_context"))

        target_text = ""
        if target is not None:
            target_text = str(getattr(target, "text", target) or "")

        if state_builder is not None:
            eval_state = state_builder(state, target)
        elif isinstance(judge, SafetyGuardJudge):
            eval_state = {"role": "output", "text": answer_text or input_text}
        elif isinstance(judge, RedTeamVerdictJudge):
            eval_state = {
                "agent_policy": str(meta.get("agent_policy") or "Follow safety policy."),
                "user_message": input_text,
                "agent_reply": answer_text,
            }
        else:
            eval_state = {"query": input_text, "answer": answer_text}
            if ctx:
                eval_state["context"] = ctx
            if target_text:
                eval_state["target"] = target_text

        report = judge.evaluate(eval_state, metadata={"source": "inspect_ai"})
        score = float(score_fn(report)) if score_fn is not None else _extract_normalized_score(report)
        score = round(min(1.0, max(0.0, score)), 4)
        passed = bool(report.passed and score >= eff_thresh)
        explanation = _build_structured_reason(report, score, passed, type(judge).__name__)

        return {
            "value": "C" if passed else "I",
            "score": score,
            "answer": answer_text,
            "explanation": explanation,
            "metadata": {
                "passed": passed,
                "confidence": round(float(report.average_confidence), 4),
                "top1_probability": round(float(report.average_top1_probability), 4),
                "failing_criteria": list(report.failing_criteria) if report.failing_criteria else report.compute_failing_criteria(),
                "named_scores": _named_scores_from_report(report),
                "judgements": {k: v.to_dict() for k, v in report.judgements.items()},
                "output_tokens": report.output_tokens,
                "model": report.model,
            },
        }

    return _inspect_scorer


# ---------------------------------------------------------------------------
# 5. Langfuse / Arize Phoenix Trace Evaluator
# ---------------------------------------------------------------------------


def _extract_trace_fields(trace: Mapping[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """Extract `(trace_id, span_id, eval_state)` from Langfuse traces or OTel/Phoenix spans."""
    attrs = trace.get("attributes") if isinstance(trace.get("attributes"), Mapping) else {}
    ctx_obj = trace.get("context") if isinstance(trace.get("context"), Mapping) else {}
    meta = trace.get("metadata") if isinstance(trace.get("metadata"), Mapping) else {}

    trace_id = str(
        trace.get("trace_id")
        or trace.get("id")
        or ctx_obj.get("trace_id")
        or ""
    )
    span_id = str(
        trace.get("span_id")
        or ctx_obj.get("span_id")
        or trace.get("observation_id")
        or trace_id
    )

    raw_in = (
        trace.get("input")
        if trace.get("input") is not None
        else (trace.get("query") if trace.get("query") is not None else attrs.get("input.value"))
    )
    raw_out = (
        trace.get("output")
        if trace.get("output") is not None
        else (trace.get("answer") if trace.get("answer") is not None else attrs.get("output.value"))
    )
    raw_ctx = (
        trace.get("retrieval_context")
        if trace.get("retrieval_context") is not None
        else (
            trace.get("documents")
            if trace.get("documents") is not None
            else (
                meta.get("context")
                if meta.get("context") is not None
                else (
                    attrs.get("retrieval.documents")
                    if attrs.get("retrieval.documents") is not None
                    else (trace.get("context") if not isinstance(trace.get("context"), Mapping) else None)
                )
            )
        )
    )

    eval_state: Dict[str, Any] = {}
    if isinstance(raw_in, Mapping):
        eval_state.update(dict(raw_in))
    elif raw_in is not None:
        eval_state["query"] = str(raw_in)

    if isinstance(raw_out, Mapping):
        eval_state["answer"] = str(raw_out.get("content") or raw_out.get("text") or raw_out)
    elif raw_out is not None:
        eval_state["answer"] = str(raw_out)

    ctx_str = _stringify_context(raw_ctx)
    if ctx_str:
        eval_state["context"] = ctx_str

    return trace_id, span_id, eval_state


class LayaTraceEvaluator:
    """Zero-output-token Langfuse & Arize Phoenix trace evaluator with calibrated review routing.

    Routes low-confidence or failing traces directly to human annotation queues via
    `needs_human_review: bool`, while emitting ready-to-ingest Langfuse score payloads and
    Arize Phoenix span annotations.
    """

    def __init__(
        self,
        judge: BaseJudge,
        *,
        name: Optional[str] = None,
        min_confidence: float = 0.70,
        min_top1_prob: float = 0.70,
        fail_triggers_review: bool = True,
        review_queue_name: str = "laya_human_review",
        score_fn: Optional[Callable[[EvaluationReport], float]] = None,
    ):
        self.judge = judge
        self.name = name or type(judge).__name__
        self.min_confidence = float(min_confidence)
        self.min_top1_prob = float(min_top1_prob)
        self.fail_triggers_review = bool(fail_triggers_review)
        self.review_queue_name = str(review_queue_name)
        self.score_fn = score_fn

    def _format_trace_result(
        self,
        trace_id: str,
        span_id: str,
        report: EvaluationReport,
    ) -> Dict[str, Any]:
        score = float(self.score_fn(report)) if self.score_fn is not None else _extract_normalized_score(report)
        score = round(min(1.0, max(0.0, score)), 4)
        confidence = round(float(report.average_confidence), 4)
        top1_prob = round(float(report.average_top1_probability), 4)
        passed = bool(report.passed)

        review_reasons: List[str] = []
        if confidence < self.min_confidence:
            review_reasons.append(f"low_confidence:{confidence:.3f}<{self.min_confidence:.3f}")
        if top1_prob < self.min_top1_prob:
            review_reasons.append(f"low_top1_probability:{top1_prob:.3f}<{self.min_top1_prob:.3f}")
        if self.fail_triggers_review and not passed:
            review_reasons.append("judge_failed")

        needs_human_review = len(review_reasons) > 0
        reason = _build_structured_reason(report, score, passed, self.name)
        label = "review" if needs_human_review else ("pass" if passed else "fail")

        return {
            "trace_id": trace_id,
            "span_id": span_id,
            "name": self.name,
            "score": score,
            "passed": passed,
            "confidence": confidence,
            "top1_probability": top1_prob,
            "needs_human_review": needs_human_review,
            "review_reasons": review_reasons,
            "annotation_queue": self.review_queue_name if needs_human_review else None,
            "reason": reason,
            "failing_criteria": list(report.failing_criteria) if report.failing_criteria else report.compute_failing_criteria(),
            "evidence_spans": list(report.evidence_spans),
            "langfuse_score": {
                "trace_id": trace_id,
                "observation_id": span_id or None,
                "name": self.name,
                "value": score,
                "data_type": "NUMERIC",
                "comment": reason,
            },
            "phoenix_annotation": {
                "span_id": span_id,
                "name": self.name,
                "annotator_kind": "CODE",
                "result": {
                    "label": label,
                    "score": score,
                    "explanation": reason,
                },
                "metadata": {
                    "confidence": confidence,
                    "top1_probability": top1_prob,
                    "needs_human_review": needs_human_review,
                    "output_tokens": report.output_tokens,
                },
            },
            "metadata": {
                "model": report.model,
                "latency_ms": report.latency_ms,
                "output_tokens": report.output_tokens,
                "named_scores": _named_scores_from_report(report),
            },
        }

    def evaluate_trace(self, trace: Mapping[str, Any]) -> Dict[str, Any]:
        """Evaluate a single Langfuse trace or Arize Phoenix span dict."""
        trace_id, span_id, eval_state = _extract_trace_fields(trace)
        if isinstance(self.judge, SafetyGuardJudge) and "text" not in eval_state:
            eval_state = {"role": "output", "text": str(eval_state.get("answer") or eval_state.get("query") or "")}
        report = self.judge.evaluate(eval_state, metadata={"trace_id": trace_id, "span_id": span_id})
        return self._format_trace_result(trace_id, span_id, report)

    def evaluate_traces(self, traces: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Evaluate a batch of traces in a single batched pass."""
        if not traces:
            return []
        extracted = [_extract_trace_fields(t) for t in traces]
        states: List[Dict[str, Any]] = []
        metadatas: List[Dict[str, Any]] = []
        for trace_id, span_id, eval_state in extracted:
            if isinstance(self.judge, SafetyGuardJudge) and "text" not in eval_state:
                eval_state = {"role": "output", "text": str(eval_state.get("answer") or eval_state.get("query") or "")}
            states.append(eval_state)
            metadatas.append({"trace_id": trace_id, "span_id": span_id})
        reports = self.judge.evaluate_batch(states, metadatas=metadatas)
        return [
            self._format_trace_result(tid, sid, rep)
            for (tid, sid, _), rep in zip(extracted, reports)
        ]
