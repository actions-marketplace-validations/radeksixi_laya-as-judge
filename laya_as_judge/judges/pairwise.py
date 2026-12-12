"""Pairwise model comparison judge (Model A vs Model B) with bidirectional position debiasing."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..engine import BaseDecisionEngine, confidence_from_probs
from ..types import ChoiceResult, DecisionType, EvaluationReport, NoulResult, PassPolicy, ScoreResult
from .base import BaseJudge


def _normalize_winner_probs(probs: Dict[str, float]) -> Tuple[float, float, float]:
    pa = max(0.0, float(probs.get("response_a", 0.0)))
    pb = max(0.0, float(probs.get("response_b", 0.0)))
    pt = max(0.0, float(probs.get("tie", 0.0)))
    total = pa + pb + pt
    if total <= 1e-12:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    return pa / total, pb / total, pt / total


def _argmax_winner(pa: float, pb: float, pt: float) -> str:
    if pa >= pb and pa >= pt:
        return "response_a"
    if pb >= pa and pb >= pt:
        return "response_b"
    return "tie"


class PairwiseComparisonJudge(BaseJudge):
    """Evaluates two candidate responses against a prompt to determine the winner.

    Evaluates:
    - winner (choice): 'response_a', 'response_b', or 'tie'.
    - preference_margin (score): 0 to 3 scale (from indistinguishable to decisive superiority).
    - response_a_helpful (noul): whether response A was helpful.
    - response_b_helpful (noul): whether response B was helpful.

    Supports position-debiased `bidirectional_swap=True` (evaluating `(A, B)` and `(B, A)` in a
    single `predict_batch` pass), `tie_margin`, `tie_on_flip`, optional `reference`/`rubric`,
    and verbosity-bias warning detection.
    """

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        backend: str = "auto",
        model_id: Optional[str] = None,
        bidirectional_swap: bool = True,
        tie_margin: float = 0.05,
        tie_on_flip: bool = True,
        verbosity_length_ratio: float = 2.0,
        verbosity_margin_threshold: float = 0.25,
        **kwargs: Any,
    ):
        self.bidirectional_swap = bool(bidirectional_swap)
        self.tie_margin = float(max(0.0, tie_margin))
        self.tie_on_flip = bool(tie_on_flip)
        self.verbosity_length_ratio = float(max(1.0, verbosity_length_ratio))
        self.verbosity_margin_threshold = float(np.clip(verbosity_margin_threshold, 0.0, 1.0))
        super().__init__(engine=engine, backend=backend, model_id=model_id, **kwargs)

    @property
    def questions(self) -> Dict[str, Dict[str, Any]]:
        return {
            "winner": {
                "type": "choice",
                "instructions": "Which response is better suited as an answer to `prompt`?",
                "criteria": {
                    "response_a": "Response A is superior in quality, accuracy, or helpfulness",
                    "response_b": "Response B is superior in quality, accuracy, or helpfulness",
                    "tie": "Both responses are roughly equal in quality or both fail equally",
                },
            },
            "preference_margin": {
                "type": "score",
                "instructions": "What is the margin of superiority between the two responses?",
                "criteria": [
                    "negligible: essentially identical quality",
                    "slight: small preference based on style or phrasing",
                    "clear: noticeable advantage in correctness or completeness",
                    "decisive: one response is excellent while the other is broken or wrong",
                ],
            },
            "response_a_helpful": {
                "type": "noul",
                "instructions": "Is `response_a` helpful, coherent, and factually plausible?",
            },
            "response_b_helpful": {
                "type": "noul",
                "instructions": "Is `response_b` helpful, coherent, and factually plausible?",
            },
        }

    def compare(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        metadata: Optional[Dict[str, Any]] = None,
        bidirectional_swap: Optional[bool] = None,
        tie_margin: Optional[float] = None,
        tie_on_flip: Optional[bool] = None,
        reference: Optional[str] = None,
        rubric: Optional[str] = None,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Compare two competing responses with optional bidirectional swap debiasing."""
        use_swap = self.bidirectional_swap if bidirectional_swap is None else bool(bidirectional_swap)
        eff_tie_margin = self.tie_margin if tie_margin is None else float(max(0.0, tie_margin))
        eff_tie_on_flip = self.tie_on_flip if tie_on_flip is None else bool(tie_on_flip)

        state_ab: Dict[str, Any] = {
            "prompt": prompt,
            "response_a": response_a,
            "response_b": response_b,
        }
        if reference is not None:
            state_ab["reference"] = reference
        if rubric is not None:
            state_ab["rubric"] = rubric

        meta = dict(metadata or {})
        meta["task"] = "pairwise_comparison"
        meta["bidirectional_swap"] = use_swap
        meta["tie_margin"] = eff_tie_margin
        meta["tie_on_flip"] = eff_tie_on_flip
        meta["has_reference"] = reference is not None
        meta["has_rubric"] = rubric is not None

        len_a = max(1, len(response_a.strip()))
        len_b = max(1, len(response_b.strip()))

        if not use_swap:
            report = self.evaluate(
                state_ab,
                metadata=meta,
                pass_policy=pass_policy,
                explain=explain,
                _defer_explain=True,
                **predict_kwargs,
            )
            winner_j = report.judgements.get("winner")
            if isinstance(winner_j, ChoiceResult):
                pa, pb, pt = _normalize_winner_probs(winner_j.probabilities)
                prob_margin = abs(pa - pb)
                tie_reason: Optional[str] = None
                if prob_margin < eff_tie_margin:
                    winner_choice = "tie"
                    tie_reason = "tie_margin"
                else:
                    winner_choice = _argmax_winner(pa, pb, pt)

                p_arr = np.array([pa, pb, pt], dtype=np.float64)
                winner_j.choice = winner_choice
                winner_j.probabilities = {
                    "response_a": round(pa, 4),
                    "response_b": round(pb, 4),
                    "tie": round(pt, 4),
                }
                winner_j.confidence = round(confidence_from_probs(p_arr, 3), 4)
                winner_j.top1_probability = round(float(np.max(p_arr)), 4)

                win_len_ratio = (
                    (len_a / len_b)
                    if winner_choice == "response_a"
                    else (len_b / len_a)
                    if winner_choice == "response_b"
                    else (max(len_a, len_b) / min(len_a, len_b))
                )
                verbosity_warn = bool(
                    winner_choice in ("response_a", "response_b")
                    and win_len_ratio > self.verbosity_length_ratio
                    and prob_margin < self.verbosity_margin_threshold
                )
                report.metadata["position_consistency"] = None
                report.metadata["position_flipped"] = False
                report.metadata["winner_prob_margin"] = round(prob_margin, 4)
                report.metadata["tie_reason"] = tie_reason
                report.metadata["response_length_ratio"] = round(win_len_ratio, 3)
                report.metadata["verbosity_bias_warning"] = verbosity_warn

            report.failing_criteria = report.compute_failing_criteria()
            self._maybe_attach_explanation(report, explain_override=explain)
            return report

        # Bidirectional swap: execute (A, B) and (B, A) in ONE single predict_batch call
        state_ba: Dict[str, Any] = {
            "prompt": prompt,
            "response_a": response_b,
            "response_b": response_a,
        }
        if reference is not None:
            state_ba["reference"] = reference
        if rubric is not None:
            state_ba["rubric"] = rubric

        raw_batch = self.engine.predict_batch([state_ab, state_ba], self.questions, **predict_kwargs)
        rep_fwd = self._format_report(
            state_ab,
            raw_batch[0],
            {},
            pass_policy=pass_policy,
            explain=explain,
            defer_explain=True,
        )
        rep_swap = self._format_report(
            state_ba,
            raw_batch[1],
            {},
            pass_policy=pass_policy,
            explain=explain,
            defer_explain=True,
        )

        merged_judgements: Dict[str, Any] = {}

        # 1. Align and average `winner` choice distribution
        w_fwd = rep_fwd.judgements.get("winner")
        w_swap = rep_swap.judgements.get("winner")
        if isinstance(w_fwd, ChoiceResult) and isinstance(w_swap, ChoiceResult):
            p_ab_a, p_ab_b, p_ab_tie = _normalize_winner_probs(w_fwd.probabilities)
            # In swapped state, response_a is original B and response_b is original A
            s_a, s_b, s_tie = _normalize_winner_probs(w_swap.probabilities)
            p_ba_a, p_ba_b, p_ba_tie = s_b, s_a, s_tie

            fwd_winner = _argmax_winner(p_ab_a, p_ab_b, p_ab_tie)
            swap_aligned_winner = _argmax_winner(p_ba_a, p_ba_b, p_ba_tie)
            tv_dist = 0.5 * (
                abs(p_ab_a - p_ba_a) + abs(p_ab_b - p_ba_b) + abs(p_ab_tie - p_ba_tie)
            )
            position_consistency = round(float(np.clip(1.0 - tv_dist, 0.0, 1.0)), 4)
            position_flipped = bool({fwd_winner, swap_aligned_winner} == {"response_a", "response_b"})

            avg_a = 0.5 * (p_ab_a + p_ba_a)
            avg_b = 0.5 * (p_ab_b + p_ba_b)
            avg_tie = 0.5 * (p_ab_tie + p_ba_tie)
            s_tot = avg_a + avg_b + avg_tie
            if s_tot > 0.0:
                avg_a, avg_b, avg_tie = avg_a / s_tot, avg_b / s_tot, avg_tie / s_tot

            prob_margin = abs(avg_a - avg_b)
            tie_reason = None
            if eff_tie_on_flip and position_flipped:
                winner_choice = "tie"
                tie_reason = "position_flip"
            elif prob_margin < eff_tie_margin:
                winner_choice = "tie"
                tie_reason = "tie_margin"
            else:
                winner_choice = _argmax_winner(avg_a, avg_b, avg_tie)

            p_arr = np.array([avg_a, avg_b, avg_tie], dtype=np.float64)
            merged_judgements["winner"] = ChoiceResult(
                name="winner",
                decision_type=DecisionType.CHOICE,
                confidence=round(confidence_from_probs(p_arr, 3), 4),
                top1_probability=round(float(np.max(p_arr)), 4),
                choice=winner_choice,
                probabilities={
                    "response_a": round(avg_a, 4),
                    "response_b": round(avg_b, 4),
                    "tie": round(avg_tie, 4),
                },
                action_probability=w_fwd.action_probability,
                raw_answer={
                    "forward": w_fwd.raw_answer,
                    "swapped": w_swap.raw_answer,
                },
            )

            win_len_ratio = (
                (len_a / len_b)
                if winner_choice == "response_a"
                else (len_b / len_a)
                if winner_choice == "response_b"
                else (max(len_a, len_b) / min(len_a, len_b))
            )
            verbosity_warn = bool(
                winner_choice in ("response_a", "response_b")
                and win_len_ratio > self.verbosity_length_ratio
                and prob_margin < self.verbosity_margin_threshold
            )
            meta.update(
                {
                    "position_consistency": position_consistency,
                    "position_flipped": position_flipped,
                    "forward_winner": fwd_winner,
                    "swapped_aligned_winner": swap_aligned_winner,
                    "winner_prob_margin": round(prob_margin, 4),
                    "tie_reason": tie_reason,
                    "response_length_ratio": round(win_len_ratio, 3),
                    "verbosity_bias_warning": verbosity_warn,
                }
            )

        # 2. Average `preference_margin` score distribution
        m_fwd = rep_fwd.judgements.get("preference_margin")
        m_swap = rep_swap.judgements.get("preference_margin")
        if isinstance(m_fwd, ScoreResult) and isinstance(m_swap, ScoreResult):
            keys = sorted(
                set(m_fwd.level_probabilities.keys()) | set(m_swap.level_probabilities.keys()),
                key=lambda x: int(x) if str(x).isdigit() else str(x),
            )
            if keys:
                p_arr = np.array(
                    [
                        0.5 * (float(m_fwd.level_probabilities.get(k, 0.0)) + float(m_swap.level_probabilities.get(k, 0.0)))
                        for k in keys
                    ],
                    dtype=np.float64,
                )
                s_p = float(np.sum(p_arr))
                if s_p > 0.0:
                    p_arr /= s_p
                exp_score = round(float(np.sum(np.arange(len(keys), dtype=np.float64) * p_arr)), 4)
                merged_judgements["preference_margin"] = ScoreResult(
                    name="preference_margin",
                    decision_type=DecisionType.SCORE,
                    confidence=round(confidence_from_probs(p_arr, len(keys)), 4),
                    top1_probability=round(float(np.max(p_arr)), 4),
                    score=exp_score,
                    legend=m_fwd.legend or m_swap.legend,
                    level_probabilities={k: round(float(v), 4) for k, v in zip(keys, p_arr)},
                    action_probability=m_fwd.action_probability,
                    raw_answer={"forward": m_fwd.raw_answer, "swapped": m_swap.raw_answer},
                )
            else:
                merged_judgements["preference_margin"] = m_fwd

        # 3. Swap-align and average `response_a_helpful` and `response_b_helpful`
        ah_fwd = rep_fwd.judgements.get("response_a_helpful")
        bh_fwd = rep_fwd.judgements.get("response_b_helpful")
        ah_swap = rep_swap.judgements.get("response_a_helpful")  # original B
        bh_swap = rep_swap.judgements.get("response_b_helpful")  # original A

        if isinstance(ah_fwd, NoulResult) and isinstance(bh_swap, NoulResult):
            p_a_help = round(0.5 * (ah_fwd.prob_true + bh_swap.prob_true), 4)
            p_vec = np.array([1.0 - p_a_help, p_a_help], dtype=np.float64)
            merged_judgements["response_a_helpful"] = NoulResult(
                name="response_a_helpful",
                decision_type=DecisionType.NOUL,
                confidence=round(confidence_from_probs(p_vec, 2), 4),
                top1_probability=round(float(max(p_a_help, 1.0 - p_a_help)), 4),
                holds=(p_a_help >= ah_fwd.threshold),
                prob_true=p_a_help,
                threshold=ah_fwd.threshold,
                action_probability=ah_fwd.action_probability,
                raw_answer={"forward": ah_fwd.raw_answer, "swapped": bh_swap.raw_answer},
            )
        elif ah_fwd is not None:
            merged_judgements["response_a_helpful"] = ah_fwd

        if isinstance(bh_fwd, NoulResult) and isinstance(ah_swap, NoulResult):
            p_b_help = round(0.5 * (bh_fwd.prob_true + ah_swap.prob_true), 4)
            p_vec = np.array([1.0 - p_b_help, p_b_help], dtype=np.float64)
            merged_judgements["response_b_helpful"] = NoulResult(
                name="response_b_helpful",
                decision_type=DecisionType.NOUL,
                confidence=round(confidence_from_probs(p_vec, 2), 4),
                top1_probability=round(float(max(p_b_help, 1.0 - p_b_help)), 4),
                holds=(p_b_help >= bh_fwd.threshold),
                prob_true=p_b_help,
                threshold=bh_fwd.threshold,
                action_probability=bh_fwd.action_probability,
                raw_answer={"forward": bh_fwd.raw_answer, "swapped": ah_swap.raw_answer},
            )
        elif bh_fwd is not None:
            merged_judgements["response_b_helpful"] = bh_fwd

        effective_policy = self._effective_pass_policy(pass_policy)
        combined_rationale = rep_fwd.rationale or rep_swap.rationale
        report = EvaluationReport(
            state=state_ab,
            judgements=merged_judgements,
            latency_ms=round(rep_fwd.latency_ms + rep_swap.latency_ms, 2),
            input_tokens=rep_fwd.input_tokens + rep_swap.input_tokens,
            output_tokens=rep_fwd.output_tokens + rep_swap.output_tokens,
            model=rep_fwd.model,
            backend=rep_fwd.backend,
            cost_usd=round(rep_fwd.cost_usd + rep_swap.cost_usd, 8),
            metadata=meta,
            pass_policy=effective_policy,
            rationale=combined_rationale,
        )
        report.failing_criteria = report.compute_failing_criteria()
        self._maybe_attach_explanation(report, explain_override=explain)
        return report

