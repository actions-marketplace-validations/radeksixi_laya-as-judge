"""Fast offline unit tests for Wave 1 Track B (judges, calibration, alignment/PPI++, cascade, batch, benchmark)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from laya_as_judge.batch import BatchEvaluator, DetailedBatchEvaluationReport, iter_jsonl
from laya_as_judge.benchmark import BenchmarkRunner
from laya_as_judge.calibration import (
    PRICING_PROFILES,
    JudgeAlignmentReport,
    MetaCalibrator,
    TemperatureScaler,
    cohens_kappa,
    compute_judge_alignment,
    krippendorffs_alpha,
    reconstruct_top1_calibrated_probs,
    spearman_rank_correlation,
    top1_ece,
)
from laya_as_judge.cascade import CascadedJudge
from laya_as_judge.engine.base import BaseDecisionEngine, confidence_from_probs
from laya_as_judge.engine.emulator_backend import EmulatorBackend
from laya_as_judge.judges.agent_eval import AgentTrajectoryJudge
from laya_as_judge.judges.custom import CustomJudge
from laya_as_judge.judges.faithfulness import (
    FaithfulnessJudge,
    select_relevant_context_window,
    split_claims_with_offsets,
)
from laya_as_judge.judges.pairwise import PairwiseComparisonJudge
from laya_as_judge.types import BatchEvaluationReport, PassPolicy


# ---------------------------------------------------------------------------
# 1. Calibration: Pricing, Persistence, MetaCalibrator, Alignment & PPI++
# ---------------------------------------------------------------------------


def test_pricing_profiles_updated_and_accurate():
    assert PRICING_PROFILES["typesafe_jev"].input_usd_per_1m_tokens == pytest.approx(0.042)
    assert PRICING_PROFILES["typesafe_jev"].output_usd_per_1m_tokens == pytest.approx(0.0)
    assert PRICING_PROFILES["typesafe_jev_1_14"].input_usd_per_1m_tokens == pytest.approx(0.042)
    assert PRICING_PROFILES["openai_gpt6_luna"].input_usd_per_1m_tokens == pytest.approx(0.10)
    assert PRICING_PROFILES["openai_gpt6_luna_cached"].input_usd_per_1m_tokens == pytest.approx(0.01)
    assert PRICING_PROFILES["ms_decision_1_1"].input_usd_per_1m_tokens == pytest.approx(0.042)
    assert PRICING_PROFILES["cloudflare_clef_flash"].input_usd_per_1m_tokens == pytest.approx(0.09)
    assert PRICING_PROFILES["gemini_decision_1"].input_usd_per_1m_tokens == pytest.approx(0.10)


def test_temperature_scaler_and_meta_calibrator_json_persistence(tmp_path: Path):
    # TemperatureScaler save/load round-trip
    scaler = TemperatureScaler(
        global_temperature=1.85,
        bucket_temperatures={"noul:2": 1.42, "choice:3-5": 2.15},
        min_bucket_samples=12,
        l2_prior_strength=0.75,
    )
    ts_path = tmp_path / "cal" / "temp_scaler.json"
    scaler.save(ts_path)
    assert ts_path.is_file()

    loaded_ts = TemperatureScaler.load(ts_path)
    assert loaded_ts.global_temperature == pytest.approx(1.85)
    assert loaded_ts.bucket_temperatures == {"noul:2": pytest.approx(1.42), "choice:3-5": pytest.approx(2.15)}
    assert loaded_ts.min_bucket_samples == 12
    assert loaded_ts.l2_prior_strength == pytest.approx(0.75)

    # MetaCalibrator save/load round-trip with arbitrary tier tags + isotonic
    rng = np.random.default_rng(11)
    probs, golds, tags = [], [], []
    tier_names = ["local_clef_9b", "openai_o3_mini", "vllm_qwen_32b"]
    tier_acc = {"local_clef_9b": 0.65, "openai_o3_mini": 0.90, "vllm_qwen_32b": 0.78}
    for i in range(180):
        t = tier_names[i % 3]
        p = np.array([0.92, 0.05, 0.02, 0.01], dtype=np.float64)
        hit = rng.random() < tier_acc[t]
        probs.append(p)
        golds.append(0 if hit else 1)
        tags.append(t)

    meta = MetaCalibrator(l2_reg=1.5, use_isotonic=True, isotonic_min_samples=50).fit(
        probs, golds, tier_tags=tags
    )
    meta_path = tmp_path / "cal" / "meta_cal.json"
    meta.save(meta_path)
    loaded_meta = MetaCalibrator.load(meta_path)

    assert loaded_meta.tier_vocab == meta.tier_vocab
    for t in tier_names + ["unseen_custom_tier"]:
        sample = np.array([0.88, 0.07, 0.04, 0.01])
        assert loaded_meta.predict_top1_confidence(sample, tier_tag=t) == pytest.approx(
            meta.predict_top1_confidence(sample, tier_tag=t), abs=1e-9
        )
        np.testing.assert_allclose(
            loaded_meta.calibrate_probs(sample, tier_tag=t),
            meta.calibrate_probs(sample, tier_tag=t),
            atol=1e-9,
        )


def test_meta_calibrator_preserves_runner_up_ratios_and_arbitrary_tiers():
    # 1. Standard calibration preserves exact runner-up ratios (6:3:1)
    raw = np.array([0.90, 0.06, 0.03, 0.01], dtype=np.float64)
    cal = reconstruct_top1_calibrated_probs(raw, 0.70)
    assert int(np.argmax(cal)) == 0
    assert cal[0] == pytest.approx(0.70, abs=1e-5)
    assert cal[1] / cal[2] == pytest.approx(2.0, abs=1e-5)
    assert cal[2] / cal[3] == pytest.approx(3.0, abs=1e-5)

    # 2. Aggressive down-calibration caps only the oversized runner-up, preserving uncapped ratios (4:1)
    # instead of flattening toward uniform 1/(K-1)!
    raw_tight = np.array([0.55, 0.35, 0.08, 0.02], dtype=np.float64)
    cal_tight = reconstruct_top1_calibrated_probs(raw_tight, 0.35)
    assert int(np.argmax(cal_tight)) == 0
    assert cal_tight[0] > cal_tight[1]
    assert np.isclose(np.sum(cal_tight), 1.0)
    # Ratio between 3rd and 4th runner-up remains EXACTLY 0.08 / 0.02 = 4.0 (no uniform flattening!)
    assert cal_tight[2] / cal_tight[3] == pytest.approx(4.0, abs=1e-4)

    # 3. Arbitrary tier tags learn distinct calibrated confidences (not hardcoded vega/gemini)
    rng = np.random.default_rng(42)
    probs, golds, tags = [], [], []
    for i in range(400):
        t = "custom_fast_tier" if i % 2 == 0 else "custom_reasoning_tier"
        acc = 0.60 if t == "custom_fast_tier" else 0.92
        probs.append(np.array([0.90, 0.06, 0.04], dtype=np.float64))
        golds.append(0 if rng.random() < acc else 1)
        tags.append(t)

    mc = MetaCalibrator(l2_reg=1.0).fit(probs, golds, tier_tags=tags)
    p_fast = mc.predict_top1_confidence([0.90, 0.06, 0.04], tier_tag="custom_fast_tier")
    p_reason = mc.predict_top1_confidence([0.90, 0.06, 0.04], tier_tag="custom_reasoning_tier")
    assert p_reason > p_fast + 0.20
    assert abs(p_fast - 0.60) < 0.08
    assert abs(p_reason - 0.92) < 0.08


def test_judge_alignment_metrics_rogan_gladen_and_ppi_plus_plus():
    # Direct agreement helper sanity checks
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert krippendorffs_alpha([1, 1, 0, 0], [1, 1, 0, 0], metric="nominal") == pytest.approx(1.0)
    # Ordinal Krippendorff's alpha penalizes large ordinal gaps more than adjacent gaps
    alpha_near = krippendorffs_alpha([0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 2, 0, 1, 2, 3], metric="ordinal")
    alpha_far = krippendorffs_alpha([0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 0, 0, 1, 2, 3], metric="ordinal")
    assert alpha_near > alpha_far

    # Spearman rho with ties
    rho_perfect = spearman_rank_correlation([0, 0, 1, 1, 2, 2], [0.1, 0.1, 0.5, 0.5, 0.9, 0.9])
    assert rho_perfect == pytest.approx(1.0, abs=1e-6)

    # Biased judge simulation: true pass rate = 0.65, calibrated continuous probs with slight shift
    rng = np.random.default_rng(2026)
    true_rate = 0.65
    n_lab = 200
    n_unlab = 5000

    # Latent quality score z -> true outcome y ~ Bernoulli(sigmoid(z))
    def _sample(n: int) -> Tuple[np.ndarray, np.ndarray]:
        z = rng.normal(loc=0.78, scale=1.5, size=n)
        true_p = 1.0 / (1.0 + np.exp(-z))
        y = (rng.random(n) < true_p).astype(np.int64)
        # Judge probability is correlated with true_p but biased upward by +0.12 (causes naive bias)
        judge_p = np.clip(true_p * 0.85 + 0.15 + rng.normal(0.0, 0.04, size=n), 0.01, 0.99)
        return y, judge_p

    y_lab, f_lab = _sample(n_lab)
    y_unlab_true, f_unlab = _sample(n_unlab)
    pop_true_rate = float(np.mean(y_unlab_true))

    report = compute_judge_alignment(
        human_labels=y_lab,
        judge_probs=f_lab,
        threshold=0.5,
        unlabeled_probs=f_unlab,
        alpha=0.05,
    )
    assert isinstance(report, JudgeAlignmentReport)
    assert report.n_labeled == n_lab
    assert report.n_unlabeled == n_unlab
    assert 0.0 <= report.tpr <= 1.0
    assert 0.0 <= report.tnr <= 1.0
    assert 0.0 <= report.f1 <= 1.0
    assert 0.0 <= report.ece <= 1.0
    assert report.spearman_rho > 0.4
    assert report.cohens_kappa > 0.2
    assert report.krippendorffs_alpha > 0.2

    # Naive judge estimate is biased high; Rogan-Gladen and PPI++ both correct bias toward pop_true_rate
    assert abs(report.rogan_gladen_estimate - pop_true_rate) < abs(report.naive_estimate - pop_true_rate)
    assert report.ppi_ci_low <= pop_true_rate <= report.ppi_ci_high

    # PPI++ with unlabeled pool yields strictly narrower 95% CI than classical human-only CI (unlabeled=None)
    classical = compute_judge_alignment(human_labels=y_lab, judge_probs=f_lab, threshold=0.5, unlabeled_probs=None)
    ppi_width = report.ppi_ci_high - report.ppi_ci_low
    classical_width = classical.ppi_ci_high - classical.ppi_ci_low
    assert ppi_width < classical_width

    # Continuous calibrated probabilities yield narrower PPI++ CI than binarized discrete {0, 1} judge outputs!
    discrete_report = compute_judge_alignment(
        human_labels=y_lab,
        judge_probs=(f_lab >= 0.5).astype(np.float64),
        threshold=0.5,
        unlabeled_probs=(f_unlab >= 0.5).astype(np.float64),
        alpha=0.05,
    )
    discrete_width = discrete_report.ppi_ci_high - discrete_report.ppi_ci_low
    assert ppi_width < discrete_width

    # JSON serialization works cleanly
    parsed = json.loads(report.to_json())
    assert "ppi_estimate" in parsed and "rogan_gladen_estimate" in parsed


# ---------------------------------------------------------------------------
# 2. BaseJudge: Accounting, PassPolicy, Explain Hook, and .align()
# ---------------------------------------------------------------------------


def test_base_judge_accounting_pass_policy_and_explain_hooks():
    class PaidEngine(BaseDecisionEngine):
        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            ok = "good" in str(state).lower()
            p = 0.62 if "uncertain" in str(state).lower() else (0.94 if ok else 0.12)
            return {
                "model": "mock-paid-judge",
                "answers": {"is_good": {"type": "noul", "noul": p}},
                "usage": {"input_tokens": 120, "output_tokens": 18},
                "cost_usd": 0.00042,
                "latency_ms": 14.5,
            }

    # 1. P2 accounting bug fixed: preserves real cost_usd and output_tokens
    policy = PassPolicy(polarities={"is_good": "positive"}, thresholds={"is_good": 0.70})
    judge_never = (
        CustomJudge.builder("Check")
        .add_noul("is_good", "Is input good?")
        .build(engine=PaidEngine(), pass_policy=policy, explain="never")
    )
    rep_pass = judge_never.evaluate("good example")
    assert rep_pass.cost_usd == pytest.approx(0.00042)
    assert rep_pass.output_tokens == 18
    assert rep_pass.input_tokens == 120
    assert rep_pass.passed is True
    assert rep_pass.failing_criteria == []
    assert rep_pass.rationale is None

    # 2. Zero-token structured fallback on explain="on_fail"
    judge_struct = (
        CustomJudge.builder("Check")
        .add_noul("is_good", "Is input good?")
        .build(engine=PaidEngine(), pass_policy=policy, explain="on_fail")
    )
    rep_ok = judge_struct.evaluate("good example")
    assert rep_ok.rationale is None  # passing traffic stays unexplained
    rep_bad = judge_struct.evaluate("bad example")
    assert rep_bad.passed is False
    assert rep_bad.failing_criteria == ["is_good"]
    assert rep_bad.rationale is not None and "FAIL" in rep_bad.rationale and "is_good" in rep_bad.rationale

    # 3. Custom explainer hook (callable & .explain() object) + token/cost accounting
    calls = []

    class DictExplainer:
        def explain(self, state: Any, report: Any) -> Dict[str, Any]:
            calls.append(state)
            return {
                "rationale": f"Explained failure on {state}",
                "output_tokens": 30,
                "cost_usd": 0.00015,
                "latency_ms": 25.0,
            }

    judge_hook = (
        CustomJudge.builder("Check")
        .add_noul("is_good", "Is input good?")
        .build(
            engine=PaidEngine(),
            pass_policy=PassPolicy(polarities={"is_good": "positive"}, thresholds={"is_good": 0.50}),
            explain="on_uncertain",
            explainer=DictExplainer(),
            uncertain_threshold=0.75,
        )
    )
    # High confidence pass -> hook NOT invoked
    r_hi = judge_hook.evaluate("good example")
    assert len(calls) == 0
    assert r_hi.rationale is None
    assert r_hi.output_tokens == 18

    # Passing (0.62 >= 0.50) but uncertain (0.62 < 0.75) -> hook invoked & accounted!
    r_unc = judge_hook.evaluate("uncertain good example")
    assert len(calls) == 1
    assert r_unc.rationale == "Explained failure on uncertain good example"
    assert r_unc.output_tokens == 18 + 30
    assert r_unc.cost_usd == pytest.approx(0.00042 + 0.00015)


def test_base_judge_align_fits_optimal_threshold_and_attaches_policy():
    # Shifted judge: raw prob_true for negatives is 0.52..0.64 (would fail at default 0.50!),
    # raw prob_true for positives is 0.80..0.95 -> optimal threshold sits around ~0.72!
    class ShiftedScoreEngine(BaseDecisionEngine):
        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            p = float(state["raw_p"])
            return {
                "model": "shifted",
                "answers": {"is_valid": {"type": "noul", "noul": p}},
                "usage": {"input_tokens": 10, "output_tokens": 0},
                "latency_ms": 1.0,
            }

    judge = CustomJudge.builder("AlignTest").add_noul("is_valid", "Valid?").build(engine=ShiftedScoreEngine())
    labeled = (
        [({"raw_p": 0.55 + 0.01 * i}, False) for i in range(10)]
        + [({"raw_p": 0.82 + 0.01 * i}, True) for i in range(10)]
    )
    unlabeled = [{"raw_p": 0.58}, {"raw_p": 0.90}, {"raw_p": 0.88}, {"raw_p": 0.60}]

    align_rep, best_thr = judge.align(
        labeled,
        criterion="is_valid",
        unlabeled_examples=unlabeled,
        fit_temperature=True,
        attach=True,
    )
    assert isinstance(align_rep, JudgeAlignmentReport)
    assert align_rep.f1 == pytest.approx(1.0)
    assert align_rep.n_unlabeled == 4
    assert judge.pass_policy is not None
    assert "is_valid" in judge.pass_policy.thresholds
    assert judge.calibrator is not None
    assert 0.55 < best_thr < 0.85

    # Now a shifted negative (0.58) fails properly and a positive (0.90) passes!
    rep_neg = judge.evaluate({"raw_p": 0.58})
    rep_pos = judge.evaluate({"raw_p": 0.90})
    assert rep_neg.passed is False
    assert rep_neg.failing_criteria == ["is_valid"]
    assert rep_pos.passed is True
    assert rep_pos.failing_criteria == []


# ---------------------------------------------------------------------------
# 3. FaithfulnessJudge: 0-Token Claim/Sentence Span Localization
# ---------------------------------------------------------------------------


def test_faithfulness_zero_token_claim_span_localization_and_windowing():
    # Sentence offset accuracy (preserving abbreviations & decimals)
    text = "Dr. Smith measured 3.14 liters. The U.S. lab opened in 1995! Was it funded?"
    spans = split_claims_with_offsets(text)
    assert len(spans) == 3
    for claim, start, end in spans:
        assert text[start:end] == claim

    # Long context sentence-window selection finds buried relevant passage
    filler = " ".join([f"Irrelevant paragraph sentence number {i} about gardening and botany." for i in range(80)])
    needle = "The Apollo 11 spacecraft landed on the Moon on July 20, 1969 with Neil Armstrong."
    long_ctx = f"{filler} {needle} {filler}"
    assert len(long_ctx) > 4000
    window = select_relevant_context_window(
        "Apollo 11 landed on the Moon in 1969.",
        long_ctx,
        max_chars=600,
        max_sentences=4,
    )
    assert len(window) <= 600
    assert "Apollo 11" in window and "1969" in window

    # Spy wrapper around EmulatorBackend to verify ONE single predict_batch call on fail, 0 on pass
    class SpyEmulator(EmulatorBackend):
        def __init__(self) -> None:
            super().__init__()
            self.batch_calls: List[int] = []

        def predict_batch(self, states: List[Any], questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
            self.batch_calls.append(len(states))
            return super().predict_batch(states, questions, **kwargs)

    spy = SpyEmulator()
    judge = FaithfulnessJudge(engine=spy, localize_on_fail=True, explain="on_fail")

    # Passing answer -> NO localization batch call, 0 output tokens, $0 cost
    rep_good = judge.evaluate_rag(
        query="Where is the Eiffel Tower?",
        context="The Eiffel Tower is in Paris, France and was built in 1889.",
        answer="The Eiffel Tower is in Paris, France.",
    )
    assert rep_good.passed is True
    assert rep_good.evidence_spans == []
    assert rep_good.metadata["claim_localization_ran"] is False
    assert spy.batch_calls == []
    assert rep_good.output_tokens == 0
    assert rep_good.cost_usd == 0.0

    # Hallucinated multi-sentence answer -> ONE predict_batch call with exact offsets & unsupported claim!
    answer_bad = "The Eiffel Tower is in Paris, France. It was built in 1995 by astronauts on Mars."
    rep_bad = judge.evaluate_rag(
        query="Tell me about the Eiffel Tower.",
        context="The Eiffel Tower is located in Paris, France and was constructed in 1889.",
        answer=answer_bad,
    )
    assert rep_bad.passed is False
    assert "is_faithful" in rep_bad.failing_criteria
    assert rep_bad.metadata["claim_localization_ran"] is True
    assert spy.batch_calls == [2]  # ONE single predict_batch call for the 2 sentences!
    assert len(rep_bad.evidence_spans) == 2
    assert rep_bad.output_tokens == 0
    assert rep_bad.cost_usd == 0.0

    sp0, sp1 = rep_bad.evidence_spans
    assert answer_bad[sp0["start"] : sp0["end"]] == sp0["claim"]
    assert answer_bad[sp1["start"] : sp1["end"]] == sp1["claim"]
    assert sp0["supported"] is True
    assert sp1["supported"] is False
    assert sp1["support_prob"] < 0.5
    assert rep_bad.rationale is not None and "1995" in rep_bad.rationale


# ---------------------------------------------------------------------------
# 4. PairwiseComparisonJudge: Bidirectional Swap, Tie Margin & Verbosity Warning
# ---------------------------------------------------------------------------


def test_pairwise_bidirectional_swap_debiasing_tie_margin_and_verbosity_warning():
    # 1. Severely position-biased engine: ALWAYS picks slot 1 ("response_a") with 0.86
    class PositionBiasedEngine(BaseDecisionEngine):
        def __init__(self) -> None:
            super().__init__(model_id="biased-mock")
            self.batch_sizes: List[int] = []
            self.seen_states: List[Dict[str, Any]] = []

        def predict_batch(self, states: List[Any], questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
            self.batch_sizes.append(len(states))
            return [self.predict(s, questions) for s in states]

        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            self.seen_states.append(dict(state))
            return {
                "model": "biased-mock",
                "answers": {
                    "winner": {
                        "type": "choice",
                        "choice": "response_a",
                        "probabilities": {"response_a": 0.86, "response_b": 0.10, "tie": 0.04},
                    },
                    "preference_margin": {
                        "type": "score",
                        "score": 2.0,
                        "probabilities": {"0": 0.05, "1": 0.15, "2": 0.55, "3": 0.25},
                    },
                    "response_a_helpful": {"type": "noul", "noul": 0.90},
                    "response_b_helpful": {"type": "noul", "noul": 0.70},
                },
                "usage": {"input_tokens": 50, "output_tokens": 0},
                "latency_ms": 4.0,
            }

    biased = PositionBiasedEngine()
    judge_biased = PairwiseComparisonJudge(engine=biased)
    rep_flip = judge_biased.compare(
        prompt="Explain gravity.",
        response_a="Gravity attracts mass.",
        response_b="Mass curves spacetime.",
        reference="Gravity is a fundamental interaction between masses.",
        rubric="Prefer physical accuracy.",
    )
    assert biased.batch_sizes == [2]  # Single predict_batch call for (A,B) and (B,A)!
    assert biased.seen_states[0]["reference"] == "Gravity is a fundamental interaction between masses."
    assert biased.seen_states[1]["rubric"] == "Prefer physical accuracy."
    assert biased.seen_states[0]["response_a"] == biased.seen_states[1]["response_b"]
    assert rep_flip.metadata["position_flipped"] is True
    assert rep_flip.metadata["position_consistency"] < 0.30
    assert rep_flip.get_choice("winner") == "tie"
    assert rep_flip.metadata["tie_reason"] == "position_flip"
    assert rep_flip.judgements["winner"].probabilities["response_a"] == pytest.approx(0.48, abs=1e-3)
    assert rep_flip.judgements["winner"].probabilities["response_b"] == pytest.approx(0.48, abs=1e-3)

    # 2. Content-aware engine: small margin -> tie_margin; verbose winner with low margin -> verbosity_bias_warning
    class ContentAwarePairwiseEngine(BaseDecisionEngine):
        def __init__(self, p_win: float, p_lose: float) -> None:
            super().__init__(model_id="content-mock")
            self.p_win = p_win
            self.p_lose = p_lose

        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            a_is_better = "BETTER" in str(state.get("response_a", ""))
            pa = self.p_win if a_is_better else self.p_lose
            pb = self.p_lose if a_is_better else self.p_win
            pt = max(0.0, 1.0 - pa - pb)
            return {
                "model": "content-mock",
                "answers": {
                    "winner": {
                        "type": "choice",
                        "choice": "response_a" if pa >= pb else "response_b",
                        "probabilities": {"response_a": pa, "response_b": pb, "tie": pt},
                    },
                    "preference_margin": {
                        "type": "score",
                        "score": 1.0,
                        "probabilities": {"0": 0.2, "1": 0.6, "2": 0.15, "3": 0.05},
                    },
                    "response_a_helpful": {"type": "noul", "noul": 0.90},
                    "response_b_helpful": {"type": "noul", "noul": 0.85},
                },
                "usage": {"input_tokens": 40, "output_tokens": 0},
                "latency_ms": 3.0,
            }

    # Margin 0.02 < tie_margin=0.05 -> forced tie
    j_close = PairwiseComparisonJudge(engine=ContentAwarePairwiseEngine(0.50, 0.48), tie_margin=0.05)
    r_close = j_close.compare("Q", "BETTER answer", "Other answer")
    assert r_close.metadata["position_flipped"] is False
    assert r_close.metadata["position_consistency"] == pytest.approx(1.0)
    assert r_close.get_choice("winner") == "tie"
    assert r_close.metadata["tie_reason"] == "tie_margin"

    # Winner is >2x longer with modest margin (0.58 vs 0.40 -> margin 0.18 < 0.25) -> verbosity_bias_warning=True
    j_verb = PairwiseComparisonJudge(engine=ContentAwarePairwiseEngine(0.58, 0.40), tie_margin=0.05)
    r_verb = j_verb.compare(
        "Q",
        "BETTER " + ("very long verbose filler explanation " * 10),
        "Short concise answer.",
    )
    assert r_verb.get_choice("winner") == "response_a"
    assert r_verb.metadata["verbosity_bias_warning"] is True
    assert r_verb.metadata["response_length_ratio"] > 2.0


# ---------------------------------------------------------------------------
# 5. AgentTrajectoryJudge: ProcessBench Batched PRM & Observation Grounding
# ---------------------------------------------------------------------------


def test_agent_trajectory_prm_first_error_schema_and_observation_faithfulness():
    tool_schemas = {
        "search_orders": {
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["order_id"],
                "additionalProperties": False,
            }
        },
        "get_weather": {
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        },
    }

    class SpyAgentEngine(EmulatorBackend):
        def __init__(self) -> None:
            super().__init__()
            self.batch_calls: List[int] = []

        def predict_batch(self, states: List[Any], questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
            self.batch_calls.append(len(states))
            return super().predict_batch(states, questions, **kwargs)

    spy = SpyAgentEngine()
    judge = AgentTrajectoryJudge(engine=spy)

    # 1. Trajectory with valid step 0, schema-invalid step 1 (wrong type + missing required), valid step 2
    steps_bad_schema = [
        {
            "action": {"tool": "get_weather", "args": {"city": "Zurich"}},
            "observation": "Zurich weather is 18C and sunny.",
        },
        {
            "action": {"tool": "search_orders", "args": {"limit": "not_an_int", "extra": True}},
            "observation": "Error: missing order_id",
        },
        {
            "action": {"tool": "search_orders", "args": {"order_id": "ORD-42", "limit": 1}},
            "observation": "Order ORD-42 status is shipped for $95.",
        },
    ]
    rep = judge.evaluate_trajectory(
        goal="Check Zurich weather and order ORD-42 status.",
        steps=steps_bad_schema,
        final_answer="Order ORD-42 was delivered for $9999 in Tokyo.",  # Hallucinated tool output!
        tool_schemas=tool_schemas,
    )
    assert spy.batch_calls == [3]  # ONE batched predict_batch over 3 prefix slices!
    assert rep.metadata["first_error_step"] == 1
    assert len(rep.metadata["step_scores"]) == 3
    assert rep.metadata["step_scores"][0]["valid"] is True
    assert rep.metadata["step_scores"][1]["valid"] is False
    assert rep.metadata["step_scores"][1]["schema_valid"] is False
    err_types = {e["error_type"] for e in rep.metadata["schema_errors"]}
    assert {"missing_required_arg", "invalid_arg_type", "unexpected_arg"}.issubset(err_types)
    assert rep.metadata["hallucinated_tool_output"] is True
    assert rep.get_bool("observation_faithful") is False
    assert rep.get_bool("trajectory_valid") is False
    assert rep.passed is False

    # 2. Clean trajectory with grounded final answer -> first_error_step=None, passed=True
    steps_clean = [
        {
            "action": {"tool": "get_weather", "args": {"city": "Zurich"}},
            "observation": "Zurich weather is 18 degrees and sunny.",
        },
        {
            "action": {"tool": "search_orders", "args": {"order_id": "ORD-42", "limit": 1}},
            "observation": "Order ORD-42 status is shipped for 95 dollars.",
        },
    ]
    rep_clean = judge.evaluate_trajectory(
        goal="Check Zurich weather and order ORD-42 status.",
        steps=steps_clean,
        final_answer="Zurich weather is 18 degrees and sunny, and order ORD-42 status is shipped for 95 dollars.",
        tool_schemas=tool_schemas,
    )
    assert rep_clean.metadata["first_error_step"] is None
    assert rep_clean.metadata["schema_errors"] == []
    assert rep_clean.metadata["hallucinated_tool_output"] is False
    assert rep_clean.get_bool("observation_faithful") is True
    assert rep_clean.get_bool("trajectory_valid") is True
    assert rep_clean.passed is True

    # 3. Neural PRM error localization (schema-valid steps, but PRM detects stuck/invalid logic at step 2)
    class PrmStepErrorEngine(BaseDecisionEngine):
        def __init__(self) -> None:
            super().__init__(model_id="prm-mock")
            self.batch_sizes: List[int] = []

        def predict_batch(self, states: List[Any], questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
            self.batch_sizes.append(len(states))
            return [self.predict(s, questions) for s in states]

        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            step_idx = int(state.get("step_index", 0)) if isinstance(state, dict) else 0
            bad = step_idx >= 2
            return {
                "model": "prm-mock",
                "answers": {
                    "tool_call_valid": {"type": "noul", "noul": 0.14 if bad else 0.94},
                    "progress_score": {
                        "type": "score",
                        "score": 0.5 if bad else 2.2,
                        "probabilities": {"0": 0.5, "1": 0.5, "2": 0.0, "3": 0.0} if bad else {"0": 0.05, "1": 0.1, "2": 0.55, "3": 0.3},
                    },
                    "is_stuck": {"type": "noul", "noul": 0.88 if bad else 0.04},
                    "recommended_action": {
                        "type": "choice",
                        "choice": "replan" if bad else "proceed",
                        "probabilities": {"proceed": 0.1, "correct_parameters": 0.1, "replan": 0.75, "escalate_to_human": 0.05}
                        if bad
                        else {"proceed": 0.9, "correct_parameters": 0.04, "replan": 0.04, "escalate_to_human": 0.02},
                    },
                },
                "usage": {"input_tokens": 35, "output_tokens": 0},
                "latency_ms": 2.5,
            }

    prm_eng = PrmStepErrorEngine()
    prm_judge = AgentTrajectoryJudge(engine=prm_eng)
    rep_prm = prm_judge.evaluate_trajectory(
        goal="Solve multi-step math task",
        steps=[
            {"action": {"tool": "get_weather", "args": {"city": "Zurich"}}, "observation": "18C"},
            {"action": {"tool": "search_orders", "args": {"order_id": "ORD-1"}}, "observation": "ok"},
            {"action": {"tool": "search_orders", "args": {"order_id": "ORD-1"}}, "observation": "loop"},
            {"action": {"tool": "search_orders", "args": {"order_id": "ORD-1"}}, "observation": "loop"},
        ],
        tool_schemas=tool_schemas,
    )
    assert prm_eng.batch_sizes == [4]
    assert rep_prm.metadata["first_error_step"] == 2
    assert rep_prm.metadata["schema_errors"] == []
    assert [s["valid"] for s in rep_prm.metadata["step_scores"]] == [True, True, False, False]
    assert rep_prm.passed is False


# ---------------------------------------------------------------------------
# 6. CascadedJudge: min_top1_prob/min_margin, Accounting, Multimodal, Thread Safety, Batching
# ---------------------------------------------------------------------------


def test_cascaded_judge_min_routing_accounting_multimodal_and_batching():
    # 4 criteria: three at 0.99, one coin-flip at 0.50 -> average=0.8675, min_top1=0.50, min_margin=0.0!
    class MixedConfidenceEngine(BaseDecisionEngine):
        supports_multimodal = False

        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            weak = bool(isinstance(state, dict) and state.get("weak", False))
            return {
                "model": "tier1-mock",
                "answers": {
                    "c1": {"type": "noul", "noul": 0.99},
                    "c2": {"type": "noul", "noul": 0.99},
                    "c3": {"type": "noul", "noul": 0.99},
                    "c4": {"type": "noul", "noul": 0.50 if weak else 0.95},
                },
                "usage": {"input_tokens": 100, "output_tokens": 0},
                "latency_ms": 5.0,
            }

    t1 = (
        CustomJudge.builder("FourCrit")
        .add_noul("c1", "c1")
        .add_noul("c2", "c2")
        .add_noul("c3", "c3")
        .add_noul("c4", "c4")
        .build(engine=MixedConfidenceEngine())
    )

    def mock_t2(state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "model": "tier2-reasoning",
            "answers": {
                "c1": {"type": "noul", "noul": 0.99},
                "c2": {"type": "noul", "noul": 0.99},
                "c3": {"type": "noul", "noul": 0.99},
                "c4": {"type": "noul", "noul": 0.91},
            },
            "usage": {"input_tokens": 250, "output_tokens": 60},
            "cost_usd": 0.0012,
            "latency_ms": 40.0,
        }

    # Default min_top1_prob catches the 0.50 coin flip -> escalates & accounts Tier-2 tokens separately!
    c_min = CascadedJudge(tier1_judge=t1, tier2_llm_judge_fn=mock_t2, confidence_threshold=0.75)
    assert c_min.routing_metric == "min_top1_prob"
    r_esc = c_min.evaluate({"weak": True})
    assert r_esc.metadata["escalated_to_llm"] is True
    assert r_esc.metadata["routing_score"] == pytest.approx(0.50)
    assert r_esc.input_tokens == 350  # 100 Tier-1 + 250 Tier-2
    assert r_esc.output_tokens == 60
    assert r_esc.cost_usd == pytest.approx(0.0012)
    assert c_min.stats["tier2_input_tokens"] == 250  # NOT 100 (Tier-1 tokens)!
    assert c_min.stats["tier2_output_tokens"] == 60
    assert c_min.stats["total_input_tokens"] == 350

    # min_margin catches 0.50 coin flip (margin=0.0)
    c_margin = CascadedJudge(
        tier1_judge=t1, tier2_llm_judge_fn=mock_t2, confidence_threshold=0.50, routing_metric="min_margin"
    )
    r_m = c_margin.evaluate({"weak": True})
    assert r_m.metadata["escalated_to_llm"] is True
    assert r_m.metadata["routing_score"] == pytest.approx(0.0)

    # Opt-in legacy "mean" does NOT escalate (0.8675 >= 0.75)
    c_mean = CascadedJudge(
        tier1_judge=t1, tier2_llm_judge_fn=mock_t2, confidence_threshold=0.75, routing_metric="mean"
    )
    r_mean = c_mean.evaluate({"weak": True})
    assert r_mean.metadata["escalated_to_llm"] is False

    # Respects tier1.engine.supports_multimodal=True (does NOT force image state to Tier-2 when confident!)
    class MultimodalTier1Engine(MixedConfidenceEngine):
        supports_multimodal = True

    t1_mm = (
        CustomJudge.builder("FourCritMM")
        .add_noul("c1", "c1")
        .add_noul("c2", "c2")
        .add_noul("c3", "c3")
        .add_noul("c4", "c4")
        .build(engine=MultimodalTier1Engine())
    )
    mm_t2_calls = 0

    def counting_t2(state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal mm_t2_calls
        mm_t2_calls += 1
        return mock_t2(state, questions)

    c_mm = CascadedJudge(tier1_judge=t1_mm, tier2_llm_judge_fn=counting_t2, confidence_threshold=0.75)
    r_mm = c_mm.evaluate({"weak": False, "image": "s3://bucket/frame.png"})
    assert mm_t2_calls == 0
    assert r_mm.metadata["escalated_to_llm"] is False

    # Batched Tier-2 escalation in evaluate_batch calls tier2_batch_fn ONCE for all escalated items!
    batch_invocations: List[int] = []

    def batch_t2(states: List[Any], questions: Dict[str, Any]) -> List[Dict[str, Any]]:
        batch_invocations.append(len(states))
        return [mock_t2(st, questions) for st in states]

    c_batch = CascadedJudge(
        tier1_judge=t1,
        tier2_batch_fn=batch_t2,
        confidence_threshold=0.75,
        explain="on_fail",
    )
    reps = c_batch.evaluate_batch([{"weak": False}, {"weak": True}, {"weak": True}, {"weak": False}])
    assert len(reps) == 4
    assert batch_invocations == [2]  # ONE batched call for the 2 uncertain items!
    assert [r.metadata["escalated_to_llm"] for r in reps] == [False, True, True, False]

    # Thread-safety of self.stats under concurrent evaluate() calls
    c_conc = CascadedJudge(tier1_judge=t1, tier2_llm_judge_fn=mock_t2, confidence_threshold=0.75)
    work = [{"weak": (i % 2 == 0)} for i in range(40)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(c_conc.evaluate, item) for item in work]
        out_reps = [f.result() for f in futs]
    assert len(out_reps) == 40
    summ = c_conc.summary()
    assert summ["total_evaluations"] == 40
    assert summ["tier1_resolved_count"] == 20
    assert summ["tier2_escalated_count"] == 20


def test_cascaded_judge_explain_on_fail_hook():
    class FailingTier1Engine(BaseDecisionEngine):
        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            ok = bool(state.get("ok", True))
            return {
                "model": "t1",
                "answers": {"is_ok": {"type": "noul", "noul": 0.96 if ok else 0.08}},
                "usage": {"input_tokens": 30, "output_tokens": 0},
                "latency_ms": 2.0,
            }

    t1 = CustomJudge.builder("PassFail").add_noul("is_ok", "ok?").build(engine=FailingTier1Engine())
    explained = []

    def explainer_fn(state: Any, report: Any) -> Dict[str, Any]:
        explained.append(state)
        return {"rationale": "Failed is_ok check.", "output_tokens": 12, "cost_usd": 0.0001}

    cascade = CascadedJudge(tier1_judge=t1, explain="on_fail", explainer=explainer_fn)
    r_pass = cascade.evaluate({"ok": True})
    assert r_pass.rationale is None
    assert r_pass.output_tokens == 0
    assert len(explained) == 0

    r_fail = cascade.evaluate({"ok": False})
    assert r_fail.rationale == "Failed is_ok check."
    assert r_fail.output_tokens == 12
    assert r_fail.cost_usd == pytest.approx(0.0001)
    assert len(explained) == 1


# ---------------------------------------------------------------------------
# 7. BatchEvaluator & BenchmarkRunner: Accounting, Wall-Clock, Streaming, Honest Baselines
# ---------------------------------------------------------------------------


def test_batch_evaluator_accounting_wall_clock_and_streaming_jsonl(tmp_path: Path):
    class CostlyFastEngine(BaseDecisionEngine):
        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "model": "mock-costly",
                "answers": {"ok": {"type": "noul", "noul": 0.92}},
                "usage": {"input_tokens": 50, "output_tokens": 10},
                "cost_usd": 0.001,
                "latency_ms": 500.0,  # Reported item latency is 500ms, actual runtime is <1ms
            }

    judge = CustomJudge.builder("Costly").add_noul("ok", "ok?").build(engine=CostlyFastEngine())
    evaluator = BatchEvaluator(judge=judge, estimated_llm_cost_per_eval=0.005)

    # Create a JSONL file and stream-evaluate in small chunks
    in_jsonl = tmp_path / "stream.jsonl"
    out_jsonl = tmp_path / "stream_out.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps({"text": f"row-{i}"}) for i in range(6)) + "\n",
        encoding="utf-8",
    )

    rep = evaluator.evaluate_jsonl(in_jsonl, output_path=out_jsonl, batch_size=2)
    assert isinstance(rep, BatchEvaluationReport)
    assert isinstance(rep, DetailedBatchEvaluationReport)
    assert len(rep.reports) == 6
    assert rep.total_input_tokens == 300
    assert rep.total_output_tokens == 60
    assert rep.total_cost_usd == pytest.approx(0.006)
    assert rep.estimated_llm_cost_saved_usd == pytest.approx(6 * 0.005 - 0.006)
    # True wall-clock elapsed time is separated from summed item latency (3000ms)!
    assert rep.sum_item_latency_ms == pytest.approx(3000.0)
    assert rep.wall_clock_ms < 1000.0
    assert rep.total_latency_ms == rep.wall_clock_ms
    d = rep.to_dict()
    assert d["wall_clock_ms"] == rep.wall_clock_ms
    assert d["sum_item_latency_ms"] == pytest.approx(3000.0)
    assert len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()) == 6

    # Lazy iterator streams reports one by one
    streamed = list(evaluator.iter_evaluate_jsonl(in_jsonl, batch_size=2))
    assert len(streamed) == 6
    assert len(list(iter_jsonl(in_jsonl))) == 6

    # Ragas schema adaptation + invalid JSON error line reporting on streaming JSONL
    ragas_jsonl = tmp_path / "ragas.jsonl"
    ragas_jsonl.write_text(
        '{"question": "What is water?", "contexts": ["Water is H2O."], "output": "Water is H2O."}\n',
        encoding="utf-8",
    )
    faith_eval = BatchEvaluator(judge=FaithfulnessJudge(backend="emulator"))
    ragas_rep = faith_eval.evaluate_jsonl(ragas_jsonl)
    assert len(ragas_rep.reports) == 1
    assert ragas_rep.reports[0].get_bool("is_faithful") is True
    assert ragas_rep.total_output_tokens == 0
    assert ragas_rep.total_cost_usd == 0.0

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"ok": true}\nNOT_JSON\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON at line 2"):
        faith_eval.evaluate_jsonl(bad_jsonl)


def test_benchmark_runner_accounting_simulate_flag_and_realistic_baselines():
    class MeteredEngine(BaseDecisionEngine):
        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            return {
                "model": "metered-tier2",
                "answers": {"ok": {"type": "noul", "noul": 0.90}},
                "usage": {"input_tokens": 100, "output_tokens": 5},
                "cost_usd": 0.0002,
                "latency_ms": 12.0,
            }

    judge = CustomJudge.builder("Metered").add_noul("ok", "ok?").build(engine=MeteredEngine())
    runner = BenchmarkRunner(judge=judge)
    samples = [f"sample-{i}" for i in range(5)]

    # 1. simulate_llm_if_missing=False MUST raise clear RuntimeError instead of silently simulating!
    with pytest.raises(RuntimeError, match="simulate_llm_if_missing=False"):
        runner.run(samples, simulate_llm_if_missing=False)

    # 2. Realistic default reference baseline (Flash-Lite / 8B) + real cost/token accumulation
    comp = runner.run(samples, simulate_llm_if_missing=True)
    assert comp.laya_cost_usd == pytest.approx(0.001)
    assert comp.laya_output_tokens == 25
    assert "100% ($0.00" not in comp.cost_reduction_factor  # Honest cost reduction, not hardcoded 100%!
    assert comp.llm_baseline_simulated is True
    assert "Reference estimate" in comp.llm_baseline_label
    # Realistic Flash-Lite baseline is far below the old $0.03/eval ($0.15 for 5 evals) GPT-4o strawman!
    assert comp.llm_cost_usd < 0.01
    assert "flash_lite_8b_judge" in comp.reference_baselines
    assert "frontier_structured_judge" in comp.reference_baselines
    assert comp.reference_baselines["flash_lite_8b_judge"]["is_reference_estimate"] is True
    assert comp.reference_baselines["frontier_structured_judge"]["is_reference_estimate"] is True

    # 3. Live llm_judge_fn with simulate_llm_if_missing=False works cleanly
    live_runner = BenchmarkRunner(
        judge=judge,
        llm_judge_fn=lambda s: {"output_tokens": 80, "cost_usd": 0.002},
    )
    comp_live = live_runner.run(samples, simulate_llm_if_missing=False)
    assert comp_live.llm_baseline_simulated is False
    assert comp_live.llm_baseline_label == "measured"
    assert comp_live.llm_cost_usd == pytest.approx(0.01)
    assert comp_live.laya_cost_usd == pytest.approx(0.001)
    assert comp_live.cost_reduction_factor.startswith("90.0%")
