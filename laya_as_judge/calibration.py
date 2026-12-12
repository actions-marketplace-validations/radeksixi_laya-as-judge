"""Calibration metrics (Top-1 ECE, Brier, NLL, AURC), post-hoc Temperature Scaling, Human Alignment/PPI++, and Total Price modeling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, overload

import numpy as np

from .engine.base import QTYPES, QTYPE_NAMES, confidence_from_probs
from .judges.base import BaseJudge
from .types import (
    ChoiceResult,
    DecisionType,
    EvaluationReport,
    JudgementResult,
    NoulResult,
    ScoreResult,
)


def top1_ece(
    top1_probs: Union[Sequence[float], np.ndarray],
    correct: Union[Sequence[bool], Sequence[int], Sequence[float], np.ndarray],
    n_bins: int = 15,
) -> float:
    """Compute Top-1 Expected Calibration Error (ECE), where lower is better.

    Matches the 15-bin Top-1 ECE protocol used in Gemini Decision 1 and JevBench:
        ECE = sum_{b=1}^B (|I_b| / N) * |mean_{i in I_b}(p_max_i) - mean_{i in I_b}(correct_i)|

    Args:
        top1_probs: Array of predicted Top-1 probabilities (max_k p_k) in [0, 1].
        correct: Binary array (1/True if Top-1 prediction equals gold label, else 0/False).
        n_bins: Number of equal-width probability bins in [0, 1] (default: 15).

    Returns:
        Top-1 ECE in [0.0, 1.0]. Returns 0.0 if input is empty.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    conf = np.asarray(top1_probs, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if conf.shape != corr.shape:
        raise ValueError(f"Shape mismatch: top1_probs {conf.shape} vs correct {corr.shape}")
    if len(conf) == 0:
        return 0.0

    conf = np.clip(conf, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (conf >= lo if idx == 0 else conf > lo) & (conf <= hi)
        if np.any(sel):
            ece += float(np.mean(sel)) * abs(float(np.mean(conf[sel])) - float(np.mean(corr[sel])))
    return float(ece)


def brier_score(
    probs_list: Sequence[Union[Sequence[float], np.ndarray]],
    gold_indices: Sequence[int],
) -> float:
    """Compute multi-class Brier score across fixed- or variable-cardinality distributions.

    For each item n with distribution p_n over K_n options and gold index y_n:
        BS_n = sum_{k=0}^{K_n - 1} (p_{n,k} - 1[k == y_n])^2
    """
    if len(probs_list) != len(gold_indices):
        raise ValueError("probs_list and gold_indices must have equal length")
    if not probs_list:
        return 0.0

    total = 0.0
    for probs, y in zip(probs_list, gold_indices):
        p = np.asarray(probs, dtype=np.float64)
        target = np.zeros_like(p)
        if 0 <= int(y) < len(p):
            target[int(y)] = 1.0
        total += float(np.sum((p - target) ** 2))
    return total / len(probs_list)


def negative_log_likelihood(
    probs_list: Sequence[Union[Sequence[float], np.ndarray]],
    gold_indices: Sequence[int],
    eps: float = 1e-12,
) -> float:
    """Compute mean Negative Log-Likelihood (cross-entropy / log-loss) over distributions."""
    if len(probs_list) != len(gold_indices):
        raise ValueError("probs_list and gold_indices must have equal length")
    if not probs_list:
        return 0.0

    total = 0.0
    for probs, y in zip(probs_list, gold_indices):
        p = np.asarray(probs, dtype=np.float64)
        p = p / max(eps, float(np.sum(p)))
        p_gold = float(p[int(y)]) if 0 <= int(y) < len(p) else eps
        total -= float(np.log(max(eps, min(1.0, p_gold))))
    return total / len(probs_list)


def aurc(
    confidences: Union[Sequence[float], np.ndarray],
    correct: Union[Sequence[bool], Sequence[int], Sequence[float], np.ndarray],
) -> float:
    """Area Under the Risk-Coverage Curve (AURC, lower is better).

    Measures selective prediction quality for CascadedJudge escalation thresholds.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    # Break ties deterministically via stable sort on negative confidence
    order = np.argsort(-conf, kind="mergesort")
    errors = 1.0 - corr[order]
    cum_risk = np.cumsum(errors) / np.arange(1, len(errors) + 1, dtype=np.float64)
    return float(np.mean(cum_risk))


def selective_accuracy_at_coverage(
    confidences: Union[Sequence[float], np.ndarray],
    correct: Union[Sequence[bool], Sequence[int], Sequence[float], np.ndarray],
    coverage: float = 0.80,
) -> float:
    """Compute accuracy on the top `coverage` fraction of most-confident predictions."""
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    keep = max(1, int(round(len(conf) * coverage)))
    order = np.argsort(-conf, kind="mergesort")[:keep]
    return float(np.mean(corr[order]))


def accuracy_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute exact Top-1 accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0
    matches = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return float(matches / len(y_true))


def macro_f1_score(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
) -> float:
    """Compute unweighted Macro-F1 across classes (used e.g. by Amazon ESCI)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        return 0.0

    classes = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred), key=str)
    if not classes:
        return 0.0

    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def bucket_key_for_question(decision_type: Union[str, DecisionType], num_options: int) -> str:
    """Return cardinality calibration bucket matching Laya's temperature_by_options."""
    dtype_str = decision_type.value if isinstance(decision_type, DecisionType) else str(decision_type)
    size = "2" if num_options <= 2 else "3-5" if num_options <= 5 else "6-10" if num_options <= 10 else "11+"
    return f"{dtype_str}:{size}"


def rescale_probabilities(probs: Union[Sequence[float], np.ndarray], temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling p'_i = softmax(log(p_i) / T) in probability space."""
    p = np.asarray(probs, dtype=np.float64)
    if len(p) <= 1 or abs(temperature - 1.0) < 1e-6:
        s = float(np.sum(p))
        return (p / s) if s > 0 else np.ones_like(p) / max(1, len(p))
    t_safe = max(0.05, min(20.0, float(temperature)))
    log_p = np.log(np.clip(p, 1e-12, 1.0)) / t_safe
    log_p -= np.max(log_p)
    scaled = np.exp(log_p)
    return scaled / np.sum(scaled)


def _fit_single_temperature(
    probs_list: Sequence[np.ndarray],
    gold_indices: Sequence[int],
    temp_min: float = 0.25,
    temp_max: float = 5.0,
    l2_prior_strength: float = 1.5,
) -> float:
    """Fit scalar temperature T minimizing regularized NLL via golden-section search on log(T).

    Includes empirical Bayes L2 shrinkage `(l2_prior_strength / N) * (log T)^2` toward
    the neutral prior T = 1.0 (`log T = 0`), preventing small-sample overfitting while
    vanishing asymptotically as validation size N grows.
    """
    if not probs_list:
        return 1.0
    log_ps = [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)) for p in probs_list]
    ys = [int(y) for y in gold_indices]
    n_items = float(len(log_ps))
    reg_weight = float(max(0.0, l2_prior_strength)) / n_items

    def nll_at_log_t(log_t: float) -> float:
        inv_t = float(np.exp(-log_t))
        loss = 0.0
        for lp, y in zip(log_ps, ys):
            z = lp * inv_t
            z_max = float(np.max(z))
            lse = z_max + float(np.log(np.sum(np.exp(z - z_max))))
            loss += lse - float(z[y])
        return (loss / n_items) + reg_weight * (log_t * log_t)

    a = float(np.log(temp_min))
    b = float(np.log(temp_max))
    # Coarse grid bracket first to guard against boundary artifacts, then golden-section to 1e-5
    grid = np.linspace(a, b, 41)
    vals = [nll_at_log_t(float(x)) for x in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll_at_log_t(c), nll_at_log_t(d)
    for _ in range(40):
        if abs(hi - lo) < 1e-5:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = nll_at_log_t(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = nll_at_log_t(d)

    opt_t = float(np.exp((lo + hi) / 2.0))
    return float(np.clip(opt_t, temp_min, temp_max))


class TemperatureScaler:
    """Post-hoc temperature calibrator reducing Top-1 ECE and NLL without weight updates.

    Fits a global scalar temperature T and optional per-bucket temperatures
    (e.g. 'noul:2', 'choice:3-5', 'score:3-5') on a held-out validation split,
    with empirical Bayes shrinkage toward T=1.0 for small validation sets.
    """

    def __init__(
        self,
        global_temperature: float = 1.0,
        bucket_temperatures: Optional[Dict[str, float]] = None,
        min_bucket_samples: int = 25,
        l2_prior_strength: float = 1.5,
    ):
        self.global_temperature = float(global_temperature)
        self.bucket_temperatures: Dict[str, float] = dict(bucket_temperatures or {})
        self.min_bucket_samples = int(min_bucket_samples)
        self.l2_prior_strength = float(l2_prior_strength)

    def fit(
        self,
        probs_list: Sequence[Union[Sequence[float], np.ndarray]],
        gold_indices: Sequence[int],
        buckets: Optional[Sequence[str]] = None,
    ) -> TemperatureScaler:
        """Fit global and optional bucket-specific temperatures minimizing regularized NLL."""
        if len(probs_list) != len(gold_indices):
            raise ValueError("probs_list and gold_indices must have the same length")
        arrays = [np.asarray(p, dtype=np.float64) for p in probs_list]
        if len(arrays) < 5:
            self.global_temperature = 1.0
            self.bucket_temperatures = {}
            return self

        self.global_temperature = _fit_single_temperature(
            arrays, gold_indices, l2_prior_strength=self.l2_prior_strength
        )
        self.bucket_temperatures = {}

        if buckets is not None:
            if len(buckets) != len(arrays):
                raise ValueError("buckets must match probs_list length")
            grouped_p: Dict[str, List[np.ndarray]] = {}
            grouped_y: Dict[str, List[int]] = {}
            for p, y, b in zip(arrays, gold_indices, buckets):
                grouped_p.setdefault(b, []).append(p)
                grouped_y.setdefault(b, []).append(int(y))
            for b, plist in grouped_p.items():
                if len(plist) >= self.min_bucket_samples:
                    self.bucket_temperatures[b] = _fit_single_temperature(
                        plist, grouped_y[b], l2_prior_strength=self.l2_prior_strength
                    )

        return self

    def temperature_for(self, decision_type: Union[str, DecisionType], num_options: int) -> float:
        bkey = bucket_key_for_question(decision_type, num_options)
        return self.bucket_temperatures.get(bkey, self.global_temperature)

    @overload
    def calibrate_probs(
        self,
        probs: Mapping[str, float],
        n_options: Optional[int] = None,
        *,
        decision_type: Optional[Union[str, DecisionType]] = None,
        tier_tag: Optional[str] = None,
    ) -> Dict[str, float]: ...

    @overload
    def calibrate_probs(
        self,
        probs: Union[Sequence[float], np.ndarray],
        n_options: Optional[int] = None,
        *,
        decision_type: Optional[Union[str, DecisionType]] = None,
        tier_tag: Optional[str] = None,
    ) -> np.ndarray: ...

    def calibrate_probs(
        self,
        probs: Union[Mapping[str, float], Sequence[float], np.ndarray],
        n_options: Optional[int] = None,
        *,
        decision_type: Optional[Union[str, DecisionType]] = None,
        tier_tag: Optional[str] = None,
    ) -> Union[Dict[str, float], np.ndarray]:
        """Apply post-hoc temperature scaling to a label->prob mapping or simplex vector.

        Delegates to :func:`rescale_probabilities` with :meth:`temperature_for`, providing
        the same convenient ``calibrate_probs(...)`` ergonomics as :class:`MetaCalibrator`.
        Accepts either ``Dict[str, float]`` (returning ``Dict[str, float]``) or a 1D
        sequence / NumPy array (returning ``np.ndarray``).
        """
        del tier_tag  # Accepted for API parity with MetaCalibrator.calibrate_probs
        if isinstance(probs, Mapping):
            if not probs:
                return {}
            labels = list(probs.keys())
            raw_arr = np.array([float(probs[k]) for k in labels], dtype=np.float64)
            eff_n = int(n_options) if (n_options is not None and int(n_options) > 0) else len(labels)
            if decision_type is None and eff_n == 2 and {str(k).lower() for k in labels} == {"true", "false"}:
                eff_dtype: Union[str, DecisionType] = DecisionType.NOUL
            else:
                eff_dtype = decision_type if decision_type is not None else DecisionType.CHOICE
            temp = self.temperature_for(eff_dtype, eff_n)
            scaled = rescale_probabilities(raw_arr, temp)
            return {k: float(v) for k, v in zip(labels, scaled)}

        raw_arr = np.asarray(probs, dtype=np.float64)
        eff_n = int(n_options) if (n_options is not None and int(n_options) > 0) else int(len(raw_arr))
        eff_dtype = decision_type if decision_type is not None else DecisionType.CHOICE
        temp = self.temperature_for(eff_dtype, eff_n)
        return rescale_probabilities(raw_arr, temp)

    def calibrate_judgement(self, j: JudgementResult) -> JudgementResult:
        """Return a temperature-calibrated copy of a JudgementResult."""
        if isinstance(j, ChoiceResult) and j.probabilities:
            labels = list(j.probabilities.keys())
            raw_p = np.array([j.probabilities[k] for k in labels], dtype=np.float64)
            t = self.temperature_for(DecisionType.CHOICE, len(labels))
            cal_p = rescale_probabilities(raw_p, t)
            conf = round(confidence_from_probs(cal_p, len(labels)), 4)
            top1 = round(float(np.max(cal_p)), 4)
            best_lbl = labels[int(np.argmax(cal_p))]
            return ChoiceResult(
                name=j.name,
                decision_type=DecisionType.CHOICE,
                confidence=conf,
                top1_probability=top1,
                choice=best_lbl,
                probabilities={lbl: round(float(p), 4) for lbl, p in zip(labels, cal_p)},
                action_probability=j.action_probability,
                raw_answer=j.raw_answer,
            )

        if isinstance(j, ScoreResult) and j.level_probabilities:
            keys = sorted(j.level_probabilities.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
            raw_p = np.array([j.level_probabilities[k] for k in keys], dtype=np.float64)
            t = self.temperature_for(DecisionType.SCORE, len(keys))
            cal_p = rescale_probabilities(raw_p, t)
            conf = round(confidence_from_probs(cal_p, len(keys)), 4)
            top1 = round(float(np.max(cal_p)), 4)
            exp_score = round(float(np.sum(np.arange(len(keys)) * cal_p)), 4)
            return ScoreResult(
                name=j.name,
                decision_type=DecisionType.SCORE,
                confidence=conf,
                top1_probability=top1,
                score=exp_score,
                legend=j.legend,
                level_probabilities={k: round(float(p), 4) for k, p in zip(keys, cal_p)},
                action_probability=j.action_probability,
                raw_answer=j.raw_answer,
            )

        if isinstance(j, NoulResult):
            raw_p = np.array([1.0 - j.prob_true, j.prob_true], dtype=np.float64)
            t = self.temperature_for(DecisionType.NOUL, 2)
            cal_p = rescale_probabilities(raw_p, t)
            p_true = round(float(cal_p[1]), 4)
            conf = round(confidence_from_probs(cal_p, 2), 4)
            top1 = round(float(max(p_true, 1.0 - p_true)), 4)
            return NoulResult(
                name=j.name,
                decision_type=DecisionType.NOUL,
                confidence=conf,
                top1_probability=top1,
                holds=(p_true >= j.threshold),
                prob_true=p_true,
                threshold=j.threshold,
                action_probability=j.action_probability,
                raw_answer=j.raw_answer,
            )

        return j

    def calibrate_report(self, report: EvaluationReport) -> EvaluationReport:
        """Apply temperature scaling to all judgements in an EvaluationReport."""
        new_judgements = {qid: self.calibrate_judgement(j) for qid, j in report.judgements.items()}
        meta = dict(report.metadata)
        meta["temperature_calibrated"] = True
        meta["global_temperature"] = round(self.global_temperature, 4)
        calibrated = EvaluationReport(
            state=report.state,
            judgements=new_judgements,
            latency_ms=report.latency_ms,
            input_tokens=report.input_tokens,
            output_tokens=report.output_tokens,
            model=report.model,
            backend=report.backend,
            cost_usd=report.cost_usd,
            metadata=meta,
            pass_policy=report.pass_policy,
            rationale=report.rationale,
            evidence_spans=list(report.evidence_spans),
        )
        calibrated.failing_criteria = calibrated.compute_failing_criteria()
        return calibrated

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "type": "TemperatureScaler",
            "global_temperature": round(self.global_temperature, 6),
            "bucket_temperatures": {k: round(float(v), 6) for k, v in self.bucket_temperatures.items()},
            "min_bucket_samples": self.min_bucket_samples,
            "l2_prior_strength": round(self.l2_prior_strength, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemperatureScaler:
        """Deserialize a TemperatureScaler from a JSON-compatible dictionary."""
        return cls(
            global_temperature=float(data.get("global_temperature", 1.0)),
            bucket_temperatures={
                str(k): float(v) for k, v in (data.get("bucket_temperatures") or {}).items()
            },
            min_bucket_samples=int(data.get("min_bucket_samples", 25)),
            l2_prior_strength=float(data.get("l2_prior_strength", 1.5)),
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Persist TemperatureScaler state to a JSON file."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> TemperatureScaler:
        """Load a TemperatureScaler from a JSON file created by `save()`."""
        target = Path(path).expanduser()
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected JSON object in TemperatureScaler file: {target}")
        return cls.from_dict(data)


class CalibratedJudge(BaseJudge):
    """Wraps any BaseJudge with a fitted post-hoc TemperatureScaler."""

    def __init__(self, base_judge: BaseJudge, scaler: TemperatureScaler):
        self.base_judge = base_judge
        self.scaler = scaler
        super().__init__(engine=base_judge.engine)

    @property
    def questions(self) -> Dict[str, Dict[str, Any]]:
        return self.base_judge.questions

    def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        metadata: Optional[Dict[str, Any]] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        rep = self.base_judge.evaluate(state, metadata=metadata, **predict_kwargs)
        return self.scaler.calibrate_report(rep)

    def evaluate_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        **predict_kwargs: Any,
    ) -> List[EvaluationReport]:
        reps = self.base_judge.evaluate_batch(states, metadatas=metadatas, **predict_kwargs)
        return [self.scaler.calibrate_report(r) for r in reps]


@dataclass(frozen=True)
class PricingProfile:
    """Token-based pricing model for computing realistic `Total price` across eval suites.

    Reflects both zero-output-token Decision APIs (Laya local, Gemini Decision 1,
    TypeSafe Jev 1.14, GPT-6 Luna) and generative LLM-as-a-Judge baselines.
    """

    name: str
    input_usd_per_1m_tokens: float
    output_usd_per_1m_tokens: float = 0.0
    assumed_output_tokens_per_eval: int = 0

    def compute_cost(
        self,
        input_tokens: int,
        output_tokens: Optional[int] = None,
        eval_count: int = 1,
    ) -> float:
        out_toks = (
            output_tokens
            if output_tokens is not None
            else (self.assumed_output_tokens_per_eval * max(0, eval_count))
        )
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_usd_per_1m_tokens
        out_cost = (max(0, out_toks) / 1_000_000.0) * self.output_usd_per_1m_tokens
        return float(in_cost + out_cost)


PRICING_PROFILES: Dict[str, PricingProfile] = {
    "laya_local": PricingProfile(
        name="Laya Local (MLX / CUDA / CPU)",
        input_usd_per_1m_tokens=0.0,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "typesafe_jev": PricingProfile(
        name="TypeSafe Jev (Decision API)",
        input_usd_per_1m_tokens=0.042,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "typesafe_jev_1_14": PricingProfile(
        name="TypeSafe Jev 1.14",
        input_usd_per_1m_tokens=0.042,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "ms_decision_1_1": PricingProfile(
        name="Microsoft Decision 1.1",
        input_usd_per_1m_tokens=0.042,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "cloudflare_clef_flash": PricingProfile(
        name="Cloudflare Clef-Flash",
        input_usd_per_1m_tokens=0.09,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "gemini_decision_1": PricingProfile(
        name="Gemini Decision 1",
        input_usd_per_1m_tokens=0.10,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "openai_gpt6_luna": PricingProfile(
        name="OpenAI GPT-6 Luna (Decisions)",
        input_usd_per_1m_tokens=0.10,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "openai_gpt6_luna_cached": PricingProfile(
        name="OpenAI GPT-6 Luna (Cached Prefix)",
        input_usd_per_1m_tokens=0.01,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "gpt_6_luna_decisions": PricingProfile(
        name="GPT-6 Luna (OpenAI Decisions)",
        input_usd_per_1m_tokens=0.10,
        output_usd_per_1m_tokens=0.0,
        assumed_output_tokens_per_eval=0,
    ),
    "gemini_3_5_flash_lite": PricingProfile(
        name="Gemini 3.5 Flash-Lite",
        input_usd_per_1m_tokens=0.30,
        output_usd_per_1m_tokens=2.50,
        assumed_output_tokens_per_eval=75,
    ),
    "gemini_3_8_flash": PricingProfile(
        name="Gemini 3.8 Flash",
        input_usd_per_1m_tokens=0.75,
        output_usd_per_1m_tokens=3.75,
        assumed_output_tokens_per_eval=90,
    ),
    "frontier_llm_judge": PricingProfile(
        name="Frontier Autoregressive LLM Judge",
        input_usd_per_1m_tokens=2.50,
        output_usd_per_1m_tokens=10.00,
        assumed_output_tokens_per_eval=240,
    ),
}


def estimate_suite_prices(
    total_input_tokens: int,
    eval_count: int,
    cascade_escalation_rate: float = 0.20,
    tier2_profile_key: str = "gemini_decision_1",
) -> Dict[str, float]:
    """Compare `Total price` (USD) for a given workload across all reference profiles + Cascade."""
    prices: Dict[str, float] = {}
    for key, prof in PRICING_PROFILES.items():
        prices[key] = round(prof.compute_cost(total_input_tokens, eval_count=eval_count), 6)

    t2 = PRICING_PROFILES[tier2_profile_key]
    esc = float(np.clip(cascade_escalation_rate, 0.0, 1.0))
    escalated_tokens = int(round(total_input_tokens * esc))
    escalated_evals = int(round(eval_count * esc))
    prices[f"cascade_laya_to_{tier2_profile_key}"] = round(
        t2.compute_cost(escalated_tokens, eval_count=escalated_evals), 6
    )
    return prices


# ---------------------------------------------------------------------------
# Argmax-Preserving MetaCalibrator (Logistic + PAVA Isotonic) & F1 Optimizer
# ---------------------------------------------------------------------------


def reconstruct_top1_calibrated_probs(
    probs: Union[Sequence[float], np.ndarray],
    calibrated_top1: float,
    eps: float = 1e-5,
) -> np.ndarray:
    """Adjust Top-1 probability to `calibrated_top1` while strictly preserving `argmax(probs)` and runner-up ratios.

    Uses proportional renormalization of non-argmax mass (and water-filling capped proportional
    renormalization when aggressive down-calibration would otherwise cause a runner-up to exceed
    `calibrated_top1 - eps`), avoiding uniform `1/(K-1)` flattening of smaller runner-up classes
    while guaranteeing 100% invariant Top-1 accuracy and Macro-F1 across `[1/K + eps, 1 - eps]`.
    """
    p = np.asarray(probs, dtype=np.float64)
    k = len(p)
    if k <= 1:
        return np.ones_like(p, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / float(np.sum(p))
    top_idx = int(np.argmax(p))

    rem_mask = np.ones(k, dtype=bool)
    rem_mask[top_idx] = False
    rem_raw = p[rem_mask].copy()

    min_argmax_safe = (1.0 + float(k - 1) * eps) / float(k) + 1e-9
    q = float(np.clip(calibrated_top1, min_argmax_safe, 1.0 - eps))

    target_rem = 1.0 - q
    cap = max(0.0, q - eps)
    rem_out = np.zeros(k - 1, dtype=np.float64)

    if k == 2:
        rem_out[0] = target_rem
    else:
        active = np.ones(k - 1, dtype=bool)
        remaining_mass = target_rem
        for _ in range(k - 1):
            if not np.any(active) or remaining_mass <= 1e-15:
                break
            weights = rem_raw[active]
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-15:
                alloc = np.full(int(np.sum(active)), remaining_mass / float(np.sum(active)), dtype=np.float64)
            else:
                alloc = remaining_mass * (weights / w_sum)

            over = alloc > cap + 1e-15
            if not np.any(over):
                rem_out[active] = alloc
                remaining_mass = 0.0
                break

            active_indices = np.flatnonzero(active)
            over_indices = active_indices[over]
            rem_out[over_indices] = cap
            active[over_indices] = False
            remaining_mass = max(0.0, remaining_mass - cap * len(over_indices))

        if remaining_mass > 1e-15 and np.any(active):
            rem_out[active] += remaining_mass / float(np.sum(active))

    out = np.empty(k, dtype=np.float64)
    out[top_idx] = q
    out[rem_mask] = rem_out
    total = float(np.sum(out))
    return out / total if total > 0.0 else np.ones(k, dtype=np.float64) / float(k)


def _normalize_tier_tag(tier_tag: Optional[str]) -> str:
    tag = str(tier_tag).strip().lower() if tier_tag is not None else "default"
    return tag or "default"


def _top1_meta_features(
    probs: np.ndarray,
    tier_tag: str = "default",
    tier_vocab: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Extract invariant Top-1 uncertainty features `[1, logit(p1), p1-p2, norm_ent, 1/K, ...tier_features]`.

    When `tier_vocab` is provided, appends dynamic `[1[tag == t], logit(p1) * 1[tag == t]]`
    features for every arbitrary tier tag `t` in `tier_vocab`, supporting arbitrary multi-tier
    or multi-model stacks (not limited to hardcoded vega/gemini tags).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p = p / float(np.sum(p))
    k = max(2, len(p))
    sorted_p = np.sort(p)[::-1]
    p1 = float(np.clip(sorted_p[0], 1e-5, 1.0 - 1e-5))
    p2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    logit_p1 = float(np.log(p1 / (1.0 - p1)))
    margin = p1 - p2
    ent_conf = confidence_from_probs(p, k)
    inv_k = 1.0 / float(k)

    base = [1.0, logit_p1, margin, ent_conf, inv_k]
    tl = _normalize_tier_tag(tier_tag)
    if tier_vocab is not None:
        for vocab_tag in tier_vocab:
            ind = 1.0 if tl == vocab_tag else 0.0
            base.append(ind)
            base.append(logit_p1 * ind)
        return np.array(base, dtype=np.float64)

    # Legacy fallback when called directly without tier_vocab
    is_vega = 1.0 if "vega" in tl else 0.0
    is_gemini = 1.0 if ("gemini" in tl or "tier2" in tl) else 0.0
    base.extend([is_vega, is_gemini, logit_p1 * is_gemini])
    return np.array(base, dtype=np.float64)


def _fit_pava_isotonic(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact linear-time weighted Pool Adjacent Violators Algorithm (PAVA) with tie-pooling in pure NumPy."""
    # Round to 1e-5 first so tied / near-tied probabilities are pooled into a single weighted point
    xr = np.round(np.asarray(x, dtype=np.float64), 5)
    yr = np.asarray(y, dtype=np.float64)
    uniq_x, inv = np.unique(xr, return_inverse=True)
    sum_y = np.bincount(inv, weights=yr)
    counts = np.bincount(inv).astype(np.float64)

    # Stack of blocks: [sum_y, weight, sum_wx]
    blocks: List[List[float]] = []
    for xi, syi, wi in zip(uniq_x, sum_y, counts):
        blocks.append([float(syi), float(wi), float(wi * xi)])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean >= curr_mean:
                b_last = blocks.pop()
                blocks[-1][0] += b_last[0]
                blocks[-1][1] += b_last[1]
                blocks[-1][2] += b_last[2]
            else:
                break

    knots_x: List[float] = []
    knots_y: List[float] = []
    for sy, cnt, swx in blocks:
        val = float(np.clip(sy / cnt, 0.01, 0.995))
        knots_x.append(swx / cnt)
        knots_y.append(val)
    return np.array(knots_x, dtype=np.float64), np.array(knots_y, dtype=np.float64)


class MetaCalibrator:
    """Smooth multi-feature Platt/Logistic meta-calibrator minimizing Top-1 ECE.

    Uses an unpenalized intercept (`sum(pred) == sum(y)` exact global calibration),
    L2 shrinkage toward identity Platt scaling `w0 = [0, 1, 0, ...]`, arbitrary tier-tag
    intercept/slope indicators, and Armijo backtracking line-search Newton optimization
    for guaranteed monotonic convergence.
    Guarantees 0.0000 change to Top-1 accuracy and Macro-F1 while preserving runner-up
    probability ratios via `reconstruct_top1_calibrated_probs`.
    """

    def __init__(
        self,
        l2_reg: float = 3.0,
        use_isotonic: bool = False,
        isotonic_min_samples: int = 1200,
        max_tier_tags: int = 64,
    ):
        self.l2_reg = float(l2_reg)
        self.use_isotonic = bool(use_isotonic)
        self.isotonic_min_samples = int(isotonic_min_samples)
        self.max_tier_tags = max(1, int(max_tier_tags))
        self.tier_vocab: List[str] = []
        # Default identity weights: w = [0, 1, 0, 0, 0] maps sigmoid(1 * logit_p1) -> p1
        self.weights = np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._iso_x: Optional[np.ndarray] = None
        self._iso_y: Optional[np.ndarray] = None
        self._iso_blend: float = 0.0

    def fit(
        self,
        probs_list: Sequence[Union[Sequence[float], np.ndarray]],
        gold_indices: Sequence[int],
        tier_tags: Optional[Sequence[str]] = None,
    ) -> MetaCalibrator:
        """Fit damped-Newton L2-regularized logistic calibration with exact mean preservation."""
        n = len(probs_list)
        if n != len(gold_indices):
            raise ValueError("probs_list and gold_indices must have equal length")
        if n < 10:
            return self

        tags = [_normalize_tier_tag(t) for t in tier_tags] if tier_tags is not None else ["default"] * n
        tag_counts: Dict[str, int] = {}
        for t in tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1
        if len(tag_counts) >= 2:
            # Sort by frequency desc, then name asc for deterministic feature ordering
            ordered_tags = sorted(tag_counts.keys(), key=lambda t: (-tag_counts[t], t))
            self.tier_vocab = ordered_tags[: self.max_tier_tags]
        else:
            self.tier_vocab = []

        X = np.vstack(
            [
                _top1_meta_features(np.asarray(p, dtype=np.float64), t, tier_vocab=self.tier_vocab)
                for p, t in zip(probs_list, tags)
            ]
        )
        y = np.array(
            [1.0 if int(np.argmax(p)) == int(g) else 0.0 for p, g in zip(probs_list, gold_indices)],
            dtype=np.float64,
        )

        # Prior vector w0 = [0, 1, 0, ...] so small samples shrink smoothly toward raw p1
        w0 = np.zeros(X.shape[1], dtype=np.float64)
        w0[1] = 1.0
        w = w0.copy()
        reg_diag = np.full(X.shape[1], self.l2_reg, dtype=np.float64)
        reg_diag[0] = 1e-6  # unpenalized intercept guarantees mean(pred) == mean(y)
        reg_diag[1] = min(1.0, self.l2_reg * 0.4)  # gentle prior on Platt logit_p1 slope

        def _loss(wv: np.ndarray) -> float:
            zv = np.clip(X @ wv, -20.0, 20.0)
            nll = float(np.sum(np.logaddexp(0.0, zv) - y * zv))
            pen = 0.5 * float(np.sum(reg_diag * ((wv - w0) ** 2)))
            return nll + pen

        cur_loss = _loss(w)
        for _ in range(30):
            z = np.clip(X @ w, -20.0, 20.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            grad = X.T @ (pred - y) + reg_diag * (w - w0)
            s = np.clip(pred * (1.0 - pred), 1e-5, 0.25)
            H = (X.T * s) @ X + np.diag(reg_diag)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break

            slope = float(np.dot(grad, step))
            if slope <= 1e-12:
                break

            alpha = 1.0
            accepted = False
            while alpha >= 1e-4:
                w_try = w - alpha * step
                next_loss = _loss(w_try)
                if next_loss <= cur_loss - 1e-4 * alpha * slope:
                    w = w_try
                    cur_loss = next_loss
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted or float(np.max(np.abs(alpha * step))) < 1e-7:
                break

        self.weights = w
        if self.use_isotonic and n >= self.isotonic_min_samples:
            z_cal = np.clip(X @ self.weights, -20.0, 20.0)
            p_log = 1.0 / (1.0 + np.exp(-z_cal))
            self._iso_x, self._iso_y = _fit_pava_isotonic(p_log, y)
            self._iso_blend = float(min(0.25, n / 4000.0))
        else:
            self._iso_x, self._iso_y, self._iso_blend = None, None, 0.0

        return self

    def predict_top1_confidence(self, probs: Union[Sequence[float], np.ndarray], tier_tag: str = "default") -> float:
        feat = _top1_meta_features(np.asarray(probs, dtype=np.float64), tier_tag, tier_vocab=self.tier_vocab)
        z = float(np.clip(np.dot(feat, self.weights), -20.0, 20.0))
        p_log = float(1.0 / (1.0 + np.exp(-z)))
        if self._iso_x is not None and self._iso_y is not None and len(self._iso_x) >= 1 and self._iso_blend > 0.0:
            p_iso = float(np.interp(p_log, self._iso_x, self._iso_y))
            return float((1.0 - self._iso_blend) * p_log + self._iso_blend * p_iso)
        return p_log

    def calibrate_probs(
        self,
        probs: Union[Sequence[float], np.ndarray],
        tier_tag: str = "default",
    ) -> np.ndarray:
        """Return calibrated simplex preserving `argmax(probs)` and runner-up ratios."""
        q = self.predict_top1_confidence(probs, tier_tag=tier_tag)
        return reconstruct_top1_calibrated_probs(probs, q)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize MetaCalibrator parameters to a JSON-compatible dictionary."""
        return {
            "version": 1,
            "type": "MetaCalibrator",
            "l2_reg": round(self.l2_reg, 6),
            "use_isotonic": self.use_isotonic,
            "isotonic_min_samples": self.isotonic_min_samples,
            "max_tier_tags": self.max_tier_tags,
            "tier_vocab": list(self.tier_vocab),
            "weights": [float(x) for x in self.weights.tolist()],
            "iso_x": [float(x) for x in self._iso_x.tolist()] if self._iso_x is not None else None,
            "iso_y": [float(x) for x in self._iso_y.tolist()] if self._iso_y is not None else None,
            "iso_blend": float(self._iso_blend),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetaCalibrator:
        """Deserialize a MetaCalibrator from a JSON-compatible dictionary."""
        cal = cls(
            l2_reg=float(data.get("l2_reg", 3.0)),
            use_isotonic=bool(data.get("use_isotonic", False)),
            isotonic_min_samples=int(data.get("isotonic_min_samples", 1200)),
            max_tier_tags=int(data.get("max_tier_tags", 64)),
        )
        cal.tier_vocab = [_normalize_tier_tag(t) for t in (data.get("tier_vocab") or [])]
        expected_dim = 5 + 2 * len(cal.tier_vocab)
        raw_weights = data.get("weights")
        if raw_weights is not None:
            w_arr = np.asarray(raw_weights, dtype=np.float64)
            if len(w_arr) != expected_dim:
                raise ValueError(
                    f"MetaCalibrator weights length ({len(w_arr)}) does not match "
                    f"expected feature dim ({expected_dim}) for tier_vocab size {len(cal.tier_vocab)}"
                )
            cal.weights = w_arr
        else:
            w0 = np.zeros(expected_dim, dtype=np.float64)
            w0[1] = 1.0
            cal.weights = w0

        iso_x = data.get("iso_x")
        iso_y = data.get("iso_y")
        if iso_x is not None and iso_y is not None:
            cal._iso_x = np.asarray(iso_x, dtype=np.float64)
            cal._iso_y = np.asarray(iso_y, dtype=np.float64)
            cal._iso_blend = float(data.get("iso_blend", 0.0))
        else:
            cal._iso_x = None
            cal._iso_y = None
            cal._iso_blend = 0.0
        return cal

    def save(self, path: Union[str, Path]) -> Path:
        """Persist MetaCalibrator state to a JSON file."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> MetaCalibrator:
        """Load a MetaCalibrator from a JSON file created by `save()`."""
        target = Path(path).expanduser()
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected JSON object in MetaCalibrator file: {target}")
        return cls.from_dict(data)


def oof_calibrate_pooled(
    probs_list: Sequence[Union[Sequence[float], np.ndarray]],
    gold_indices: Sequence[int],
    tier_tags: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    seed: int = 42,
    l2_reg: float = 2.5,
) -> List[np.ndarray]:
    """Strictly out-of-fold K-fold cross-calibration with zero test-sample leakage.

    Each item `i` in fold `f` is calibrated exclusively by a `MetaCalibrator` fitted on the
    other `K - 1` folds (`train_idx ∩ val_idx = ∅`). Preserves every Top-1 prediction 100%.
    """
    n = len(probs_list)
    if n == 0:
        return []
    if n < max(12, n_folds * 2):
        return [np.asarray(p, dtype=np.float64) for p in probs_list]

    tags = list(tier_tags) if tier_tags is not None else ["default"] * n
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, int(max(2, n_folds)))

    out: List[Optional[np.ndarray]] = [None] * n
    for f_idx in range(len(folds)):
        val_idx = folds[f_idx]
        val_set = set(int(x) for x in val_idx)
        trn_idx = [int(i) for i in perm if int(i) not in val_set]

        cal = MetaCalibrator(l2_reg=l2_reg).fit(
            [probs_list[i] for i in trn_idx],
            [gold_indices[i] for i in trn_idx],
            tier_tags=[tags[i] for i in trn_idx],
        )
        for vi in val_idx:
            idx_int = int(vi)
            out[idx_int] = cal.calibrate_probs(probs_list[idx_int], tier_tag=tags[idx_int])

    return [p if p is not None else np.asarray(probs_list[i], dtype=np.float64) for i, p in enumerate(out)]


class ClassMultiplierOptimizer:
    """Coordinate-ascent post-hoc class multiplier tuning `argmax_c (m_c * p_c)` for Macro-F1.

    Must be fitted strictly on disjoint `train` / `validation` predictions (never on test!).
    """

    def __init__(self, num_classes: int, l2_shrinkage: float = 0.01):
        self.num_classes = int(num_classes)
        self.l2_shrinkage = float(l2_shrinkage)
        self.multipliers = np.ones(self.num_classes, dtype=np.float64)

    def fit(
        self,
        probs_list: Sequence[Union[Sequence[float], np.ndarray]],
        gold_indices: Sequence[int],
        n_rounds: int = 3,
        sample_weights: Optional[Sequence[float]] = None,
    ) -> ClassMultiplierOptimizer:
        if not probs_list:
            return self
        P = np.vstack([np.asarray(p, dtype=np.float64) for p in probs_list])
        y_arr = np.array([int(g) for g in gold_indices], dtype=np.int64)
        w_arr = (
            np.asarray(sample_weights, dtype=np.float64)
            if sample_weights is not None
            else np.ones(len(y_arr), dtype=np.float64)
        )

        m = np.ones(self.num_classes, dtype=np.float64)
        grid = np.geomspace(0.68, 1.85, 35)

        def _weighted_macro_f1(preds_arr: np.ndarray) -> float:
            f1s: List[float] = []
            for c in range(self.num_classes):
                tp = float(np.sum(w_arr[(y_arr == c) & (preds_arr == c)]))
                fp = float(np.sum(w_arr[(y_arr != c) & (preds_arr == c)]))
                fn = float(np.sum(w_arr[(y_arr == c) & (preds_arr != c)]))
                denom = 2.0 * tp + fp + fn
                f1s.append((2.0 * tp / denom) if denom > 1e-12 else 0.0)
            return float(np.mean(f1s))

        def obj(mult: np.ndarray) -> float:
            preds_arr = np.argmax(P * mult[None, :], axis=1)
            f1 = _weighted_macro_f1(preds_arr)
            pen = self.l2_shrinkage * float(np.mean(np.log(mult) ** 2))
            return f1 - pen

        best_val = obj(m)
        for _ in range(max(1, n_rounds)):
            for c in range(1, self.num_classes):  # fix m[0]=1.0 for scale identifiability
                cur_best_m = m[c]
                for cand in grid:
                    m[c] = float(cand)
                    v = obj(m)
                    if v > best_val + 1e-6:
                        best_val = v
                        cur_best_m = float(cand)
                m[c] = cur_best_m

        self.multipliers = m / float(np.exp(np.mean(np.log(m))))
        return self

    def apply(self, probs: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if len(p) != self.num_classes:
            return p
        scaled = p * self.multipliers
        s = float(np.sum(scaled))
        return (scaled / s) if s > 0 else p


# ---------------------------------------------------------------------------
# Human Alignment Metrics, Rogan-Gladen & PPI++ Statistical Debiasing
# ---------------------------------------------------------------------------


def _norm_ppf(p: float) -> float:
    """High-precision inverse standard normal CDF (Acklam approximation + Newton step)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # One Newton refinement step to reach ~1e-15 precision
    cdf = 0.5 * math.erfc(-x / math.sqrt(2.0))
    pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    if pdf > 1e-30:
        x -= (cdf - p) / pdf
    return float(x)


def cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute Cohen's kappa inter-rater agreement between two label sequences."""
    if len(rater_a) != len(rater_b):
        raise ValueError("rater_a and rater_b must have equal length")
    n = len(rater_a)
    if n == 0:
        return 0.0

    po = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / float(n)
    categories = set(rater_a) | set(rater_b)
    pe = 0.0
    for cat in categories:
        pa = sum(1 for a in rater_a if a == cat) / float(n)
        pb = sum(1 for b in rater_b if b == cat) / float(n)
        pe += pa * pb

    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if abs(1.0 - po) <= 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def krippendorffs_alpha(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    metric: str = "nominal",
) -> float:
    """Compute Krippendorff's alpha reliability coefficient for two raters.

    Supports ``metric="nominal"`` (categorical/binary) and ``metric="ordinal"``
    (ranked categories / Likert levels).
    """
    if metric not in ("nominal", "ordinal"):
        raise ValueError(f"metric must be 'nominal' or 'ordinal', got {metric!r}")
    if len(rater_a) != len(rater_b):
        raise ValueError("rater_a and rater_b must have equal length")
    n = len(rater_a)
    if n == 0:
        return 0.0

    if metric == "ordinal":
        cats = sorted(set(rater_a) | set(rater_b), key=lambda v: float(v))
    else:
        cats = sorted(set(rater_a) | set(rater_b), key=str)

    c_count = len(cats)
    if c_count <= 1:
        return 1.0

    idx_map = {cat: i for i, cat in enumerate(cats)}
    coinc = np.zeros((c_count, c_count), dtype=np.float64)
    for a, b in zip(rater_a, rater_b):
        ia, ib = idx_map[a], idx_map[b]
        coinc[ia, ib] += 1.0
        coinc[ib, ia] += 1.0

    marginals = np.sum(coinc, axis=1)  # sums to 2n
    total_vals = float(2 * n)

    if metric == "nominal":
        delta_sq = np.ones((c_count, c_count), dtype=np.float64) - np.eye(c_count, dtype=np.float64)
    else:
        delta_sq = np.zeros((c_count, c_count), dtype=np.float64)
        for r in range(c_count):
            for s in range(r + 1, c_count):
                span_sum = float(np.sum(marginals[r : s + 1])) - 0.5 * (marginals[r] + marginals[s])
                val = span_sum * span_sum
                delta_sq[r, s] = val
                delta_sq[s, r] = val

    d_obs = float(np.sum(coinc * delta_sq)) / total_vals
    d_exp = float(np.sum(np.outer(marginals, marginals) * delta_sq)) / (total_vals * (total_vals - 1.0))

    if d_exp <= 1e-12:
        return 1.0 if d_obs <= 1e-12 else 0.0
    return float(1.0 - (d_obs / d_exp))


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based fractional mid-ranks handling ties."""
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(
    x: Union[Sequence[float], np.ndarray],
    y: Union[Sequence[float], np.ndarray],
) -> float:
    """Compute Spearman's rank correlation coefficient (rho) with average tie handling."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    if len(xa) < 2:
        return 0.0

    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx_c = rx - float(np.mean(rx))
    ry_c = ry - float(np.mean(ry))
    denom = float(math.sqrt(float(np.sum(rx_c * rx_c)) * float(np.sum(ry_c * ry_c))))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(float(np.sum(rx_c * ry_c)) / denom, -1.0, 1.0))


@dataclass
class JudgeAlignmentReport:
    """Human-alignment & statistical debiasing report for an automated judge.

    Includes inter-rater reliability (Cohen's kappa, Krippendorff's alpha, Spearman rho),
    classification diagnostics (TPR, TNR, Precision, F1, Accuracy, ECE), Rogan-Gladen
    prevalence correction, and PPI++ (Prediction-Powered Inference) unbiased pass-rate
    estimation with confidence intervals exploiting continuous calibrated probabilities.
    """

    n_labeled: int
    n_unlabeled: int
    threshold: float
    cohens_kappa: float
    krippendorffs_alpha: float
    spearman_rho: float
    tpr: float
    tnr: float
    precision: float
    f1: float
    accuracy: float
    ece: float
    naive_estimate: float
    rogan_gladen_estimate: float
    ppi_estimate: float
    ppi_ci_low: float
    ppi_ci_high: float
    ppi_lambda: float
    alpha: float = 0.05
    krippendorff_metric: str = "nominal"
    human_pass_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_labeled": self.n_labeled,
            "n_unlabeled": self.n_unlabeled,
            "threshold": round(self.threshold, 4),
            "cohens_kappa": round(self.cohens_kappa, 4),
            "krippendorffs_alpha": round(self.krippendorffs_alpha, 4),
            "krippendorff_metric": self.krippendorff_metric,
            "spearman_rho": round(self.spearman_rho, 4),
            "tpr": round(self.tpr, 4),
            "tnr": round(self.tnr, 4),
            "precision": round(self.precision, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "ece": round(self.ece, 4),
            "human_pass_rate": round(self.human_pass_rate, 4),
            "naive_estimate": round(self.naive_estimate, 4),
            "rogan_gladen_estimate": round(self.rogan_gladen_estimate, 4),
            "ppi_estimate": round(self.ppi_estimate, 4),
            "ppi_ci_low": round(self.ppi_ci_low, 4),
            "ppi_ci_high": round(self.ppi_ci_high, 4),
            "ppi_lambda": round(self.ppi_lambda, 4),
            "alpha": self.alpha,
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def compute_judge_alignment(
    human_labels: Sequence[Union[bool, int, float]],
    judge_probs: Sequence[float],
    threshold: float = 0.5,
    unlabeled_probs: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    krippendorff_metric: str = "nominal",
) -> JudgeAlignmentReport:
    """Compute human-judge alignment, Rogan-Gladen debiasing, and PPI++ confidence intervals.

    Args:
        human_labels: Gold binary labels (0/1 or False/True) or numeric ratings on the
            human-annotated calibration split.
        judge_probs: Continuous judge probabilities in ``[0, 1]`` aligned 1-to-1 with
            ``human_labels``.
        threshold: Decision threshold mapping ``judge_probs >= threshold`` to pass (1).
        unlabeled_probs: Optional large unlabeled set of judge probabilities in ``[0, 1]``
            used by Rogan-Gladen and PPI++ to produce an unbiased pass-rate estimate with
            strictly tighter ``(1 - alpha)`` confidence intervals.
        alpha: Significance level for the two-sided PPI++ confidence interval (default 0.05 -> 95% CI).
        krippendorff_metric: ``"nominal"`` (default) or ``"ordinal"`` for Krippendorff's alpha.

    Returns:
        JudgeAlignmentReport with reliability, classification, Rogan-Gladen, and PPI++ metrics.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if len(human_labels) != len(judge_probs):
        raise ValueError(
            f"human_labels ({len(human_labels)}) and judge_probs ({len(judge_probs)}) must have equal length"
        )
    n = len(human_labels)
    if n == 0:
        raise ValueError("human_labels and judge_probs cannot be empty")

    y_raw = np.asarray(human_labels, dtype=np.float64)
    f_cal = np.clip(np.asarray(judge_probs, dtype=np.float64), 0.0, 1.0)
    y_bin = (y_raw >= 0.5).astype(np.int64)
    y_hat = (f_cal >= float(threshold)).astype(np.int64)

    tp = int(np.sum((y_bin == 1) & (y_hat == 1)))
    tn = int(np.sum((y_bin == 0) & (y_hat == 0)))
    fp = int(np.sum((y_bin == 0) & (y_hat == 1)))
    fn = int(np.sum((y_bin == 1) & (y_hat == 0)))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1_denom = 2 * tp + fp + fn
    f1 = float((2.0 * tp) / f1_denom) if f1_denom > 0 else 0.0
    acc = float((tp + tn) / n)

    top1_p = np.maximum(f_cal, 1.0 - f_cal)
    top1_correct = ((f_cal >= 0.5).astype(np.int64) == y_bin).astype(np.float64)
    ece_val = top1_ece(top1_p, top1_correct, n_bins=15)

    kappa = cohens_kappa(y_bin.tolist(), y_hat.tolist())
    k_alpha = krippendorffs_alpha(y_bin.tolist(), y_hat.tolist(), metric=krippendorff_metric)
    rho = spearman_rank_correlation(y_raw, f_cal)

    y_f = y_bin.astype(np.float64)
    human_pass_rate = float(np.mean(y_f))

    has_unlabeled = unlabeled_probs is not None and len(unlabeled_probs) > 0
    if has_unlabeled:
        f_unlab = np.clip(np.asarray(unlabeled_probs, dtype=np.float64), 0.0, 1.0)
        n_unlab = len(f_unlab)
        naive_est = float(np.mean(f_unlab >= float(threshold)))
    else:
        f_unlab = np.empty(0, dtype=np.float64)
        n_unlab = 0
        naive_est = float(np.mean(y_hat))

    # Rogan-Gladen bias-corrected pass-rate estimate
    rg_denom = tpr + tnr - 1.0
    if rg_denom > 1e-6:
        rg_est = float(np.clip((naive_est + tnr - 1.0) / rg_denom, 0.0, 1.0))
    else:
        rg_est = human_pass_rate

    # PPI++ (Prediction-Powered Inference++) optimal power-tuned estimator & (1 - alpha) CI
    if has_unlabeled:
        var_f_cal = float(np.var(f_cal, ddof=1)) if n > 1 else 0.0
        var_f_unlab = float(np.var(f_unlab, ddof=1)) if n_unlab > 1 else 0.0
        cov_yf = float(np.cov(y_f, f_cal, ddof=1)[0, 1]) if n > 1 else 0.0
        var_denom = var_f_cal + (float(n) / float(n_unlab)) * var_f_unlab
        if var_denom > 1e-12:
            lam = float(np.clip(cov_yf / var_denom, -2.0, 2.0))
        else:
            lam = 0.0

        ppi_raw = lam * float(np.mean(f_unlab)) + float(np.mean(y_f - lam * f_cal))
        resid = y_f - lam * f_cal
        var_resid = float(np.var(resid, ddof=1)) if n > 1 else 0.0
        se = math.sqrt(max(0.0, (lam * lam * var_f_unlab) / float(n_unlab) + var_resid / float(n)))
    else:
        lam = 0.0
        ppi_raw = human_pass_rate
        var_y = float(np.var(y_f, ddof=1)) if n > 1 else 0.0
        se = math.sqrt(max(0.0, var_y / float(n)))

    z = _norm_ppf(1.0 - float(alpha) / 2.0)
    ppi_est = float(np.clip(ppi_raw, 0.0, 1.0))
    ci_low = float(np.clip(ppi_raw - z * se, 0.0, 1.0))
    ci_high = float(np.clip(ppi_raw + z * se, 0.0, 1.0))

    return JudgeAlignmentReport(
        n_labeled=n,
        n_unlabeled=n_unlab,
        threshold=float(threshold),
        cohens_kappa=kappa,
        krippendorffs_alpha=k_alpha,
        spearman_rho=rho,
        tpr=tpr,
        tnr=tnr,
        precision=precision,
        f1=f1,
        accuracy=acc,
        ece=ece_val,
        naive_estimate=naive_est,
        rogan_gladen_estimate=rg_est,
        ppi_estimate=ppi_est,
        ppi_ci_low=ci_low,
        ppi_ci_high=ci_high,
        ppi_lambda=lam,
        alpha=float(alpha),
        krippendorff_metric=krippendorff_metric,
        human_pass_rate=human_pass_rate,
    )


