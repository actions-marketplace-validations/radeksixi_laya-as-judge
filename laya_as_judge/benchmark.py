"""Benchmark comparison engine between Laya-as-a-Judge and LLM-as-a-Judge / Decision APIs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .calibration import (
    PRICING_PROFILES,
    accuracy_score,
    estimate_suite_prices,
    macro_f1_score,
    top1_ece,
)
from .judges.base import BaseJudge
from .types import ChoiceResult, EvaluationReport, NoulResult, ScoreResult

# Realistic current reference estimates (clearly marked as non-measured reference baselines)
_REFERENCE_LLM_BASELINES: Dict[str, Dict[str, Any]] = {
    "gemini_3_5_flash_lite": {
        "label": "Reference estimate: Flash-Lite / 8B structured-output judge (not live-measured)",
        "profile_key": "gemini_3_5_flash_lite",
        "latency_mean_ms": 420.0,
        "latency_std_ms": 85.0,
        "latency_min_ms": 180.0,
        "output_tokens_per_eval": 75,
        "schema_failure_rate": 0.015,
    },
    "frontier_llm_judge": {
        "label": "Reference estimate: Frontier structured-output judge (not live-measured)",
        "profile_key": "frontier_llm_judge",
        "latency_mean_ms": 1450.0,
        "latency_std_ms": 260.0,
        "latency_min_ms": 600.0,
        "output_tokens_per_eval": 240,
        "schema_failure_rate": 0.01,
    },
}


@dataclass
class BenchmarkComparison:
    """Detailed side-by-side benchmark comparison including Top-1 ECE and Total Price."""

    sample_count: int
    laya_p50_latency_ms: float
    laya_p95_latency_ms: float
    laya_throughput_qps: float
    laya_output_tokens: int
    laya_cost_usd: float
    laya_schema_failures: int

    llm_p50_latency_ms: float
    llm_p95_latency_ms: float
    llm_throughput_qps: float
    llm_output_tokens: int
    llm_cost_usd: float
    llm_schema_failures: int

    speedup_factor: float
    cost_reduction_factor: str
    laya_backend: str = "unknown"
    llm_baseline_simulated: bool = False
    llm_baseline_label: str = "measured"
    laya_input_tokens: int = 0
    laya_accuracy: Optional[float] = None
    laya_macro_f1: Optional[float] = None
    laya_top1_ece: Optional[float] = None
    total_price_comparison_usd: Dict[str, float] = field(default_factory=dict)
    reference_baselines: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        laya_dict: Dict[str, Any] = {
            "p50_latency_ms": self.laya_p50_latency_ms,
            "p95_latency_ms": self.laya_p95_latency_ms,
            "throughput_qps": self.laya_throughput_qps,
            "input_tokens": self.laya_input_tokens,
            "output_tokens": self.laya_output_tokens,
            "cost_usd": self.laya_cost_usd,
            "schema_failure_rate": f"{(self.laya_schema_failures / self.sample_count) * 100:.1f}%",
        }
        if self.laya_accuracy is not None:
            laya_dict["accuracy"] = round(self.laya_accuracy, 4)
        if self.laya_macro_f1 is not None:
            laya_dict["macro_f1"] = round(self.laya_macro_f1, 4)
        if self.laya_top1_ece is not None:
            laya_dict["top1_ece"] = round(self.laya_top1_ece, 4)

        out: Dict[str, Any] = {
            "sample_count": self.sample_count,
            "speedup_factor": f"{self.speedup_factor:.1f}x",
            "cost_reduction": self.cost_reduction_factor,
            "laya_backend": self.laya_backend,
            "llm_baseline_simulated": self.llm_baseline_simulated,
            "llm_baseline_label": self.llm_baseline_label,
            "laya": laya_dict,
            "llm_judge": {
                "p50_latency_ms": self.llm_p50_latency_ms,
                "p95_latency_ms": self.llm_p95_latency_ms,
                "throughput_qps": self.llm_throughput_qps,
                "output_tokens": self.llm_output_tokens,
                "cost_usd": self.llm_cost_usd,
                "schema_failure_rate": f"{(self.llm_schema_failures / self.sample_count) * 100:.1f}%",
                "is_reference_estimate": self.llm_baseline_simulated,
            },
        }
        if self.total_price_comparison_usd:
            out["total_price_usd"] = self.total_price_comparison_usd
        if self.reference_baselines:
            out["reference_baselines"] = self.reference_baselines
        return out


def _extract_primary_prediction(report: EvaluationReport, target_question: Optional[str] = None) -> tuple[Any, float]:
    """Extract primary predicted label and Top-1 probability from an EvaluationReport."""
    if not report.judgements:
        return None, 0.0
    qid = target_question or next(iter(report.judgements.keys()))
    j = report.judgements[qid]
    top1 = float(j.top1_probability if j.top1_probability is not None else j.confidence)
    if isinstance(j, ChoiceResult):
        return j.choice, top1
    if isinstance(j, NoulResult):
        return j.holds, top1
    if isinstance(j, ScoreResult):
        return int(round(j.score)), top1
    return None, top1


def _simulate_reference_baseline(
    spec: Dict[str, Any],
    n: int,
    input_tokens: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a clearly-labeled reference estimate for a structured-output LLM judge."""
    rng = np.random.default_rng(seed)
    lats = rng.normal(
        loc=float(spec["latency_mean_ms"]),
        scale=float(spec["latency_std_ms"]),
        size=n,
    ).clip(min=float(spec["latency_min_ms"]))
    out_toks = int(n * int(spec["output_tokens_per_eval"]))
    prof = PRICING_PROFILES[str(spec["profile_key"])]
    cost = round(prof.compute_cost(input_tokens, output_tokens=out_toks, eval_count=n), 6)
    schema_fails = int(round(n * float(spec["schema_failure_rate"])))
    total_time_s = float(np.sum(lats)) / 1000.0
    return {
        "label": str(spec["label"]),
        "profile_key": str(spec["profile_key"]),
        "is_reference_estimate": True,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "throughput_qps": round(n / max(0.001, total_time_s), 1),
        "output_tokens": out_toks,
        "cost_usd": cost,
        "schema_failures": schema_fails,
        "latencies_ms": lats.tolist(),
        "total_time_s": total_time_s,
    }


def _format_cost_reduction(laya_cost: float, llm_cost: float) -> str:
    if laya_cost <= 0.0 and llm_cost > 0.0:
        return "100% ($0.00 local vs cloud APIs)"
    if llm_cost <= 0.0:
        return f"0.0% (${laya_cost:.4f} vs $0.0000)"
    pct = (1.0 - (laya_cost / llm_cost)) * 100.0
    return f"{pct:.1f}% (${laya_cost:.4f} vs ${llm_cost:.4f})"


class BenchmarkRunner:
    """Runs head-to-head comparison between Laya and LLM-as-a-Judge / cloud Decision APIs."""

    def __init__(
        self,
        judge: Any,
        llm_judge_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
    ):
        self.judge = judge
        self.llm_judge_fn = llm_judge_fn

    def _expected_question_count(self) -> Optional[int]:
        if hasattr(self.judge, "questions"):
            return len(self.judge.questions)
        tier1 = getattr(self.judge, "tier1_judge", None)
        if tier1 is not None and hasattr(tier1, "questions"):
            return len(tier1.questions)
        return None

    def _backend_name(self) -> str:
        eng = getattr(self.judge, "engine", None)
        if eng is not None:
            return type(eng).__name__
        return type(self.judge).__name__

    def run(
        self,
        samples: List[Any],
        simulate_llm_if_missing: bool = True,
        gold_labels: Optional[Sequence[Any]] = None,
        target_question: Optional[str] = None,
        batch_size: int = 1,
        baseline_profile: str = "gemini_3_5_flash_lite",
    ) -> BenchmarkComparison:
        """Run benchmark on test samples with optional ground-truth accuracy & Top-1 ECE.

        Args:
            samples: Evaluation inputs to benchmark.
            simulate_llm_if_missing: If False and `llm_judge_fn` is None, raises `RuntimeError`
                instead of fabricating reference numbers.
            gold_labels: Optional ground-truth labels for accuracy, Macro-F1, and Top-1 ECE.
            target_question: Optional criterion key for metric extraction.
            batch_size: Inference batch size (>1 uses `evaluate_batch`).
            baseline_profile: Reference LLM judge profile used when simulating missing
                `llm_judge_fn` (`"gemini_3_5_flash_lite"` default or `"frontier_llm_judge"`).
        """
        n = len(samples)
        if n == 0:
            raise ValueError("Benchmark samples list cannot be empty")
        if gold_labels is not None and len(gold_labels) != n:
            raise ValueError("gold_labels length must match samples length")
        if self.llm_judge_fn is None and not simulate_llm_if_missing:
            raise RuntimeError(
                "No llm_judge_fn was provided and simulate_llm_if_missing=False. "
                "Provide a live llm_judge_fn callable or set simulate_llm_if_missing=True "
                "to compare against labeled reference estimates."
            )
        if baseline_profile not in _REFERENCE_LLM_BASELINES:
            raise ValueError(
                f"Unknown baseline_profile '{baseline_profile}'; expected one of "
                f"{sorted(_REFERENCE_LLM_BASELINES.keys())}"
            )

        laya_latencies: List[float] = []
        laya_input_tokens = 0
        laya_output_tokens = 0
        laya_cost = 0.0
        laya_schema_failures = 0
        reports: List[EvaluationReport] = []
        expected_q_count = self._expected_question_count()

        t0_laya = time.perf_counter()
        if batch_size > 1:
            for start in range(0, n, batch_size):
                chunk = samples[start : start + batch_size]
                chunk_reps = self.judge.evaluate_batch(chunk)
                reports.extend(chunk_reps)
        else:
            for sample in samples:
                reports.append(self.judge.evaluate(sample))
        total_laya_time = time.perf_counter() - t0_laya

        for rep in reports:
            laya_latencies.append(float(rep.latency_ms))
            laya_input_tokens += int(rep.input_tokens)
            laya_output_tokens += int(rep.output_tokens)
            laya_cost += float(rep.cost_usd)
            if expected_q_count is not None and len(rep.judgements) != expected_q_count:
                laya_schema_failures += 1

        laya_p50 = float(np.percentile(laya_latencies, 50))
        laya_p95 = float(np.percentile(laya_latencies, 95))
        laya_qps = n / max(0.001, total_laya_time)
        laya_cost = round(laya_cost, 6)

        acc_val: Optional[float] = None
        f1_val: Optional[float] = None
        ece_val: Optional[float] = None
        if gold_labels is not None:
            preds: List[Any] = []
            top1_probs: List[float] = []
            for rep in reports:
                pred, p_max = _extract_primary_prediction(rep, target_question=target_question)
                preds.append(pred)
                top1_probs.append(p_max)
            correct_arr = [1 if yp == yt else 0 for yp, yt in zip(preds, gold_labels)]
            acc_val = accuracy_score(gold_labels, preds)
            f1_val = macro_f1_score(gold_labels, preds)
            ece_val = top1_ece(top1_probs, correct_arr)

        # Build labeled reference estimates for both Flash-Lite/8B and Frontier structured-output judges
        ref_flash = _simulate_reference_baseline(
            _REFERENCE_LLM_BASELINES["gemini_3_5_flash_lite"], n=n, input_tokens=laya_input_tokens, seed=42
        )
        ref_frontier = _simulate_reference_baseline(
            _REFERENCE_LLM_BASELINES["frontier_llm_judge"], n=n, input_tokens=laya_input_tokens, seed=43
        )
        reference_baselines = {
            "flash_lite_8b_judge": {
                k: v for k, v in ref_flash.items() if k not in ("latencies_ms", "total_time_s")
            },
            "frontier_structured_judge": {
                k: v for k, v in ref_frontier.items() if k not in ("latencies_ms", "total_time_s")
            },
        }

        # 2. Benchmark LLM Judge (live measured or clearly labeled reference estimate)
        llm_latencies: List[float] = []
        llm_output_tokens = 0
        llm_schema_failures = 0
        llm_cost = 0.0

        if self.llm_judge_fn is not None:
            fallback_prof = PRICING_PROFILES[baseline_profile]
            t0_llm = time.perf_counter()
            for sample in samples:
                t_item = time.perf_counter()
                try:
                    res = self.llm_judge_fn(sample)
                    llm_latencies.append((time.perf_counter() - t_item) * 1000.0)
                    usage = res.get("usage") if isinstance(res.get("usage"), dict) else {}
                    out_t = int(
                        res.get(
                            "output_tokens",
                            usage.get("output_tokens", fallback_prof.assumed_output_tokens_per_eval),
                        )
                        or 0
                    )
                    in_t = int(
                        res.get(
                            "input_tokens",
                            usage.get("input_tokens", max(1, laya_input_tokens // max(1, n))),
                        )
                        or 0
                    )
                    llm_output_tokens += out_t
                    if "cost_usd" in res and res["cost_usd"] is not None:
                        llm_cost += float(res["cost_usd"])
                    elif "cost_usd" in usage and usage["cost_usd"] is not None:
                        llm_cost += float(usage["cost_usd"])
                    else:
                        llm_cost += fallback_prof.compute_cost(in_t, output_tokens=out_t, eval_count=1)
                except Exception:
                    llm_schema_failures += 1
                    llm_latencies.append((time.perf_counter() - t_item) * 1000.0)
            total_llm_time = time.perf_counter() - t0_llm
            llm_p50 = float(np.percentile(llm_latencies, 50))
            llm_p95 = float(np.percentile(llm_latencies, 95))
            llm_qps = n / max(0.001, total_llm_time)
            llm_cost = round(llm_cost, 6)
            baseline_label = "measured"
        else:
            chosen_ref = ref_flash if baseline_profile == "gemini_3_5_flash_lite" else ref_frontier
            llm_p50 = float(chosen_ref["p50_latency_ms"])
            llm_p95 = float(chosen_ref["p95_latency_ms"])
            llm_qps = float(chosen_ref["throughput_qps"])
            llm_output_tokens = int(chosen_ref["output_tokens"])
            llm_cost = float(chosen_ref["cost_usd"])
            llm_schema_failures = int(chosen_ref["schema_failures"])
            baseline_label = str(chosen_ref["label"])

        speedup = llm_p50 / max(0.1, laya_p50)
        cost_reduction = _format_cost_reduction(laya_cost, llm_cost)

        price_table = estimate_suite_prices(
            total_input_tokens=laya_input_tokens,
            eval_count=n,
            cascade_escalation_rate=0.20,
        )

        return BenchmarkComparison(
            sample_count=n,
            laya_p50_latency_ms=round(laya_p50, 2),
            laya_p95_latency_ms=round(laya_p95, 2),
            laya_throughput_qps=round(laya_qps, 1),
            laya_output_tokens=laya_output_tokens,
            laya_cost_usd=laya_cost,
            laya_schema_failures=laya_schema_failures,
            llm_p50_latency_ms=round(llm_p50, 2),
            llm_p95_latency_ms=round(llm_p95, 2),
            llm_throughput_qps=round(llm_qps, 1),
            llm_output_tokens=llm_output_tokens,
            llm_cost_usd=llm_cost,
            llm_schema_failures=llm_schema_failures,
            speedup_factor=round(speedup, 1),
            cost_reduction_factor=cost_reduction,
            laya_backend=self._backend_name(),
            llm_baseline_simulated=self.llm_judge_fn is None,
            llm_baseline_label=baseline_label,
            laya_input_tokens=laya_input_tokens,
            laya_accuracy=acc_val,
            laya_macro_f1=f1_val,
            laya_top1_ece=ece_val,
            total_price_comparison_usd=price_table,
            reference_baselines=reference_baselines,
        )

