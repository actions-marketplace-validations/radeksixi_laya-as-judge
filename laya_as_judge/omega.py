"""OmegaDecisionEngine: Conformal Budget-Routed Hybrid Local (Laya + Vega-U + TTT) + Tier-2 Engine."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .calibration import (
    ClassMultiplierOptimizer,
    TemperatureScaler,
    accuracy_score,
    bucket_key_for_question,
    macro_f1_score,
    rescale_probabilities,
    top1_ece,
)
from .cascade import has_unsupported_modality
from .engine.base import BaseDecisionEngine, confidence_from_probs, serialize_state, validate_question_spec
from .tier2_gemini import CostTracker, GeminiDecisionEngine


def _log_linear_pool(
    p_a: np.ndarray,
    p_b: np.ndarray,
    weight_b: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Consistent log-linear (geometric / logit-space) probability pooling with numerical floor."""
    w_b = float(np.clip(weight_b, 0.0, 1.0))
    pa = np.clip(np.asarray(p_a, dtype=np.float64), eps, 1.0)
    pb = np.clip(np.asarray(p_b, dtype=np.float64), eps, 1.0)
    pa = pa / float(np.sum(pa))
    pb = pb / float(np.sum(pb))
    log_p = (1.0 - w_b) * np.log(np.clip(pa, eps, 1.0)) + w_b * np.log(np.clip(pb, eps, 1.0))
    log_p -= float(np.max(log_p))
    out = np.exp(log_p)
    s = float(np.sum(out))
    if s <= 0.0 or not np.all(np.isfinite(out)):
        return np.ones_like(pa) / max(1, len(pa))
    return out / s


def _extract_simplex(ans: Mapping[str, Any], qspec: Mapping[str, Any]) -> Tuple[List[str], np.ndarray]:
    """Return canonical label list and normalized probability simplex for one answer."""
    qtype = qspec["type"]
    if qtype == "noul":
        labels = ["false", "true"]
        p_true = float(ans.get("noul", 0.5))
        arr = np.array([1.0 - p_true, p_true], dtype=np.float64)
    elif qtype == "score":
        k = len(qspec["criteria"])
        labels = [str(i) for i in range(k)]
        pdict = ans.get("probabilities", {}) or {}
        arr = np.array([float(pdict.get(lbl, 0.0)) for lbl in labels], dtype=np.float64)
    else:
        crit = qspec["criteria"]
        labels = [str(k) for k in (crit.keys() if isinstance(crit, Mapping) else crit)]
        pdict = ans.get("probabilities", {}) or {}
        arr = np.array([float(pdict.get(lbl, 0.0)) for lbl in labels], dtype=np.float64)

    arr = np.clip(arr, 1e-6, 1.0)
    s = float(np.sum(arr))
    if s <= 0.0 or not np.all(np.isfinite(arr)):
        arr = np.ones(len(labels), dtype=np.float64) / max(1, len(labels))
    else:
        arr /= s
    return labels, arr


def _pack_simplex_to_answer(
    labels: Sequence[str],
    probs: np.ndarray,
    qspec: Mapping[str, Any],
    tier_tag: str,
) -> Dict[str, Any]:
    """Pack a fused probability simplex back into Laya's canonical answer dict."""
    qtype = qspec["type"]
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    p /= float(np.sum(p))
    k = len(labels)
    conf = round(confidence_from_probs(p, k), 4)
    top1 = round(float(np.max(p)), 6)

    if qtype == "choice":
        return {
            "type": "choice",
            "choice": str(labels[int(np.argmax(p))]),
            "probabilities": {str(lbl): round(float(val), 6) for lbl, val in zip(labels, p)},
            "confidence": conf,
            "answer_confidence": top1,
            "omega_tier": tier_tag,
        }
    if qtype == "score":
        exp_score = float(np.sum(np.arange(k, dtype=np.float64) * p))
        return {
            "type": "score",
            "score": round(exp_score, 4),
            "legend": {str(i): str(c) for i, c in enumerate(qspec["criteria"])},
            "probabilities": {str(i): round(float(val), 6) for i, val in enumerate(p)},
            "confidence": conf,
            "answer_confidence": top1,
            "omega_tier": tier_tag,
        }
    p_true = float(p[1]) if k >= 2 else 0.5
    return {
        "type": "noul",
        "noul": round(p_true, 6),
        "probabilities": {"false": round(1.0 - p_true, 6), "true": round(p_true, 6)},
        "confidence": conf,
        "answer_confidence": round(float(max(p_true, 1.0 - p_true)), 6),
        "omega_tier": tier_tag,
    }


def _uncertainty_score_from_raw(raw_out: Mapping[str, Any], questions: Mapping[str, Mapping[str, Any]]) -> float:
    """Compute epistemic + aleatoric uncertainty score for Knapsack budget escalation."""
    ans_map = raw_out.get("answers", {}) or {}
    if not ans_map:
        return 1.0
    scores: List[float] = []
    for qid, qspec in questions.items():
        ans = ans_map.get(qid, {})
        _, probs = _extract_simplex(ans, qspec)
        sorted_p = np.sort(probs)[::-1]
        p1 = float(sorted_p[0])
        p2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
        margin = p1 - p2
        pset = ans.get("prediction_set")
        pset_pen = 0.12 * max(0, len(pset) - 1) if isinstance(pset, list) else 0.0
        abstain_pen = 0.18 if ans.get("abstain") is True else 0.0
        route_pen = 0.10 if ans.get("route") == "review" else 0.0
        scores.append((1.0 - margin) + pset_pen + abstain_pen + route_pen)
    return float(np.mean(scores))


def _resolve_gold_index(gold_val: Any, labels: Sequence[str], qtype: str) -> Optional[int]:
    """Map a gold label (bool/int/str) into canonical index `0..len(labels)-1`."""
    k = len(labels)
    if k == 0:
        return None
    if qtype == "noul":
        if isinstance(gold_val, bool):
            return 1 if gold_val else 0
        if isinstance(gold_val, (int, float)):
            return 1 if float(gold_val) >= 0.5 else 0
        s = str(gold_val).strip().lower()
        if s in ("true", "1", "yes"):
            return 1
        if s in ("false", "0", "no"):
            return 0
        return None
    if qtype == "score":
        try:
            idx = int(round(float(gold_val)))
            if 0 <= idx < k:
                return idx
        except (TypeError, ValueError):
            pass
    s_val = str(gold_val)
    if s_val in labels:
        return list(labels).index(s_val)
    low_map = {str(lbl).lower(): idx for idx, lbl in enumerate(labels)}
    if s_val.lower().strip() in low_map:
        return low_map[s_val.lower().strip()]
    if isinstance(gold_val, int) and 0 <= gold_val < k:
        return gold_val
    return None


def _canonical_labels_for_qspec(qspec: Mapping[str, Any]) -> List[str]:
    qtype = qspec["type"]
    if qtype == "noul":
        return ["false", "true"]
    if qtype == "score":
        return [str(i) for i in range(len(qspec["criteria"]))]
    crit = qspec["criteria"]
    return [str(k) for k in (crit.keys() if isinstance(crit, Mapping) else crit)]


class OmegaDecisionEngine(BaseDecisionEngine):
    """Hybrid Conformal Cascade Engine (`Laya` + `Vega-U` + `TTTHead` locally -> Tier-2 Local or Cloud Engine).

    Supports both:
      - **Local-only cascade (`$0.00`):** Local Tier-1 (`Laya` / `Vega-U`) escalating
        uncertain cases to a heavier local Tier-2 model (e.g. `SystemOneHTTPBackend`
        running `Kev-4B`, `Clef-Flash`, `GLiDE-9B`, `Clef-27B`, or `OpenJev`).
      - **Hybrid local + cloud cascade:** Escalating uncertain or unsupported-modality
        cases to `GeminiDecisionEngine` or `OpenAICompatibleTier2Engine`.
      - **Online sliding-window budget controller (`window_size`):** Enforces
        `max_escalation_fraction` on single `predict()` calls as well as batches.
      - **Few-shot local adaptation (`adapt` / `save_adapter` / `load_adapter`):**
        Fits optional Vega `TTTHead`, `ClassMultiplierOptimizer`, and `TemperatureScaler`
        into a portable JSON adapter bundle.
    """

    supports_multimodal: bool = True

    def __init__(
        self,
        local_laya: Optional[BaseDecisionEngine] = None,
        local_vega: Optional[BaseDecisionEngine] = None,
        tier2_engine: Optional[BaseDecisionEngine] = None,
        cost_tracker: Optional[CostTracker] = None,
        escalation_threshold: float = 0.78,
        max_escalation_fraction: float = 0.35,
        window_size: int = 100,
        vega_weight: float = 0.60,
        ttt_vega_weight: float = 0.82,
        tier2_blend_weight: float = 0.88,
        ttt_tier2_blend_weight: float = 0.74,
        default_tier2_model: str = "gemini-3.5-flash-lite",
        max_budget_usd: float = 1.80,
        joint_schema_tier2: bool = False,
        joint_schema_min_questions: int = 4,
        joint_schema_min_chars: int = 1200,
        temperature_scaler: Optional[TemperatureScaler] = None,
        local_calibrator: Optional[Any] = None,
        adapter_path: Optional[Union[str, Path]] = None,
    ):
        self.local_laya = local_laya
        self.local_vega = local_vega
        t2_tracker = getattr(tier2_engine, "cost_tracker", None) if tier2_engine is not None else None
        self.cost_tracker = cost_tracker or t2_tracker or CostTracker(max_budget_usd=max_budget_usd)
        self.tier2_engine: BaseDecisionEngine = tier2_engine or GeminiDecisionEngine(
            model_id=default_tier2_model,
            cost_tracker=self.cost_tracker,
        )
        self.supports_multimodal = bool(
            getattr(self.tier2_engine, "supports_multimodal", False)
            or getattr(self.local_vega, "supports_multimodal", False)
            or getattr(self.local_laya, "supports_multimodal", False)
        )
        self.escalation_threshold = float(escalation_threshold)
        self.max_escalation_fraction = float(np.clip(max_escalation_fraction, 0.0, 1.0))
        self.window_size = max(1, int(window_size))
        self.vega_weight = float(vega_weight)
        self.ttt_vega_weight = float(ttt_vega_weight)
        self.tier2_blend_weight = float(tier2_blend_weight)
        self.ttt_tier2_blend_weight = float(ttt_tier2_blend_weight)
        self.joint_schema_tier2 = bool(joint_schema_tier2)
        self.joint_schema_min_questions = max(2, int(joint_schema_min_questions))
        self.joint_schema_min_chars = max(0, int(joint_schema_min_chars))
        self.class_optimizers: Dict[str, ClassMultiplierOptimizer] = {}
        self.tier2_class_optimizers: Dict[str, ClassMultiplierOptimizer] = {}
        self._adapter_labels: Dict[str, List[str]] = {}
        self._ttt_calibration_dir: Optional[str] = None
        self.temperature_scaler: Optional[TemperatureScaler] = temperature_scaler
        self.tier2_temperature_scaler: Optional[TemperatureScaler] = None
        self.local_calibrator: Optional[Any] = local_calibrator

        parts = []
        if self.local_laya is not None:
            parts.append(self.local_laya.model_id)
        if self.local_vega is not None:
            parts.append(self.local_vega.model_id)
        parts.append(self.tier2_engine.model_id)
        super().__init__(model_id="omega(" + " + ".join(parts) + ")")

        self._stats_lock = threading.RLock()
        self._escalation_window: Deque[int] = deque(maxlen=self.window_size)
        self.stats: Dict[str, float] = {
            "total_cases": 0.0,
            "local_resolved": 0.0,
            "budget_capped_local": 0.0,
            "tier2_escalated": 0.0,
            "tier2_heavy_escalated": 0.0,
            "multimodal_routed": 0.0,
            "joint_schema_routed": 0.0,
            "tier1_overflow_escalated": 0.0,
            "total_cost_usd": 0.0,
        }

        if adapter_path is not None:
            self.load_adapter(adapter_path)

    def _inc_stat(self, key: str, delta: float = 1.0) -> None:
        with self._stats_lock:
            self.stats[key] = self.stats.get(key, 0.0) + float(delta)

    def get_stats(self) -> Dict[str, float]:
        """Return a thread-safe snapshot of engine routing and cost statistics."""
        with self._stats_lock:
            return dict(self.stats)

    @property
    def online_escalation_rate(self) -> float:
        """Current sliding-window escalation fraction observed on single `predict()` calls."""
        with self._stats_lock:
            if not self._escalation_window:
                return 0.0
            return float(sum(self._escalation_window)) / float(len(self._escalation_window))

    def reset_escalation_window(self) -> None:
        """Clear the online sliding-window escalation history."""
        with self._stats_lock:
            self._escalation_window.clear()

    def _record_online_local(self) -> None:
        with self._stats_lock:
            self._escalation_window.append(0)

    def _reserve_online_escalation_slot(self, eff_frac: float) -> bool:
        """Atomically check and record whether an uncertain single `predict()` call fits the window budget."""
        frac = float(np.clip(eff_frac, 0.0, 1.0))
        with self._stats_lock:
            if frac <= 0.0:
                self._escalation_window.append(0)
                return False
            if frac >= 1.0:
                self._escalation_window.append(1)
                return True
            n_w = len(self._escalation_window)
            if n_w == 0:
                self._escalation_window.append(1)
                return True
            if n_w >= self.window_size:
                e_rem = sum(self._escalation_window) - self._escalation_window[0]
                allowed = ((e_rem + 1) / float(self.window_size)) <= (frac + 1e-9)
            else:
                allowed = (sum(self._escalation_window) / float(n_w)) < (frac - 1e-12)
            self._escalation_window.append(1 if allowed else 0)
            return allowed

    def _needs_multimodal_tier2(self, state: Any) -> bool:
        """Return True iff `state` has media that no configured local engine natively supports."""
        if not has_unsupported_modality(state):
            return False
        vega_mm = self.local_vega is not None and bool(getattr(self.local_vega, "supports_multimodal", False))
        laya_mm = self.local_laya is not None and bool(getattr(self.local_laya, "supports_multimodal", False))
        return not (vega_mm or laya_mm)

    def _can_engine_handle_state(self, eng: Optional[BaseDecisionEngine], state: Any) -> bool:
        if eng is None:
            return False
        if has_unsupported_modality(state) and not bool(getattr(eng, "supports_multimodal", False)):
            return False
        return True

    def register_class_optimizer(
        self,
        question_id: str,
        optimizer: ClassMultiplierOptimizer,
        scope: str = "local",
    ) -> None:
        """Attach a disjoint-train-fitted Macro-F1 `ClassMultiplierOptimizer` (`scope='local'|'tier2'|'both'`)."""
        if scope in ("local", "both"):
            self.class_optimizers[question_id] = optimizer
        if scope in ("tier2", "both"):
            self.tier2_class_optimizers[question_id] = optimizer

    def _has_ttt_head(self, qid: str) -> bool:
        fitted = getattr(self.local_vega, "fitted_heads", []) if self.local_vega is not None else []
        return qid in fitted

    def _apply_calibrator_obj(
        self,
        calibrator: Any,
        probs: np.ndarray,
        qspec: Mapping[str, Any],
        tier_tag: str,
    ) -> np.ndarray:
        if calibrator is None:
            return probs
        if hasattr(calibrator, "calibrate_probs"):
            try:
                return np.asarray(calibrator.calibrate_probs(probs, tier_tag=tier_tag), dtype=np.float64)
            except TypeError:
                return np.asarray(calibrator.calibrate_probs(probs), dtype=np.float64)
        if hasattr(calibrator, "temperature_for"):
            temp = calibrator.temperature_for(qspec["type"], len(probs))
            return rescale_probabilities(probs, temp)
        return probs

    def _fuse_local(
        self,
        laya_out: Optional[Mapping[str, Any]],
        vega_out: Optional[Mapping[str, Any]],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Log-linear ensemble of local Laya encoder and local Vega-U (+ optional TTT head)."""
        if laya_out is None and vega_out is None:
            raise RuntimeError("At least one local engine is required for `_fuse_local`.")
        if laya_out is None:
            return dict(vega_out)  # type: ignore[arg-type]
        if vega_out is None:
            return dict(laya_out)

        fused_answers: Dict[str, Any] = {}
        for qid, qspec in questions.items():
            a_laya = (laya_out.get("answers") or {}).get(qid, {})
            a_vega = (vega_out.get("answers") or {}).get(qid, {})
            labels, p_laya = _extract_simplex(a_laya, qspec)
            _, p_vega = _extract_simplex(a_vega, qspec)
            w_v = self.ttt_vega_weight if self._has_ttt_head(qid) else self.vega_weight
            p_ens = _log_linear_pool(p_laya, p_vega, w_v)

            packed = _pack_simplex_to_answer(labels, p_ens, qspec, tier_tag="local_laya_vega")
            # Preserve Vega conformal metadata for downstream routing
            for meta_key in ("prediction_set", "abstain", "unbound", "route"):
                if meta_key in a_vega:
                    packed[meta_key] = a_vega[meta_key]
            fused_answers[qid] = packed

        in_toks = max(
            int((laya_out.get("usage") or {}).get("input_tokens", 0)),
            int((vega_out.get("usage") or {}).get("input_tokens", 0)),
        )
        lat = float(laya_out.get("latency_ms", 0.0)) + float(vega_out.get("latency_ms", 0.0))
        return {
            "model": "local_omega",
            "answers": fused_answers,
            "usage": {"input_tokens": in_toks, "output_tokens": 0},
            "cost_usd": 0.0,
            "latency_ms": round(lat, 2),
        }

    @staticmethod
    def _blend_two_tier2(
        stage_a_out: Mapping[str, Any],
        stage_b_out: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        heavy_weight: float = 0.78,
    ) -> Dict[str, Any]:
        """Log-linear blend of Stage-A and Stage-B Tier-2 posteriors while summing exact costs."""
        answers: Dict[str, Any] = {}
        for qid, qspec in questions.items():
            labels, pa = _extract_simplex((stage_a_out.get("answers") or {}).get(qid, {}), qspec)
            _, pb = _extract_simplex((stage_b_out.get("answers") or {}).get(qid, {}), qspec)
            pf = _log_linear_pool(pa, pb, heavy_weight)
            answers[qid] = _pack_simplex_to_answer(labels, pf, qspec, tier_tag="omega_heavy_tier2")

        ua = stage_a_out.get("usage") or {}
        ub = stage_b_out.get("usage") or {}
        return {
            "model": f"{stage_a_out.get('model', 't2a')}+{stage_b_out.get('model', 't2b')}",
            "answers": answers,
            "usage": {
                "input_tokens": int(ua.get("input_tokens", 0)) + int(ub.get("input_tokens", 0)),
                "output_tokens": int(ua.get("output_tokens", 0)) + int(ub.get("output_tokens", 0)),
            },
            "cost_usd": float(stage_a_out.get("cost_usd", 0.0)) + float(stage_b_out.get("cost_usd", 0.0)),
            "latency_ms": round(float(stage_a_out.get("latency_ms", 0.0)) + float(stage_b_out.get("latency_ms", 0.0)), 2),
        }

    def _merge_tier2(
        self,
        local_out: Optional[Mapping[str, Any]],
        tier2_out: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
        blend_weight_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Log-linear blend of local posterior (carrying domain TTT priors) with Tier-2 posterior."""
        answers: Dict[str, Any] = {}
        for qid, qspec in questions.items():
            a_t2 = (tier2_out.get("answers") or {}).get(qid, {})
            labels, p_t2 = _extract_simplex(a_t2, qspec)
            if local_out is not None and qid in (local_out.get("answers") or {}):
                _, p_loc = _extract_simplex(local_out["answers"][qid], qspec)
                if blend_weight_override is not None:
                    w_t2 = float(blend_weight_override)
                else:
                    w_t2 = self.ttt_tier2_blend_weight if self._has_ttt_head(qid) else self.tier2_blend_weight
                p_final = _log_linear_pool(p_loc, p_t2, w_t2)
                tag = "omega_blended_tier2"
            else:
                p_final = p_t2
                tag = "omega_direct_tier2"

            if qid in self.tier2_class_optimizers:
                p_final = self.tier2_class_optimizers[qid].apply(p_final)
            if self.tier2_temperature_scaler is not None:
                p_final = self._apply_calibrator_obj(self.tier2_temperature_scaler, p_final, qspec, tag)

            answers[qid] = _pack_simplex_to_answer(labels, p_final, qspec, tier_tag=tag)

        t2_usage = tier2_out.get("usage") or {}
        loc_lat = float(local_out.get("latency_ms", 0.0)) if local_out is not None else 0.0
        out: Dict[str, Any] = {
            "model": f"{self.model_id}->{tier2_out.get('model', 'tier2')}",
            "answers": answers,
            "usage": {
                "input_tokens": int(t2_usage.get("input_tokens", 0)),
                "output_tokens": int(t2_usage.get("output_tokens", 0)),
            },
            "cost_usd": float(tier2_out.get("cost_usd", 0.0)),
            "latency_ms": round(loc_lat + float(tier2_out.get("latency_ms", 0.0)), 2),
        }
        if tier2_out.get("rationale"):
            out["rationale"] = tier2_out["rationale"]
        return out

    def _finalize_local_only(
        self,
        local_out: Dict[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Apply any registered local `ClassMultiplierOptimizer` / `TemperatureScaler` / `local_calibrator`."""
        if not self.class_optimizers and self.temperature_scaler is None and self.local_calibrator is None:
            return local_out
        ans_map = dict(local_out.get("answers") or {})
        for qid, qspec in questions.items():
            if qid not in ans_map:
                continue
            labels, probs = _extract_simplex(ans_map[qid], qspec)
            adj = probs
            if qid in self.class_optimizers:
                adj = self.class_optimizers[qid].apply(adj)
            if self.temperature_scaler is not None:
                adj = self._apply_calibrator_obj(self.temperature_scaler, adj, qspec, "local_laya_vega")
            elif self.local_calibrator is not None:
                adj = self._apply_calibrator_obj(self.local_calibrator, adj, qspec, "local_laya_vega")
            packed = _pack_simplex_to_answer(labels, adj, qspec, tier_tag="local_laya_vega")
            for meta_key in ("prediction_set", "abstain", "unbound", "route"):
                if meta_key in ans_map[qid]:
                    packed[meta_key] = ans_map[qid][meta_key]
            ans_map[qid] = packed
        out = dict(local_out)
        out["answers"] = ans_map
        return out

    def _call_tier2_predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        model_override: Optional[str] = None,
        thinking_level_override: Optional[str] = None,
        system_hint_override: Optional[str] = None,
        image_max_side_override: Optional[int] = None,
        image_resolution_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Invoke `self.tier2_engine.predict`, passing provider-specific kwargs only when supported."""
        if isinstance(self.tier2_engine, GeminiDecisionEngine):
            return self.tier2_engine.predict(
                state,
                questions,
                model_override=model_override,
                thinking_level_override=thinking_level_override,
                system_hint_override=system_hint_override,
                image_max_side_override=image_max_side_override,
                image_resolution_override=image_resolution_override,
            )
        extra: Dict[str, Any] = {}
        if model_override is not None:
            extra["model_override"] = model_override
        if system_hint_override is not None:
            extra["system_hint_override"] = system_hint_override
        if extra:
            try:
                return self.tier2_engine.predict(state, questions, **extra)
            except TypeError:
                if model_override is not None:
                    try:
                        return self.tier2_engine.predict(state, questions, model_override=model_override)
                    except TypeError:
                        pass
        return self.tier2_engine.predict(state, questions)

    def _run_local_single(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        normalized_q: Dict[str, Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Run eligible local engines on one state (respecting multimodal support per engine)."""
        loc_state = self._local_clean_state(state)
        laya_out = None
        vega_out = None
        if self._can_engine_handle_state(self.local_laya, loc_state):
            try:
                laya_out = self.local_laya.predict(loc_state, normalized_q)  # type: ignore[union-attr]
            except Exception:
                laya_out = None
        if self._can_engine_handle_state(self.local_vega, loc_state):
            try:
                vega_out = self.local_vega.predict(loc_state, normalized_q)  # type: ignore[union-attr]
            except Exception:
                vega_out = None
        if laya_out is None and vega_out is None:
            return None
        return self._fuse_local(laya_out, vega_out, normalized_q)

    def _run_local_subset_batch(
        self,
        states: Sequence[Union[str, Dict[str, Any], List[Any]]],
        normalized_q: Dict[str, Dict[str, Any]],
    ) -> List[Optional[Dict[str, Any]]]:
        """Run eligible local engines over a batch of states, respecting per-engine multimodal support."""
        m = len(states)
        if m == 0:
            return []
        loc_states = [self._local_clean_state(s) for s in states]

        laya_outs: List[Optional[Dict[str, Any]]] = [None] * m
        if self.local_laya is not None:
            elig_laya = [i for i, st in enumerate(loc_states) if self._can_engine_handle_state(self.local_laya, st)]
            if elig_laya:
                try:
                    sub_res = self.local_laya.predict_batch([loc_states[i] for i in elig_laya], normalized_q)
                    for i, res in zip(elig_laya, sub_res):
                        laya_outs[i] = res
                except Exception:
                    for i in elig_laya:
                        try:
                            laya_outs[i] = self.local_laya.predict(loc_states[i], normalized_q)
                        except Exception:
                            laya_outs[i] = None

        vega_outs: List[Optional[Dict[str, Any]]] = [None] * m
        if self.local_vega is not None:
            elig_vega = [i for i, st in enumerate(loc_states) if self._can_engine_handle_state(self.local_vega, st)]
            if elig_vega:
                try:
                    sub_res = self.local_vega.predict_batch([loc_states[i] for i in elig_vega], normalized_q)
                    for i, res in zip(elig_vega, sub_res):
                        vega_outs[i] = res
                except Exception:
                    for i in elig_vega:
                        try:
                            vega_outs[i] = self.local_vega.predict(loc_states[i], normalized_q)
                        except Exception:
                            vega_outs[i] = None

        fused: List[Optional[Dict[str, Any]]] = []
        for lo, vo in zip(laya_outs, vega_outs):
            if lo is None and vo is None:
                fused.append(None)
            else:
                fused.append(self._fuse_local(lo, vo, normalized_q))
        return fused

    def predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        force_tier2: bool = False,
        tier2_model: Optional[str] = None,
        thinking_level: Optional[str] = None,
        system_hint: Optional[str] = None,
        escalation_threshold: Optional[float] = None,
        max_escalation_fraction: Optional[float] = None,
        image_max_side: Optional[int] = None,
        image_resolution: Optional[str] = None,
        tier2_blend_weight: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        self._inc_stat("total_cases", 1.0)

        # 1. Direct Tier-2 route for unsupported multimodal inputs, forced Tier-2, or long joint-schema packs
        needs_mm_t2 = self._needs_multimodal_tier2(state)
        should_joint_route = (
            self.joint_schema_tier2
            and len(normalized_q) >= self.joint_schema_min_questions
            and len(serialize_state(state)) >= self.joint_schema_min_chars
        )
        if (
            force_tier2
            or should_joint_route
            or needs_mm_t2
            or (self.local_laya is None and self.local_vega is None)
        ):
            with self._stats_lock:
                if needs_mm_t2:
                    self.stats["multimodal_routed"] += 1.0
                if should_joint_route:
                    self.stats["joint_schema_routed"] += 1.0
                self.stats["tier2_escalated"] += 1.0
            t2_out = self._call_tier2_predict(
                state,
                normalized_q,
                model_override=tier2_model,
                thinking_level_override=thinking_level,
                system_hint_override=system_hint,
                image_max_side_override=image_max_side,
                image_resolution_override=image_resolution,
            )
            self._inc_stat("total_cost_usd", float(t2_out.get("cost_usd", 0.0)))
            return self._merge_tier2(None, t2_out, normalized_q, blend_weight_override=tier2_blend_weight)

        # 2. Local GPU pass (Laya + Vega-U; strip Tier-2-only precedent context)
        local_out = self._run_local_single(state, normalized_q)
        if local_out is None:
            # Tier-1 overflowed context window or failed -> gracefully escalate straight to Tier-2
            with self._stats_lock:
                self.stats["tier1_overflow_escalated"] += 1.0
                self.stats["tier2_escalated"] += 1.0
            t2_out = self._call_tier2_predict(
                state,
                normalized_q,
                model_override=tier2_model,
                thinking_level_override=thinking_level,
                system_hint_override=system_hint,
                image_max_side_override=image_max_side,
                image_resolution_override=image_resolution,
            )
            self._inc_stat("total_cost_usd", float(t2_out.get("cost_usd", 0.0)))
            return self._merge_tier2(None, t2_out, normalized_q, blend_weight_override=tier2_blend_weight)

        thresh = float(escalation_threshold if escalation_threshold is not None else self.escalation_threshold)
        eff_frac = float(
            max_escalation_fraction if max_escalation_fraction is not None else self.max_escalation_fraction
        )
        top1_vals = [
            float(_extract_simplex(local_out["answers"][qid], qspec)[1].max())
            for qid, qspec in normalized_q.items()
        ]
        min_top1 = min(top1_vals) if top1_vals else 0.0
        any_review = any(
            local_out["answers"][qid].get("route") == "review"
            or len(local_out["answers"][qid].get("prediction_set") or []) > 1
            for qid in normalized_q
        )

        if min_top1 >= thresh and not any_review:
            self._record_online_local()
            self._inc_stat("local_resolved", 1.0)
            return self._finalize_local_only(local_out, normalized_q)

        # 3. Uncertain locally -> consult online sliding-window budget controller
        if not self._reserve_online_escalation_slot(eff_frac):
            with self._stats_lock:
                self.stats["local_resolved"] += 1.0
                self.stats["budget_capped_local"] += 1.0
            return self._finalize_local_only(local_out, normalized_q)

        self._inc_stat("tier2_escalated", 1.0)
        t2_out = self._call_tier2_predict(
            state,
            normalized_q,
            model_override=tier2_model,
            thinking_level_override=thinking_level,
            system_hint_override=system_hint,
            image_max_side_override=image_max_side,
            image_resolution_override=image_resolution,
        )
        self._inc_stat("total_cost_usd", float(t2_out.get("cost_usd", 0.0)))
        return self._merge_tier2(local_out, t2_out, normalized_q, blend_weight_override=tier2_blend_weight)

    @staticmethod
    def _local_clean_state(state: Union[str, Dict[str, Any], List[Any]]) -> Union[str, Dict[str, Any], List[Any]]:
        """Remove Tier-2-only precedent context before running 512/1024-token local encoders."""
        if not isinstance(state, dict) or "disjoint_domain_policy_precedents" not in state:
            return state
        return {k: v for k, v in state.items() if k != "disjoint_domain_policy_precedents"}

    def _run_tier2_pairs_with_optional_heavy(
        self,
        pairs: Sequence[Tuple[Union[str, Dict[str, Any], List[Any]], Dict[str, Dict[str, Any]]]],
        total_population_size: int,
        tier2_model: Optional[str] = None,
        thinking_level: Optional[str] = None,
        system_hint: Optional[str] = None,
        image_max_side: Optional[int] = None,
        image_resolution: Optional[str] = None,
        pack_size: int = 1,
        tier2_heavy_model: Optional[str] = None,
        heavy_thinking_level: Optional[str] = None,
        heavy_escalation_fraction: float = 0.0,
        heavy_threshold: float = 0.85,
        heavy_pack_size: Optional[int] = None,
        heavy_image_resolution: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Execute Stage-A Tier-2 calls concurrently (with optional multi-item `pack_size`), then Stage-B heavy."""
        from concurrent.futures import ThreadPoolExecutor

        if not pairs:
            return []
        workers = min(len(pairs), max(1, int(getattr(self.tier2_engine, "max_workers", 8))))
        eff_pack = max(1, int(pack_size))

        if eff_pack > 1 and hasattr(self.tier2_engine, "predict_packed_pairs") and len(pairs) > 1:
            stage_a = self.tier2_engine.predict_packed_pairs(
                pairs,
                pack_size=eff_pack,
                max_workers=workers,
                model_override=tier2_model,
                thinking_level_override=thinking_level,
                system_hint_override=system_hint,
                image_max_side_override=image_max_side,
                image_resolution_override=image_resolution,
            )
        elif workers <= 1:
            stage_a = [
                self._call_tier2_predict(
                    st,
                    qs,
                    model_override=tier2_model,
                    thinking_level_override=thinking_level,
                    system_hint_override=system_hint,
                    image_max_side_override=image_max_side,
                    image_resolution_override=image_resolution,
                )
                for st, qs in pairs
            ]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(
                        self._call_tier2_predict,
                        st,
                        qs,
                        model_override=tier2_model,
                        thinking_level_override=thinking_level,
                        system_hint_override=system_hint,
                        image_max_side_override=image_max_side,
                        image_resolution_override=image_resolution,
                    )
                    for st, qs in pairs
                ]
                stage_a = [f.result() for f in futs]

        if not tier2_heavy_model or heavy_escalation_fraction <= 0.0:
            return stage_a

        max_heavy_k = int(round(total_population_size * float(np.clip(heavy_escalation_fraction, 0.0, 1.0))))
        if max_heavy_k <= 0:
            return stage_a

        heavy_cands: List[Tuple[float, int]] = []
        for idx, (out_a, (_, qs)) in enumerate(zip(stage_a, pairs)):
            top1_vals = [
                float(_extract_simplex((out_a.get("answers") or {}).get(qid, {}), qspec)[1].max())
                for qid, qspec in qs.items()
            ]
            min_t1 = min(top1_vals) if top1_vals else 0.0
            if min_t1 < heavy_threshold:
                heavy_cands.append((_uncertainty_score_from_raw(out_a, qs), idx))

        heavy_cands.sort(key=lambda x: -x[0])
        heavy_idx = [idx for _, idx in heavy_cands[:max_heavy_k]]
        if not heavy_idx:
            return stage_a

        self._inc_stat("tier2_heavy_escalated", float(len(heavy_idx)))
        h_workers = min(len(heavy_idx), workers)
        eff_h_think = heavy_thinking_level if heavy_thinking_level is not None else thinking_level
        eff_h_pack = max(1, int(heavy_pack_size if heavy_pack_size is not None else eff_pack))
        eff_h_res = heavy_image_resolution if heavy_image_resolution is not None else image_resolution
        heavy_pairs = [pairs[i] for i in heavy_idx]

        if eff_h_pack > 1 and hasattr(self.tier2_engine, "predict_packed_pairs") and len(heavy_pairs) > 1:
            stage_b = self.tier2_engine.predict_packed_pairs(
                heavy_pairs,
                pack_size=eff_h_pack,
                max_workers=h_workers,
                model_override=tier2_heavy_model,
                thinking_level_override=eff_h_think,
                system_hint_override=system_hint,
                image_max_side_override=image_max_side,
                image_resolution_override=eff_h_res,
            )
        elif h_workers <= 1:
            stage_b = [
                self._call_tier2_predict(
                    pairs[i][0],
                    pairs[i][1],
                    model_override=tier2_heavy_model,
                    thinking_level_override=eff_h_think,
                    system_hint_override=system_hint,
                    image_max_side_override=image_max_side,
                    image_resolution_override=eff_h_res,
                )
                for i in heavy_idx
            ]
        else:
            with ThreadPoolExecutor(max_workers=h_workers) as pool:
                futs = [
                    pool.submit(
                        self._call_tier2_predict,
                        pairs[i][0],
                        pairs[i][1],
                        model_override=tier2_heavy_model,
                        thinking_level_override=eff_h_think,
                        system_hint_override=system_hint,
                        image_max_side_override=image_max_side,
                        image_resolution_override=eff_h_res,
                    )
                    for i in heavy_idx
                ]
                stage_b = [f.result() for f in futs]

        final_t2 = list(stage_a)
        for i_sub, out_b in zip(heavy_idx, stage_b):
            final_t2[i_sub] = self._blend_two_tier2(stage_a[i_sub], out_b, pairs[i_sub][1])
        return final_t2

    def predict_cases(
        self,
        case_pairs: Sequence[Tuple[Union[str, Dict[str, Any], List[Any]], Dict[str, Dict[str, Any]]]],
        force_tier2: bool = False,
        tier2_model: Optional[str] = None,
        thinking_level: Optional[str] = None,
        system_hint: Optional[str] = None,
        escalation_threshold: Optional[float] = None,
        max_escalation_fraction: Optional[float] = None,
        image_max_side: Optional[int] = None,
        image_resolution: Optional[str] = None,
        pack_size: int = 1,
        tier2_blend_weight: Optional[float] = None,
        tier2_heavy_model: Optional[str] = None,
        heavy_thinking_level: Optional[str] = None,
        heavy_escalation_fraction: float = 0.0,
        heavy_threshold: float = 0.85,
        heavy_pack_size: Optional[int] = None,
        heavy_image_resolution: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Execute heterogeneous `(state, questions)` cases with per-item multimodal partitioning & Knapsack Top-K budget."""
        if not case_pairs:
            return []
        norm_pairs = [
            (st, {qid: validate_question_spec(qid, q) for qid, q in qs.items()})
            for st, qs in case_pairs
        ]
        n = len(norm_pairs)
        self._inc_stat("total_cases", float(n))

        if force_tier2 or (self.local_laya is None and self.local_vega is None):
            mm_count = sum(1 for st, _ in norm_pairs if self._needs_multimodal_tier2(st))
            with self._stats_lock:
                self.stats["multimodal_routed"] += float(mm_count)
                self.stats["tier2_escalated"] += float(n)
            t2_outs = self._run_tier2_pairs_with_optional_heavy(
                norm_pairs,
                total_population_size=n,
                tier2_model=tier2_model,
                thinking_level=thinking_level,
                system_hint=system_hint,
                image_max_side=image_max_side,
                image_resolution=image_resolution,
                pack_size=pack_size,
                tier2_heavy_model=tier2_heavy_model,
                heavy_thinking_level=heavy_thinking_level,
                heavy_escalation_fraction=heavy_escalation_fraction,
                heavy_threshold=heavy_threshold,
                heavy_pack_size=heavy_pack_size,
                heavy_image_resolution=heavy_image_resolution,
            )
            merged: List[Dict[str, Any]] = []
            for (_, qs), t2 in zip(norm_pairs, t2_outs):
                self._inc_stat("total_cost_usd", float(t2.get("cost_usd", 0.0)))
                merged.append(self._merge_tier2(None, t2, qs, blend_weight_override=tier2_blend_weight))
            return merged

        # Partition per-item: unsupported multimodal items go directly to Tier-2; remaining items stay local!
        mm_indices: List[int] = []
        local_indices: List[int] = []
        for idx, (st, _) in enumerate(norm_pairs):
            if self._needs_multimodal_tier2(st):
                mm_indices.append(idx)
            else:
                local_indices.append(idx)

        results: List[Optional[Dict[str, Any]]] = [None] * n
        overflow_indices: List[int] = []
        local_outs_map: Dict[int, Dict[str, Any]] = {}

        for idx in local_indices:
            st, qs = norm_pairs[idx]
            loc = self._run_local_single(st, qs)
            if loc is None:
                overflow_indices.append(idx)
            else:
                local_outs_map[idx] = loc

        eff_frac = float(
            max_escalation_fraction if max_escalation_fraction is not None else self.max_escalation_fraction
        )
        eligible_local_ids = [idx for idx in local_indices if idx in local_outs_map]
        max_k = int(round(len(eligible_local_ids) * np.clip(eff_frac, 0.0, 1.0)))
        thresh = float(escalation_threshold if escalation_threshold is not None else self.escalation_threshold)

        candidates: List[Tuple[float, int]] = []
        for idx in eligible_local_ids:
            loc = local_outs_map[idx]
            qs = norm_pairs[idx][1]
            top1_vals = [
                float(_extract_simplex(loc["answers"][qid], qspec)[1].max())
                for qid, qspec in qs.items()
            ]
            min_top1 = min(top1_vals) if top1_vals else 0.0
            any_review = any(
                loc["answers"][qid].get("route") == "review"
                or len(loc["answers"][qid].get("prediction_set") or []) > 1
                for qid in qs
            )
            if min_top1 < thresh or any_review:
                candidates.append((_uncertainty_score_from_raw(loc, qs), idx))

        candidates.sort(key=lambda x: -x[0])
        uncertain_esc_indices = [idx for _, idx in candidates[:max_k]]
        uncertain_esc_set = set(uncertain_esc_indices)

        local_resolved_count = 0
        for idx in eligible_local_ids:
            if idx not in uncertain_esc_set:
                local_resolved_count += 1
                results[idx] = self._finalize_local_only(local_outs_map[idx], norm_pairs[idx][1])
        if local_resolved_count:
            self._inc_stat("local_resolved", float(local_resolved_count))

        all_t2_indices = mm_indices + overflow_indices + uncertain_esc_indices
        if all_t2_indices:
            with self._stats_lock:
                self.stats["multimodal_routed"] += float(len(mm_indices))
                self.stats["tier1_overflow_escalated"] += float(len(overflow_indices))
                self.stats["tier2_escalated"] += float(len(all_t2_indices))
            esc_pairs = [norm_pairs[i] for i in all_t2_indices]
            t2_outs = self._run_tier2_pairs_with_optional_heavy(
                esc_pairs,
                total_population_size=n,
                tier2_model=tier2_model,
                thinking_level=thinking_level,
                system_hint=system_hint,
                image_max_side=image_max_side,
                image_resolution=image_resolution,
                pack_size=pack_size,
                tier2_heavy_model=tier2_heavy_model,
                heavy_thinking_level=heavy_thinking_level,
                heavy_escalation_fraction=heavy_escalation_fraction,
                heavy_threshold=heavy_threshold,
                heavy_pack_size=heavy_pack_size,
                heavy_image_resolution=heavy_image_resolution,
            )
            for orig_idx, t2 in zip(all_t2_indices, t2_outs):
                self._inc_stat("total_cost_usd", float(t2.get("cost_usd", 0.0)))
                loc_for_merge = local_outs_map.get(orig_idx)
                results[orig_idx] = self._merge_tier2(
                    loc_for_merge,
                    t2,
                    norm_pairs[orig_idx][1],
                    blend_weight_override=tier2_blend_weight,
                )

        return [r for r in results if r is not None]

    def predict_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        questions: Dict[str, Dict[str, Any]],
        force_tier2: bool = False,
        tier2_model: Optional[str] = None,
        thinking_level: Optional[str] = None,
        system_hint: Optional[str] = None,
        escalation_threshold: Optional[float] = None,
        max_escalation_fraction: Optional[float] = None,
        image_max_side: Optional[int] = None,
        image_resolution: Optional[str] = None,
        pack_size: int = 1,
        tier2_blend_weight: Optional[float] = None,
        tier2_heavy_model: Optional[str] = None,
        heavy_thinking_level: Optional[str] = None,
        heavy_escalation_fraction: float = 0.0,
        heavy_threshold: float = 0.85,
        heavy_pack_size: Optional[int] = None,
        heavy_image_resolution: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Batched local GPU inference with per-item multimodal partitioning & Knapsack Top-K escalation."""
        if not states:
            return []
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        n = len(states)
        self._inc_stat("total_cases", float(n))

        # Direct Tier-2 batch only if forced or no local engines exist
        if force_tier2 or (self.local_laya is None and self.local_vega is None):
            mm_count = sum(1 for s in states if self._needs_multimodal_tier2(s))
            with self._stats_lock:
                self.stats["multimodal_routed"] += float(mm_count)
                self.stats["tier2_escalated"] += float(n)
            t2_outs = self._run_tier2_pairs_with_optional_heavy(
                [(s, normalized_q) for s in states],
                total_population_size=n,
                tier2_model=tier2_model,
                thinking_level=thinking_level,
                system_hint=system_hint,
                image_max_side=image_max_side,
                image_resolution=image_resolution,
                pack_size=pack_size,
                tier2_heavy_model=tier2_heavy_model,
                heavy_thinking_level=heavy_thinking_level,
                heavy_escalation_fraction=heavy_escalation_fraction,
                heavy_threshold=heavy_threshold,
                heavy_pack_size=heavy_pack_size,
                heavy_image_resolution=heavy_image_resolution,
            )
            merged: List[Dict[str, Any]] = []
            for t2 in t2_outs:
                self._inc_stat("total_cost_usd", float(t2.get("cost_usd", 0.0)))
                merged.append(self._merge_tier2(None, t2, normalized_q, blend_weight_override=tier2_blend_weight))
            return merged

        # Per-item partitioning: 1 multimodal item NEVER forces text-only items to cloud Tier-2!
        mm_indices: List[int] = []
        local_indices: List[int] = []
        for idx, s in enumerate(states):
            if self._needs_multimodal_tier2(s):
                mm_indices.append(idx)
            else:
                local_indices.append(idx)

        results: List[Optional[Dict[str, Any]]] = [None] * n
        local_outs_map: Dict[int, Dict[str, Any]] = {}
        overflow_indices: List[int] = []

        if local_indices:
            local_batch_res = self._run_local_subset_batch([states[i] for i in local_indices], normalized_q)
            for idx, loc in zip(local_indices, local_batch_res):
                if loc is None:
                    overflow_indices.append(idx)
                else:
                    local_outs_map[idx] = loc

        eff_frac = float(
            max_escalation_fraction if max_escalation_fraction is not None else self.max_escalation_fraction
        )
        eligible_local_ids = [idx for idx in local_indices if idx in local_outs_map]
        max_k = int(round(len(eligible_local_ids) * np.clip(eff_frac, 0.0, 1.0)))
        thresh = float(escalation_threshold if escalation_threshold is not None else self.escalation_threshold)

        # Rank local candidates that fail confidence / conformal check by uncertainty score
        candidates: List[Tuple[float, int]] = []
        for idx in eligible_local_ids:
            loc = local_outs_map[idx]
            top1_vals = [
                float(_extract_simplex(loc["answers"][qid], qspec)[1].max())
                for qid, qspec in normalized_q.items()
            ]
            min_top1 = min(top1_vals) if top1_vals else 0.0
            any_review = any(
                loc["answers"][qid].get("route") == "review"
                or len(loc["answers"][qid].get("prediction_set") or []) > 1
                for qid in normalized_q
            )
            if min_top1 < thresh or any_review:
                unc = _uncertainty_score_from_raw(loc, normalized_q)
                candidates.append((unc, idx))

        candidates.sort(key=lambda x: -x[0])
        uncertain_esc_indices = [idx for _, idx in candidates[:max_k]]
        uncertain_esc_set = set(uncertain_esc_indices)

        local_resolved_count = 0
        for idx in eligible_local_ids:
            if idx not in uncertain_esc_set:
                local_resolved_count += 1
                results[idx] = self._finalize_local_only(local_outs_map[idx], normalized_q)
        if local_resolved_count:
            self._inc_stat("local_resolved", float(local_resolved_count))

        all_t2_indices = mm_indices + overflow_indices + uncertain_esc_indices
        if all_t2_indices:
            with self._stats_lock:
                self.stats["multimodal_routed"] += float(len(mm_indices))
                self.stats["tier1_overflow_escalated"] += float(len(overflow_indices))
                self.stats["tier2_escalated"] += float(len(all_t2_indices))
            esc_pairs = [(states[i], normalized_q) for i in all_t2_indices]
            t2_outs = self._run_tier2_pairs_with_optional_heavy(
                esc_pairs,
                total_population_size=n,
                tier2_model=tier2_model,
                thinking_level=thinking_level,
                system_hint=system_hint,
                image_max_side=image_max_side,
                image_resolution=image_resolution,
                pack_size=pack_size,
                tier2_heavy_model=tier2_heavy_model,
                heavy_thinking_level=heavy_thinking_level,
                heavy_escalation_fraction=heavy_escalation_fraction,
                heavy_threshold=heavy_threshold,
                heavy_pack_size=heavy_pack_size,
                heavy_image_resolution=heavy_image_resolution,
            )
            for orig_idx, t2 in zip(all_t2_indices, t2_outs):
                self._inc_stat("total_cost_usd", float(t2.get("cost_usd", 0.0)))
                loc_for_merge = local_outs_map.get(orig_idx)
                results[orig_idx] = self._merge_tier2(
                    loc_for_merge,
                    t2,
                    normalized_q,
                    blend_weight_override=tier2_blend_weight,
                )

        return [r for r in results if r is not None]

    # -----------------------------------------------------------------------
    # Productized Few-Shot Local Adaptation (`adapt`, `save_adapter`, `load_adapter`)
    # -----------------------------------------------------------------------

    def adapt(
        self,
        labeled_examples: Sequence[Mapping[str, Any]],
        questions: Dict[str, Dict[str, Any]],
        *,
        fit_ttt: bool = True,
        fit_multipliers: bool = True,
        fit_temperature: bool = True,
        scope: str = "local",
        l2_shrinkage: float = 0.01,
        save_path: Optional[Union[str, Path]] = None,
        ttt_save_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Adapt local decision heads & post-hoc calibration on few-shot labeled examples ($0 cloud cost).

        Args:
            labeled_examples: Sequence of dicts containing `"state"` and either
                `"expected": {qid: gold_label}` (or `"labels": {...}`, or `"label": gold`
                when `questions` has a single question).
            questions: Typed decision question specifications.
            fit_ttt: If True and a local engine exposes `fit_ttt` (e.g. `VegaBackend`),
                fit TTT heads on `labeled_examples`.
            fit_multipliers: If True, fit per-question `ClassMultiplierOptimizer` for Macro-F1.
            fit_temperature: If True, fit a post-hoc `TemperatureScaler` for ECE calibration.
            scope: Where fitted multipliers/calibrator apply (`"local"`, `"tier2"`, or `"both"`).
            l2_shrinkage: L2 penalty toward uniform multipliers `1.0`.
            save_path: Optional JSON path to persist the resulting adapter bundle.
            ttt_save_dir: Optional directory path to persist Vega TTT weights.
        """
        if scope not in ("local", "tier2", "both"):
            raise ValueError(f"Unknown scope '{scope}'; expected 'local', 'tier2', or 'both'")

        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        qids = list(normalized_q.keys())

        rows: List[Tuple[Any, Dict[str, Any]]] = []
        for ex in labeled_examples:
            if "state" not in ex:
                raise ValueError("Each labeled example must contain a 'state' key")
            exp_raw = ex.get("expected")
            if exp_raw is None:
                exp_raw = ex.get("labels")
            if exp_raw is None and "label" in ex and len(qids) == 1:
                exp_raw = {qids[0]: ex["label"]}
            if not isinstance(exp_raw, Mapping):
                raise ValueError(
                    "Each labeled example must contain 'expected' (dict mapping qid -> gold label) "
                    "or 'label' for single-question adaptation"
                )
            rows.append((ex["state"], dict(exp_raw)))

        if not rows:
            return {
                "num_examples": 0,
                "fitted_questions": [],
                "ttt_fitted": False,
                "ttt_heads": [],
                "class_multipliers": {},
                "temperature_scaler": None,
                "scope": scope,
                "metrics": {},
            }

        # 1. Optional Vega / local TTT head fitting
        ttt_fitted = False
        ttt_heads: List[str] = []
        if fit_ttt:
            ttt_rows = [{"state": st, "expected": exp} for st, exp in rows]
            for eng in (self.local_vega, self.local_laya):
                if eng is not None and hasattr(eng, "fit_ttt"):
                    eng.fit_ttt(ttt_rows, normalized_q, save_dir=ttt_save_dir)
                    ttt_fitted = True
                    ttt_heads = list(getattr(eng, "fitted_heads", []))
                    if ttt_save_dir is not None:
                        self._ttt_calibration_dir = str(Path(ttt_save_dir))
                    break

        # 2. Collect local predictions over all labeled examples ($0 cloud cost)
        states_list = [st for st, _ in rows]
        if self.local_laya is not None or self.local_vega is not None:
            raw_outs = self._run_local_subset_batch(states_list, normalized_q)
        else:
            raw_outs = [self._call_tier2_predict(st, normalized_q) for st in states_list]

        per_q_probs: Dict[str, List[np.ndarray]] = {qid: [] for qid in qids}
        per_q_golds: Dict[str, List[int]] = {qid: [] for qid in qids}
        pooled_probs_after_mult: List[np.ndarray] = []
        pooled_golds: List[int] = []
        pooled_buckets: List[str] = []

        for out, (_, exp) in zip(raw_outs, rows):
            if out is None:
                continue
            ans_map = out.get("answers") or {}
            for qid, qspec in normalized_q.items():
                if qid not in exp or qid not in ans_map:
                    continue
                labels, probs = _extract_simplex(ans_map[qid], qspec)
                gold_idx = _resolve_gold_index(exp[qid], labels, qspec["type"])
                if gold_idx is None:
                    continue
                per_q_probs[qid].append(probs)
                per_q_golds[qid].append(gold_idx)

        fitted_qids: List[str] = []
        fitted_mult_summary: Dict[str, List[float]] = {}
        metrics_by_q: Dict[str, Dict[str, float]] = {}

        # 3. Fit per-question ClassMultiplierOptimizer
        for qid, qspec in normalized_q.items():
            plist = per_q_probs[qid]
            glist = per_q_golds[qid]
            if not plist:
                continue
            labels = _canonical_labels_for_qspec(qspec)
            k = len(labels)
            self._adapter_labels[qid] = labels

            raw_preds = [int(np.argmax(p)) for p in plist]
            raw_acc = accuracy_score(glist, raw_preds)
            raw_f1 = macro_f1_score(glist, raw_preds, labels=list(range(k)))

            if fit_multipliers and len(plist) >= 2 and k >= 2:
                opt = ClassMultiplierOptimizer(num_classes=k, l2_shrinkage=l2_shrinkage).fit(plist, glist)
                self.register_class_optimizer(qid, opt, scope=scope)
                adj_plist = [opt.apply(p) for p in plist]
                fitted_qids.append(qid)
                fitted_mult_summary[qid] = [round(float(x), 6) for x in opt.multipliers]
            else:
                adj_plist = plist

            adj_preds = [int(np.argmax(p)) for p in adj_plist]
            adj_acc = accuracy_score(glist, adj_preds)
            adj_f1 = macro_f1_score(glist, adj_preds, labels=list(range(k)))
            bkey = bucket_key_for_question(qspec["type"], k)
            for p_adj, g in zip(adj_plist, glist):
                pooled_probs_after_mult.append(p_adj)
                pooled_golds.append(g)
                pooled_buckets.append(bkey)

            metrics_by_q[qid] = {
                "samples": float(len(plist)),
                "before_accuracy": round(raw_acc, 4),
                "after_accuracy": round(adj_acc, 4),
                "before_macro_f1": round(raw_f1, 4),
                "after_macro_f1": round(adj_f1, 4),
            }

        # 4. Fit pooled post-hoc TemperatureScaler
        scaler_dict: Optional[Dict[str, Any]] = None
        if fit_temperature and len(pooled_probs_after_mult) >= 5:
            raw_top1 = [float(np.max(p)) for p in pooled_probs_after_mult]
            corr = [1.0 if int(np.argmax(p)) == g else 0.0 for p, g in zip(pooled_probs_after_mult, pooled_golds)]
            before_ece = top1_ece(raw_top1, corr)

            scaler = TemperatureScaler().fit(pooled_probs_after_mult, pooled_golds, buckets=pooled_buckets)
            if scope in ("local", "both"):
                self.temperature_scaler = scaler
            if scope in ("tier2", "both"):
                self.tier2_temperature_scaler = scaler

            cal_top1 = [
                float(np.max(rescale_probabilities(p, scaler.bucket_temperatures.get(b, scaler.global_temperature))))
                for p, b in zip(pooled_probs_after_mult, pooled_buckets)
            ]
            after_ece = top1_ece(cal_top1, corr)
            scaler_dict = scaler.to_dict()
            metrics_by_q["_calibration"] = {
                "before_top1_ece": round(before_ece, 4),
                "after_top1_ece": round(after_ece, 4),
                "global_temperature": round(scaler.global_temperature, 4),
            }

        if save_path is not None:
            self.save_adapter(save_path)

        return {
            "num_examples": len(rows),
            "fitted_questions": sorted(set(fitted_qids)),
            "ttt_fitted": ttt_fitted,
            "ttt_heads": ttt_heads,
            "class_multipliers": fitted_mult_summary,
            "temperature_scaler": scaler_dict,
            "scope": scope,
            "metrics": metrics_by_q,
        }

    @staticmethod
    def _serialize_scaler(scaler: Optional[TemperatureScaler]) -> Optional[Dict[str, Any]]:
        if scaler is None:
            return None
        return {
            "global_temperature": float(scaler.global_temperature),
            "bucket_temperatures": {str(k): float(v) for k, v in scaler.bucket_temperatures.items()},
            "min_bucket_samples": int(scaler.min_bucket_samples),
            "l2_prior_strength": float(scaler.l2_prior_strength),
        }

    @staticmethod
    def _deserialize_scaler(data: Optional[Mapping[str, Any]]) -> Optional[TemperatureScaler]:
        if not data:
            return None
        return TemperatureScaler(
            global_temperature=float(data.get("global_temperature", 1.0)),
            bucket_temperatures={str(k): float(v) for k, v in (data.get("bucket_temperatures") or {}).items()},
            min_bucket_samples=int(data.get("min_bucket_samples", 25)),
            l2_prior_strength=float(data.get("l2_prior_strength", 1.5)),
        )

    def save_adapter(self, path: Union[str, Path]) -> Path:
        """Persist fitted class multipliers, temperature scalers, and TTT metadata to a JSON bundle."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle: Dict[str, Any] = {
            "format_version": 1,
            "model_id": self.model_id,
            "local_class_optimizers": {
                qid: {
                    "num_classes": int(opt.num_classes),
                    "l2_shrinkage": float(opt.l2_shrinkage),
                    "multipliers": [float(x) for x in opt.multipliers],
                    "labels": list(self._adapter_labels.get(qid, [])),
                }
                for qid, opt in self.class_optimizers.items()
            },
            "tier2_class_optimizers": {
                qid: {
                    "num_classes": int(opt.num_classes),
                    "l2_shrinkage": float(opt.l2_shrinkage),
                    "multipliers": [float(x) for x in opt.multipliers],
                    "labels": list(self._adapter_labels.get(qid, [])),
                }
                for qid, opt in self.tier2_class_optimizers.items()
            },
            "temperature_scaler": self._serialize_scaler(self.temperature_scaler),
            "tier2_temperature_scaler": self._serialize_scaler(self.tier2_temperature_scaler),
            "ttt_calibration_dir": self._ttt_calibration_dir,
        }
        target.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def load_adapter(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Load a JSON adapter bundle saved by `save_adapter` and restore optimizers & scalers."""
        src = Path(path).expanduser()
        bundle = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(bundle, Mapping):
            raise ValueError(f"Invalid adapter bundle at '{src}': expected JSON object")

        self.class_optimizers.clear()
        for qid, cfg in (bundle.get("local_class_optimizers") or {}).items():
            opt = ClassMultiplierOptimizer(
                num_classes=int(cfg["num_classes"]),
                l2_shrinkage=float(cfg.get("l2_shrinkage", 0.01)),
            )
            opt.multipliers = np.asarray(cfg["multipliers"], dtype=np.float64)
            self.class_optimizers[str(qid)] = opt
            if cfg.get("labels"):
                self._adapter_labels[str(qid)] = [str(x) for x in cfg["labels"]]

        self.tier2_class_optimizers.clear()
        for qid, cfg in (bundle.get("tier2_class_optimizers") or {}).items():
            opt = ClassMultiplierOptimizer(
                num_classes=int(cfg["num_classes"]),
                l2_shrinkage=float(cfg.get("l2_shrinkage", 0.01)),
            )
            opt.multipliers = np.asarray(cfg["multipliers"], dtype=np.float64)
            self.tier2_class_optimizers[str(qid)] = opt
            if cfg.get("labels"):
                self._adapter_labels[str(qid)] = [str(x) for x in cfg["labels"]]

        self.temperature_scaler = self._deserialize_scaler(bundle.get("temperature_scaler"))
        self.tier2_temperature_scaler = self._deserialize_scaler(bundle.get("tier2_temperature_scaler"))

        ttt_dir = bundle.get("ttt_calibration_dir")
        self._ttt_calibration_dir = str(ttt_dir) if ttt_dir else None
        if self._ttt_calibration_dir and Path(self._ttt_calibration_dir).exists():
            if self.local_vega is not None and hasattr(self.local_vega, "load_calibration"):
                self.local_vega.load_calibration(self._ttt_calibration_dir)

        return dict(bundle)
