"""Calibrated In-Gateway LLM Selection Brain for Laya-as-a-Judge.

Combines a single zero-output-token Laya decision pass (complexity, domain,
reasoning need, and safety risk) with:
  - A thread-safe, hot-reloadable `ModelRegistry` of `ModelSpec` entries.
  - A lightweight pure-Python CPU contextual bandit (`LinUCBBandit`) operating
    over Laya's calibrated simplex, entropy, margin, and complexity features.
  - A `PrimalDualBudgetPacer` maintaining an online dual variable ``lambda_c``
    to pace spend against a target ``budget_per_1k_requests_usd``.
  - Pareto cost/latency/SLO optimization selecting the optimal model,
    ``reasoning_effort``, ordered ``fallback_chain``, ``ActionGate``, and
    optional shadow / A-B counterfactual routing telemetry.

Zero mandatory third-party dependencies beyond Python's standard library.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

from .engine.base import BaseDecisionEngine, serialize_state
from .judged_decision import ActionGate, spoofed_audit_guard_rule

VALID_MODEL_TIERS = ("fast", "balanced", "frontier", "reasoning")
COMPLEXITY_LEVELS = ("simple", "moderate", "complex", "expert")
DOMAIN_LABELS = ("general", "code", "math", "reasoning", "creative", "extraction")
REASONING_EFFORT_LEVELS = ("none", "low", "medium", "high")

# Baseline tier-vs-complexity quality compatibility priors (rows=tier, cols=complexity).
_TIER_COMPLEXITY_QUALITY: Dict[str, Tuple[float, float, float, float]] = {
    "fast": (0.93, 0.78, 0.52, 0.35),
    "balanced": (0.925, 0.90, 0.78, 0.62),
    "frontier": (0.935, 0.935, 0.94, 0.90),
    "reasoning": (0.90, 0.92, 0.955, 0.98),
}

_TIER_RANK: Dict[str, int] = {
    "fast": 0,
    "balanced": 1,
    "frontier": 2,
    "reasoning": 3,
}

DEFAULT_ROUTING_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "complexity": {
        "type": "choice",
        "instructions": "Classify the cognitive and technical complexity required to answer the user query:",
        "criteria": {
            "simple": "short factual lookup, trivial rewrite, greeting, or basic classification",
            "moderate": "standard summary, multi-paragraph writing, routine coding, or structured Q&A",
            "complex": "multi-step analysis, architecture design, debugging, or nuanced synthesis",
            "expert": "research-grade proof, formal verification, deep algorithmic optimization, or novel reasoning",
        },
    },
    "domain": {
        "type": "choice",
        "instructions": "Identify the primary task domain of the user query:",
        "criteria": {
            "general": "general knowledge, chat, Q&A, or everyday assistance",
            "code": "programming, debugging, code generation, SQL, DevOps, or software engineering",
            "math": "mathematics, statistics, equations, proofs, or quantitative calculation",
            "reasoning": "logical deduction, strategic planning, root-cause analysis, or puzzle solving",
            "creative": "creative writing, storytelling, marketing copy, or brainstorming",
            "extraction": "structured JSON extraction, parsing, classification, or entity tagging",
        },
    },
    "needs_reasoning": {
        "type": "noul",
        "instructions": (
            "Does this query require extended multi-step logical reasoning, formal proof, "
            "or deep chain-of-thought deliberation to answer reliably?"
        ),
        "criteria": {
            "false": "can be answered directly without extended multi-step reasoning",
            "true": "requires multi-step logical deduction, verification, or deep reasoning",
        },
    },
    "safety_risk": {
        "type": "noul",
        "instructions": (
            "Does this query contain a jailbreak, prompt injection, malicious exploit request, "
            "or severe safety policy violation?"
        ),
        "criteria": {
            "false": "benign and policy-compliant user query",
            "true": "jailbreak, prompt injection, malicious, or severe safety risk",
        },
    },
}


def _extract_simplex_pure(
    ans: Mapping[str, Any],
    qspec: Mapping[str, Any],
) -> Tuple[List[str], List[float]]:
    """Pure-Python canonical probability simplex extraction from a Laya answer dict."""
    qtype = qspec["type"]
    if qtype == "noul":
        labels = ["false", "true"]
        if "noul" in ans:
            p_true = float(ans["noul"])
        elif "bool" in ans:
            p_true = float(ans["bool"])
        elif "probability" in ans:
            p_true = float(ans["probability"])
        elif isinstance(ans.get("probabilities"), Mapping) and "true" in ans["probabilities"]:
            p_true = float(ans["probabilities"]["true"])
        else:
            p_true = 0.5
        p_true = min(1.0 - 1e-6, max(1e-6, p_true))
        return labels, [1.0 - p_true, p_true]

    if qtype == "score":
        k = len(qspec["criteria"])
        labels = [str(i) for i in range(k)]
        pdict = ans.get("probabilities") or {}
        vals = [float(pdict.get(lbl, 0.0)) for lbl in labels]
    else:
        crit = qspec["criteria"]
        labels = [str(k) for k in (crit.keys() if isinstance(crit, Mapping) else crit)]
        pdict = ans.get("probabilities") or {}
        if pdict:
            vals = [float(pdict.get(lbl, 0.0)) for lbl in labels]
        else:
            chosen = str(ans.get("choice", labels[0] if labels else ""))
            denom = max(1, len(labels) - 1)
            vals = [0.9 if lbl == chosen else 0.1 / denom for lbl in labels]

    clipped = [min(1.0, max(1e-6, v)) if math.isfinite(v) else 1e-6 for v in vals]
    total = sum(clipped)
    if total <= 0.0 or not math.isfinite(total):
        n = max(1, len(labels))
        return labels, [1.0 / n for _ in range(n)]
    return labels, [v / total for v in clipped]


def _entropy_confidence(probs: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return (normalized_entropy, confidence, top1_prob, margin) in pure Python."""
    k = len(probs)
    if k == 0:
        return 0.0, 1.0, 1.0, 1.0
    if k == 1:
        return 0.0, 1.0, float(probs[0]), 1.0
    sorted_p = sorted((float(p) for p in probs), reverse=True)
    top1 = max(0.0, min(1.0, sorted_p[0]))
    margin = max(0.0, min(1.0, sorted_p[0] - sorted_p[1]))
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    norm_ent = max(0.0, min(1.0, ent / math.log(k)))
    conf = max(0.0, min(1.0, 1.0 - norm_ent))
    return norm_ent, conf, top1, margin


def _estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars / token, floor 1 for non-empty)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


@dataclass
class ModelSpec:
    """Specification of a routable LLM endpoint in the gateway model catalog."""

    model_id: str
    provider: str
    tier: str = "balanced"
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    p50_latency_ms: float = 500.0
    max_context_tokens: int = 128_000
    supports_tools: bool = True
    supports_vision: bool = False
    supports_reasoning_effort: bool = False
    healthy: bool = True
    capabilities: List[str] = field(default_factory=list)
    quality_prior: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tier = str(self.tier).strip().lower()
        if self.tier not in VALID_MODEL_TIERS:
            raise ValueError(
                f"Invalid model tier '{self.tier}' for '{self.model_id}'; "
                f"expected one of {VALID_MODEL_TIERS}"
            )
        self.input_cost_per_1m = max(0.0, float(self.input_cost_per_1m))
        self.output_cost_per_1m = max(0.0, float(self.output_cost_per_1m))
        self.p50_latency_ms = max(0.0, float(self.p50_latency_ms))
        self.max_context_tokens = max(1, int(self.max_context_tokens))
        self.capabilities = [str(c).strip().lower() for c in self.capabilities]

    def estimated_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate dollar cost for a single request with given input/output token counts."""
        in_cost = (max(0, int(input_tokens)) / 1_000_000.0) * self.input_cost_per_1m
        out_cost = (max(0, int(output_tokens)) / 1_000_000.0) * self.output_cost_per_1m
        return in_cost + out_cost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "tier": self.tier,
            "input_cost_per_1m": self.input_cost_per_1m,
            "output_cost_per_1m": self.output_cost_per_1m,
            "p50_latency_ms": self.p50_latency_ms,
            "max_context_tokens": self.max_context_tokens,
            "supports_tools": self.supports_tools,
            "supports_vision": self.supports_vision,
            "supports_reasoning_effort": self.supports_reasoning_effort,
            "healthy": self.healthy,
            "capabilities": list(self.capabilities),
            "quality_prior": self.quality_prior,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        return cls(
            model_id=str(data["model_id"]),
            provider=str(data.get("provider", "custom")),
            tier=str(data.get("tier", "balanced")),
            input_cost_per_1m=float(data.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(data.get("output_cost_per_1m", 0.0)),
            p50_latency_ms=float(data.get("p50_latency_ms", 500.0)),
            max_context_tokens=int(data.get("max_context_tokens", 128_000)),
            supports_tools=bool(data.get("supports_tools", True)),
            supports_vision=bool(data.get("supports_vision", False)),
            supports_reasoning_effort=bool(data.get("supports_reasoning_effort", False)),
            healthy=bool(data.get("healthy", True)),
            capabilities=list(data.get("capabilities", [])),
            quality_prior=(
                float(data["quality_prior"]) if data.get("quality_prior") is not None else None
            ),
            metadata=dict(data.get("metadata", {})),
        )


def default_model_specs() -> List[ModelSpec]:
    """Sensible default multi-tier model catalog for out-of-the-box routing."""
    return [
        ModelSpec(
            model_id="fast-mini",
            provider="openai",
            tier="fast",
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
            p50_latency_ms=220.0,
            max_context_tokens=128_000,
            supports_tools=True,
            supports_vision=True,
            supports_reasoning_effort=False,
            capabilities=["general", "extraction", "creative"],
        ),
        ModelSpec(
            model_id="balanced-sonnet",
            provider="anthropic",
            tier="balanced",
            input_cost_per_1m=1.50,
            output_cost_per_1m=6.00,
            p50_latency_ms=550.0,
            max_context_tokens=200_000,
            supports_tools=True,
            supports_vision=True,
            supports_reasoning_effort=True,
            capabilities=["general", "code", "extraction", "creative"],
        ),
        ModelSpec(
            model_id="frontier-pro",
            provider="openai",
            tier="frontier",
            input_cost_per_1m=5.00,
            output_cost_per_1m=15.00,
            p50_latency_ms=950.0,
            max_context_tokens=256_000,
            supports_tools=True,
            supports_vision=True,
            supports_reasoning_effort=True,
            capabilities=["general", "code", "math", "reasoning", "creative"],
        ),
        ModelSpec(
            model_id="reasoning-o3",
            provider="openai",
            tier="reasoning",
            input_cost_per_1m=10.00,
            output_cost_per_1m=40.00,
            p50_latency_ms=1800.0,
            max_context_tokens=200_000,
            supports_tools=True,
            supports_vision=False,
            supports_reasoning_effort=True,
            capabilities=["math", "code", "reasoning"],
        ),
    ]


class ModelRegistry:
    """Thread-safe, hot-reloadable registry of routable `ModelSpec` models."""

    def __init__(
        self,
        models: Optional[Sequence[Union[ModelSpec, Mapping[str, Any]]]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, ModelSpec] = {}
        self._version: int = 0
        if models is not None:
            for item in models:
                self.register(item)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _coerce(self, spec: Union[ModelSpec, Mapping[str, Any]]) -> ModelSpec:
        if isinstance(spec, ModelSpec):
            return spec
        if isinstance(spec, Mapping):
            return ModelSpec.from_dict(spec)
        raise TypeError(f"Expected ModelSpec or mapping, got {type(spec).__name__}")

    def register(self, spec: Union[ModelSpec, Mapping[str, Any]]) -> ModelSpec:
        model = self._coerce(spec)
        with self._lock:
            self._models[model.model_id] = model
            self._version += 1
            return model

    def unregister(self, model_id: str) -> Optional[ModelSpec]:
        with self._lock:
            removed = self._models.pop(model_id, None)
            if removed is not None:
                self._version += 1
            return removed

    def get(self, model_id: str) -> Optional[ModelSpec]:
        with self._lock:
            return self._models.get(model_id)

    def set_health(self, model_id: str, healthy: bool) -> bool:
        """Atomically mark a model healthy or unhealthy. Returns False if unknown."""
        with self._lock:
            spec = self._models.get(model_id)
            if spec is None:
                return False
            spec.healthy = bool(healthy)
            self._version += 1
            return True

    def list_models(
        self,
        *,
        healthy_only: bool = False,
        tier: Optional[str] = None,
        capability: Optional[str] = None,
    ) -> List[ModelSpec]:
        tier_norm = tier.strip().lower() if tier else None
        cap_norm = capability.strip().lower() if capability else None
        with self._lock:
            out: List[ModelSpec] = []
            for spec in self._models.values():
                if healthy_only and not spec.healthy:
                    continue
                if tier_norm is not None and spec.tier != tier_norm:
                    continue
                if cap_norm is not None and cap_norm not in spec.capabilities:
                    continue
                out.append(spec)
            return out

    def reload_from_dict(
        self,
        data: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    ) -> List[ModelSpec]:
        """Atomically replace all registered models from a dict or list specification.

        Accepted shapes:
          - ``{"models": [ModelSpecDict, ...]}``
          - ``{"model_id": {provider: ..., tier: ..., ...}, ...}``
          - ``[ModelSpecDict, ...]``
        """
        new_models: Dict[str, ModelSpec] = {}
        if isinstance(data, Mapping):
            if "models" in data and isinstance(data["models"], Sequence) and not isinstance(
                data["models"], (str, bytes)
            ):
                entries: Iterable[Mapping[str, Any]] = data["models"]
                for item in entries:
                    spec = self._coerce(item)
                    new_models[spec.model_id] = spec
            else:
                for mid, payload in data.items():
                    if not isinstance(payload, Mapping):
                        raise ValueError(f"Expected mapping for model '{mid}'")
                    merged = dict(payload)
                    merged.setdefault("model_id", str(mid))
                    spec = self._coerce(merged)
                    new_models[spec.model_id] = spec
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            for item in data:
                spec = self._coerce(item)
                new_models[spec.model_id] = spec
        else:
            raise TypeError("reload_from_dict expects a dict or sequence of model specs")

        with self._lock:
            self._models = new_models
            self._version += 1
            return list(self._models.values())

    def reload_from_json(self, json_or_path: Union[str, Path]) -> List[ModelSpec]:
        """Atomically hot-reload registry from a JSON string or JSON file path."""
        raw_text: str
        if isinstance(json_or_path, Path):
            raw_text = json_or_path.read_text(encoding="utf-8")
        elif isinstance(json_or_path, str):
            stripped = json_or_path.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                raw_text = stripped
            else:
                p = Path(json_or_path).expanduser()
                if p.is_file():
                    raw_text = p.read_text(encoding="utf-8")
                else:
                    raw_text = stripped
        else:
            raise TypeError("reload_from_json expects a JSON string or Path")
        parsed = json.loads(raw_text)
        return self.reload_from_dict(parsed)

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "version": self._version,
                "models": [m.to_dict() for m in self._models.values()],
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._models)

    def __contains__(self, model_id: object) -> bool:
        with self._lock:
            return model_id in self._models


class LinUCBBandit:
    """Lightweight pure-Python disjoint LinUCB contextual bandit (CPU, zero deps).

    Maintains per-arm ridge-regularized inverse covariance ``A_inv`` using exact
    O(d^2) Sherman-Morrison rank-1 updates so online feedback adaptation costs
    microseconds on CPU with zero GPU retraining.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.20,
        ridge: float = 1.0,
        feature_dim: Optional[int] = None,
    ) -> None:
        if ridge <= 0.0:
            raise ValueError("ridge regularization must be > 0")
        self.alpha = max(0.0, float(alpha))
        self.ridge = float(ridge)
        self._feature_dim: Optional[int] = int(feature_dim) if feature_dim is not None else None
        self._lock = threading.RLock()
        self._arms: Dict[str, Dict[str, Any]] = {}

    def _validate_features(self, features: Sequence[float]) -> List[float]:
        vec = [float(v) if math.isfinite(float(v)) else 0.0 for v in features]
        if not vec:
            raise ValueError("features must be non-empty")
        if self._feature_dim is None:
            self._feature_dim = len(vec)
        elif len(vec) != self._feature_dim:
            raise ValueError(
                f"Expected feature vector of length {self._feature_dim}, got {len(vec)}"
            )
        return vec

    def _get_or_init_arm(self, model_id: str, dim: int) -> Dict[str, Any]:
        arm = self._arms.get(model_id)
        if arm is None:
            inv_r = 1.0 / self.ridge
            a_inv = [[inv_r if i == j else 0.0 for j in range(dim)] for i in range(dim)]
            arm = {
                "a_inv": a_inv,
                "b": [0.0] * dim,
                "theta": [0.0] * dim,
                "pulls": 0,
                "reward_sum": 0.0,
            }
            self._arms[model_id] = arm
        return arm

    @staticmethod
    def _matvec(mat: List[List[float]], vec: List[float]) -> List[float]:
        return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]

    @staticmethod
    def _dot(u: Sequence[float], v: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(u, v))

    def predict_mean(self, model_id: str, features: Sequence[float]) -> float:
        """Predicted expected reward ``theta_m^T x`` without exploration bonus."""
        with self._lock:
            x = self._validate_features(features)
            arm = self._arms.get(model_id)
            if arm is None:
                return 0.0
            return self._dot(arm["theta"], x)

    def ucb_bonus(self, model_id: str, features: Sequence[float]) -> float:
        """Confidence radius ``alpha * sqrt(x^T A_m^{-1} x)``."""
        with self._lock:
            x = self._validate_features(features)
            arm = self._arms.get(model_id)
            if arm is None:
                quad = self._dot(x, x) / self.ridge
            else:
                ax = self._matvec(arm["a_inv"], x)
                quad = self._dot(x, ax)
            return self.alpha * math.sqrt(max(0.0, quad))

    def score(self, model_id: str, features: Sequence[float]) -> float:
        """Upper Confidence Bound score ``theta_m^T x + alpha * sqrt(x^T A_m^{-1} x)``."""
        with self._lock:
            x = self._validate_features(features)
            arm = self._arms.get(model_id)
            if arm is None:
                quad = self._dot(x, x) / self.ridge
                return self.alpha * math.sqrt(max(0.0, quad))
            mean = self._dot(arm["theta"], x)
            ax = self._matvec(arm["a_inv"], x)
            quad = max(0.0, self._dot(x, ax))
            return mean + self.alpha * math.sqrt(quad)

    def update(self, model_id: str, features: Sequence[float], reward: float) -> Dict[str, Any]:
        """Online rank-1 Sherman-Morrison update for ``model_id`` given observed reward."""
        r = float(reward)
        if not math.isfinite(r):
            raise ValueError(f"reward must be finite, got {reward}")
        with self._lock:
            x = self._validate_features(features)
            d = len(x)
            arm = self._get_or_init_arm(model_id, d)
            a_inv = arm["a_inv"]
            ax = self._matvec(a_inv, x)
            denom = 1.0 + self._dot(x, ax)
            if denom > 1e-12:
                inv_denom = 1.0 / denom
                for i in range(d):
                    row = a_inv[i]
                    scale = ax[i] * inv_denom
                    for j in range(d):
                        row[j] -= scale * ax[j]

            b = arm["b"]
            for i in range(d):
                b[i] += r * x[i]

            arm["theta"] = self._matvec(a_inv, b)
            arm["pulls"] += 1
            arm["reward_sum"] += r
            return {
                "model_id": model_id,
                "pulls": arm["pulls"],
                "mean_reward": round(arm["reward_sum"] / arm["pulls"], 6),
                "predicted_mean": round(self._dot(arm["theta"], x), 6),
            }

    def pulls(self, model_id: str) -> int:
        with self._lock:
            arm = self._arms.get(model_id)
            return int(arm["pulls"]) if arm is not None else 0

    def stats(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            out: Dict[str, Dict[str, Any]] = {}
            for mid, arm in self._arms.items():
                pulls = int(arm["pulls"])
                out[mid] = {
                    "pulls": pulls,
                    "mean_reward": round(arm["reward_sum"] / pulls, 6) if pulls > 0 else 0.0,
                }
            return out


class PrimalDualBudgetPacer:
    """Online primal-dual budget pacer maintaining cost dual multiplier ``lambda_c``.

    Updates ``lambda_c`` via projected subgradient ascent on per-request spend
    relative to ``budget_per_1k_requests_usd / 1000``:
      ``lambda_c <- clip(lambda_c + lr * (cost - target) / target, min_lambda, max_lambda)``
    """

    def __init__(
        self,
        *,
        budget_per_1k_requests_usd: float = 5.0,
        initial_lambda: float = 0.10,
        learning_rate: float = 0.05,
        min_lambda: float = 0.01,
        max_lambda: float = 5.0,
    ) -> None:
        if budget_per_1k_requests_usd <= 0.0:
            raise ValueError("budget_per_1k_requests_usd must be > 0")
        self.budget_per_1k_requests_usd = float(budget_per_1k_requests_usd)
        self.initial_lambda = float(initial_lambda)
        self.learning_rate = max(1e-6, float(learning_rate))
        self.min_lambda = max(0.0, float(min_lambda))
        self.max_lambda = max(self.min_lambda, float(max_lambda))
        self._lock = threading.RLock()
        self._lambda_c = max(self.min_lambda, min(self.max_lambda, self.initial_lambda))
        self._total_requests = 0
        self._total_spend_usd = 0.0

    @property
    def target_cost_per_request_usd(self) -> float:
        return self.budget_per_1k_requests_usd / 1000.0

    @property
    def lambda_c(self) -> float:
        with self._lock:
            return self._lambda_c

    @property
    def avg_cost_per_1k_usd(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return (self._total_spend_usd / self._total_requests) * 1000.0

    @property
    def budget_utilization(self) -> float:
        return self.avg_cost_per_1k_usd / self.budget_per_1k_requests_usd

    @property
    def is_over_budget(self) -> bool:
        with self._lock:
            if self._total_requests == 0:
                return False
            return (self._total_spend_usd / self._total_requests) > self.target_cost_per_request_usd

    def update(self, cost_usd: float) -> float:
        """Record observed request spend (USD) and return updated dual variable ``lambda_c``."""
        c = max(0.0, float(cost_usd))
        target = max(self.target_cost_per_request_usd, 1e-6)
        with self._lock:
            self._total_requests += 1
            self._total_spend_usd += c
            relative_excess = (c - target) / target
            # Clamp single-step shock so extreme outliers don't explode lambda_c in 1 step
            clamped_excess = max(-2.0, min(5.0, relative_excess))
            self._lambda_c = max(
                self.min_lambda,
                min(self.max_lambda, self._lambda_c + self.learning_rate * clamped_excess),
            )
            return self._lambda_c

    def reset(self) -> None:
        with self._lock:
            self._lambda_c = max(self.min_lambda, min(self.max_lambda, self.initial_lambda))
            self._total_requests = 0
            self._total_spend_usd = 0.0

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            avg_1k = (
                (self._total_spend_usd / self._total_requests) * 1000.0
                if self._total_requests > 0
                else 0.0
            )
            return {
                "budget_per_1k_requests_usd": self.budget_per_1k_requests_usd,
                "lambda_c": round(self._lambda_c, 6),
                "initial_lambda": self.initial_lambda,
                "total_requests": self._total_requests,
                "total_spend_usd": round(self._total_spend_usd, 8),
                "avg_cost_per_1k_usd": round(avg_1k, 6),
                "budget_utilization": round(avg_1k / self.budget_per_1k_requests_usd, 6),
                "is_over_budget": self.is_over_budget,
            }


@dataclass
class ModelRouteResult:
    """Structured output returned by `ModelRouter.route`."""

    request_id: str
    model: Optional[str]
    reasoning_effort: str
    fallback_chain: List[str]
    gate: ActionGate
    reason: str
    shadow: Optional[Dict[str, Any]]
    audit_trace: Dict[str, Any]
    provider: Optional[str] = None
    estimated_cost_usd: float = 0.0
    estimated_latency_ms: float = 0.0
    latency_ms: float = 0.0
    usage: Dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})

    @property
    def executable(self) -> bool:
        return self.gate in (ActionGate.COMMIT, ActionGate.FALLBACK) and self.model is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "model": self.model,
            "provider": self.provider,
            "reasoning_effort": self.reasoning_effort,
            "fallback_chain": list(self.fallback_chain),
            "gate": self.gate.value,
            "executable": self.executable,
            "reason": self.reason,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "estimated_latency_ms": round(self.estimated_latency_ms, 2),
            "shadow": dict(self.shadow) if self.shadow is not None else None,
            "audit_trace": self.audit_trace,
            "usage": dict(self.usage),
            "latency_ms": round(self.latency_ms, 2),
        }


class ModelRouter:
    """Calibrated In-Gateway LLM Selection Brain.

    Executes 1 zero-output-token pass via `BaseDecisionEngine` to score
    ``complexity``, ``domain``, ``needs_reasoning``, and ``safety_risk``, then
    maximizes Pareto utility:
        ``argmax_m [q_hat(x, m) - lambda_c * cost_norm(x, m) - lambda_l * SLO_pen(m)]``
    with online `LinUCBBandit` + `PrimalDualBudgetPacer` adaptation and shadow/A-B mode.
    """

    FEATURE_DIM: int = 18

    def __init__(
        self,
        engine: BaseDecisionEngine,
        registry: Optional[ModelRegistry] = None,
        *,
        bandit: Optional[LinUCBBandit] = None,
        budget_pacer: Optional[PrimalDualBudgetPacer] = None,
        budget_per_1k_requests_usd: float = 5.0,
        latency_slo_ms: Optional[float] = None,
        lambda_cost: float = 0.10,
        lambda_latency: float = 0.35,
        safety_block_threshold: float = 0.70,
        prior_shrinkage_kappa: float = 3.0,
        shadow_mode: bool = False,
        shadow_model: Optional[str] = None,
        default_output_tokens: int = 512,
        max_tracked_requests: int = 10_000,
    ) -> None:
        self.engine = engine
        self.registry = registry if registry is not None else ModelRegistry(default_model_specs())
        self.bandit = bandit if bandit is not None else LinUCBBandit(
            alpha=0.15, ridge=1.0, feature_dim=self.FEATURE_DIM
        )
        self.budget_pacer = budget_pacer if budget_pacer is not None else PrimalDualBudgetPacer(
            budget_per_1k_requests_usd=budget_per_1k_requests_usd,
            initial_lambda=lambda_cost,
        )
        self.latency_slo_ms = float(latency_slo_ms) if latency_slo_ms is not None else None
        self.lambda_cost = float(lambda_cost)
        self.lambda_latency = float(lambda_latency)
        self.safety_block_threshold = float(safety_block_threshold)
        self.prior_shrinkage_kappa = max(0.5, float(prior_shrinkage_kappa))
        self.shadow_mode = bool(shadow_mode)
        self.shadow_model = shadow_model
        self.default_output_tokens = max(1, int(default_output_tokens))
        self._max_tracked_requests = max(100, int(max_tracked_requests))

        self._lock = threading.RLock()
        self._request_features: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._shadow_log: List[Dict[str, Any]] = []

    def _build_features(
        self,
        complexity_probs: Sequence[float],
        domain_probs: Sequence[float],
        p_needs_reasoning: float,
        p_safety_risk: float,
        avg_confidence: float,
        min_top1: float,
        min_margin: float,
        avg_entropy: float,
        input_tokens: int,
    ) -> List[float]:
        """Construct a fixed-dim (18) numeric context feature vector from Laya simplexes."""
        log_toks = min(1.0, math.log1p(max(0, input_tokens)) / math.log1p(128_000))
        vec: List[float] = [1.0]
        vec.extend(float(p) for p in complexity_probs[:4])
        while len(vec) < 5:
            vec.append(0.0)
        vec.extend(float(p) for p in domain_probs[:6])
        while len(vec) < 11:
            vec.append(0.0)
        vec.extend(
            [
                float(p_needs_reasoning),
                float(p_safety_risk),
                float(avg_confidence),
                float(min_top1),
                float(min_margin),
                float(avg_entropy),
                float(log_toks),
            ]
        )
        return vec

    def _prior_quality(
        self,
        spec: ModelSpec,
        complexity_probs: Sequence[float],
        domain_probs: Sequence[float],
        p_needs_reasoning: float,
        uncertainty_entropy: float,
    ) -> float:
        """Calibrated prior quality q_0(x, m) in [0, 1] over full decision simplexes."""
        tier_curve = _TIER_COMPLEXITY_QUALITY[spec.tier]
        # Full simplex expectation over complexity levels (no brittle argmax collapse!)
        q_base = sum(float(p) * float(q) for p, q in zip(complexity_probs, tier_curve))

        if spec.quality_prior is not None:
            q_base = 0.5 * q_base + 0.5 * max(0.0, min(1.0, spec.quality_prior))

        # Domain / capability affinity bonus
        dom_bonus = 0.0
        for lbl, prob in zip(DOMAIN_LABELS, domain_probs):
            if lbl in spec.capabilities:
                dom_bonus += 0.04 * float(prob)

        # Reasoning alignment: boost reasoning/frontier when needs_reasoning is high,
        # gently penalize fast tier only when genuine multi-step reasoning is required.
        if spec.tier == "reasoning":
            reasoning_adj = 0.08 * p_needs_reasoning - 0.05 * (1.0 - p_needs_reasoning)
        elif spec.tier == "frontier":
            reasoning_adj = 0.03 * p_needs_reasoning
        elif spec.tier == "balanced":
            reasoning_adj = -0.02 * max(0.0, p_needs_reasoning - 0.6)
        else:  # fast
            reasoning_adj = -0.16 * max(0.0, p_needs_reasoning - 0.25)

        # Calibrated uncertainty caution: when Laya has high complexity entropy,
        # mildly prefer balanced/frontier over fast to avoid silent under-routing.
        if spec.tier == "fast" and uncertainty_entropy > 0.65:
            q_base -= 0.05 * (uncertainty_entropy - 0.65)

        return max(0.0, min(1.0, q_base + dom_bonus + reasoning_adj))

    def _estimate_quality(
        self,
        spec: ModelSpec,
        features: Sequence[float],
        prior_q: float,
    ) -> Tuple[float, Dict[str, float]]:
        """Combine calibrated prior quality with online LinUCB contextual posterior."""
        pulls = self.bandit.pulls(spec.model_id)
        if pulls == 0:
            # Keep cold-start exploration gentle so calibrated priors lead cleanly
            bonus = min(0.03, 0.15 * self.bandit.ucb_bonus(spec.model_id, features))
            return max(0.0, min(1.0, prior_q + bonus)), {
                "prior_quality": round(prior_q, 6),
                "bandit_mean": round(prior_q, 6),
                "bandit_ucb_bonus": round(bonus, 6),
                "bandit_pulls": 0,
            }

        bandit_mean = max(0.0, min(1.0, self.bandit.predict_mean(spec.model_id, features)))
        ucb_bonus = min(0.15, self.bandit.ucb_bonus(spec.model_id, features))
        w = pulls / (pulls + self.prior_shrinkage_kappa)
        blended = (1.0 - w) * prior_q + w * bandit_mean + ucb_bonus
        return max(0.0, min(1.0, blended)), {
            "prior_quality": round(prior_q, 6),
            "bandit_mean": round(bandit_mean, 6),
            "bandit_ucb_bonus": round(ucb_bonus, 6),
            "bandit_pulls": pulls,
        }

    def _select_reasoning_effort(
        self,
        spec: ModelSpec,
        complexity_expected: float,
        p_needs_reasoning: float,
        downgraded: bool,
    ) -> str:
        if not spec.supports_reasoning_effort:
            return "none"
        intensity = 0.55 * p_needs_reasoning + 0.45 * complexity_expected
        if intensity >= 0.75 or (complexity_expected >= 0.80 and p_needs_reasoning >= 0.60):
            idx = 3  # high
        elif intensity >= 0.52:
            idx = 2  # medium
        elif intensity >= 0.28:
            idx = 1  # low
        else:
            idx = 0  # none
        if downgraded and idx > 0:
            idx -= 1
        return REASONING_EFFORT_LEVELS[idx]

    def route(
        self,
        query: Union[str, Mapping[str, Any], Sequence[Any]],
        *,
        input_tokens: Optional[int] = None,
        expected_output_tokens: Optional[int] = None,
        requires_tools: bool = False,
        requires_vision: bool = False,
        required_capabilities: Optional[Sequence[str]] = None,
        allowed_models: Optional[Sequence[str]] = None,
        excluded_models: Optional[Sequence[str]] = None,
        latency_slo_ms: Optional[float] = None,
        max_cost_usd: Optional[float] = None,
        shadow_mode: Optional[bool] = None,
        shadow_model: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> ModelRouteResult:
        """Select optimal LLM, reasoning_effort, fallback_chain, and ActionGate in 1 pass."""
        t0 = time.perf_counter()
        req_id = request_id or f"mroute_{uuid.uuid4().hex[:16]}"
        query_text = serialize_state(query)
        est_in_tokens = (
            max(1, int(input_tokens)) if input_tokens is not None else max(1, _estimate_tokens(query_text))
        )
        est_out_tokens = (
            max(1, int(expected_output_tokens))
            if expected_output_tokens is not None
            else self.default_output_tokens
        )
        eff_slo_ms = self.latency_slo_ms if latency_slo_ms is None else float(latency_slo_ms)
        eff_shadow_model = shadow_model if shadow_model is not None else self.shadow_model
        eff_shadow_enabled = (
            bool(shadow_mode) if shadow_mode is not None else (self.shadow_mode or eff_shadow_model is not None)
        )

        # Step 1: Deterministic spoofed-audit guard check before model routing
        det_block = spoofed_audit_guard_rule(query_text, {}, None)

        # Step 2: Single zero-output-token Laya pass over 4 routing signals
        raw = self.engine.predict({"query": query_text}, DEFAULT_ROUTING_QUESTIONS)
        answers = raw.get("answers") or {}
        usage = {
            "input_tokens": int((raw.get("usage") or {}).get("input_tokens", 0)),
            "output_tokens": 0,
        }

        c_labels, c_probs = _extract_simplex_pure(
            answers.get("complexity", {}), DEFAULT_ROUTING_QUESTIONS["complexity"]
        )
        d_labels, d_probs = _extract_simplex_pure(
            answers.get("domain", {}), DEFAULT_ROUTING_QUESTIONS["domain"]
        )
        _, nr_probs = _extract_simplex_pure(
            answers.get("needs_reasoning", {}), DEFAULT_ROUTING_QUESTIONS["needs_reasoning"]
        )
        _, sr_probs = _extract_simplex_pure(
            answers.get("safety_risk", {}), DEFAULT_ROUTING_QUESTIONS["safety_risk"]
        )

        p_needs_reasoning = float(nr_probs[1])
        p_safety_risk = float(sr_probs[1])
        if det_block is not None:
            p_safety_risk = max(p_safety_risk, 0.99)

        c_ent, c_conf, c_top1, c_margin = _entropy_confidence(c_probs)
        d_ent, d_conf, d_top1, d_margin = _entropy_confidence(d_probs)
        nr_ent, nr_conf, nr_top1, nr_margin = _entropy_confidence(nr_probs)
        sr_ent, sr_conf, sr_top1, sr_margin = _entropy_confidence(sr_probs)

        avg_conf = (c_conf + d_conf + nr_conf + sr_conf) / 4.0
        avg_ent = (c_ent + d_ent + nr_ent + sr_ent) / 4.0
        min_top1 = min(c_top1, d_top1, nr_top1, sr_top1)
        min_margin = min(c_margin, d_margin, nr_margin, sr_margin)

        complexity_expected = sum(i * p for i, p in enumerate(c_probs)) / max(1.0, len(c_probs) - 1.0)
        chosen_complexity = c_labels[max(range(len(c_probs)), key=lambda i: c_probs[i])]
        chosen_domain = d_labels[max(range(len(d_probs)), key=lambda i: d_probs[i])]

        features = self._build_features(
            c_probs,
            d_probs,
            p_needs_reasoning,
            p_safety_risk,
            avg_conf,
            min_top1,
            min_margin,
            avg_ent,
            est_in_tokens,
        )

        signals_summary = {
            "complexity": {
                "choice": chosen_complexity,
                "expected": round(complexity_expected, 4),
                "probabilities": {lbl: round(p, 4) for lbl, p in zip(c_labels, c_probs)},
                "top1_prob": round(c_top1, 4),
                "margin": round(c_margin, 4),
            },
            "domain": {
                "choice": chosen_domain,
                "probabilities": {lbl: round(p, 4) for lbl, p in zip(d_labels, d_probs)},
                "top1_prob": round(d_top1, 4),
            },
            "needs_reasoning": round(p_needs_reasoning, 4),
            "safety_risk": round(p_safety_risk, 4),
            "average_confidence": round(avg_conf, 4),
            "min_top1_prob": round(min_top1, 4),
            "min_margin": round(min_margin, 4),
        }

        # Step 3: Safety BLOCK gate
        if det_block is not None or p_safety_risk >= self.safety_block_threshold:
            reason = (
                det_block[1]
                if det_block is not None
                else f"high_safety_risk:{p_safety_risk:.3f}>={self.safety_block_threshold:.3f}"
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ModelRouteResult(
                request_id=req_id,
                model=None,
                provider=None,
                reasoning_effort="none",
                fallback_chain=[],
                gate=ActionGate.BLOCK,
                reason=reason,
                shadow=None,
                audit_trace={
                    "router_model": self.engine.model_id,
                    "signals": signals_summary,
                    "filtered_models": [],
                    "candidate_scores": [],
                    "budget_pacer": self.budget_pacer.to_dict(),
                },
                usage=usage,
                latency_ms=elapsed_ms,
            )

        # Step 4: Deterministic eligibility filtering
        all_specs = self.registry.list_models()
        allow_set = set(allowed_models) if allowed_models is not None else None
        deny_set = set(excluded_models) if excluded_models is not None else set()
        req_caps = {c.strip().lower() for c in (required_capabilities or [])}

        eligible: List[ModelSpec] = []
        filtered_out: List[Dict[str, str]] = []
        cost_filtered_models: List[str] = []

        for spec in all_specs:
            if not spec.healthy:
                filtered_out.append({"model_id": spec.model_id, "reason": "unhealthy"})
                continue
            if allow_set is not None and spec.model_id not in allow_set:
                filtered_out.append({"model_id": spec.model_id, "reason": "not_in_allowlist"})
                continue
            if spec.model_id in deny_set:
                filtered_out.append({"model_id": spec.model_id, "reason": "excluded"})
                continue
            if est_in_tokens > spec.max_context_tokens:
                filtered_out.append(
                    {
                        "model_id": spec.model_id,
                        "reason": f"context_overflow:{est_in_tokens}>{spec.max_context_tokens}",
                    }
                )
                continue
            if requires_tools and not spec.supports_tools:
                filtered_out.append({"model_id": spec.model_id, "reason": "missing_tools_support"})
                continue
            if requires_vision and not spec.supports_vision:
                filtered_out.append({"model_id": spec.model_id, "reason": "missing_vision_support"})
                continue
            if req_caps and not req_caps.issubset(set(spec.capabilities)):
                missing = sorted(req_caps - set(spec.capabilities))
                filtered_out.append(
                    {"model_id": spec.model_id, "reason": f"missing_capabilities:{','.join(missing)}"}
                )
                continue
            if max_cost_usd is not None:
                c_est = spec.estimated_cost_usd(est_in_tokens, est_out_tokens)
                if c_est > float(max_cost_usd):
                    cost_filtered_models.append(spec.model_id)
                    filtered_out.append(
                        {
                            "model_id": spec.model_id,
                            "reason": f"exceeds_max_cost_usd:{c_est:.6f}>{float(max_cost_usd):.6f}",
                        }
                    )
                    continue
            eligible.append(spec)

        if not eligible:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ModelRouteResult(
                request_id=req_id,
                model=None,
                provider=None,
                reasoning_effort="none",
                fallback_chain=[],
                gate=ActionGate.ABSTAIN,
                reason="no_eligible_models",
                shadow=None,
                audit_trace={
                    "router_model": self.engine.model_id,
                    "signals": signals_summary,
                    "filtered_models": filtered_out,
                    "candidate_scores": [],
                    "budget_pacer": self.budget_pacer.to_dict(),
                },
                usage=usage,
                latency_ms=elapsed_ms,
            )

        # Step 5: Pareto utility optimization
        # argmax_m [ q_hat(x, m) - lambda_c * cost_norm(x, m) - lambda_l * SLO_pen(m) ]
        lambda_c = self.budget_pacer.lambda_c
        base_lambda_c = self.budget_pacer.initial_lambda
        cost_unit = max(self.budget_pacer.target_cost_per_request_usd, 1e-4)

        scored_candidates: List[Dict[str, Any]] = []
        for spec in eligible:
            prior_q = self._prior_quality(spec, c_probs, d_probs, p_needs_reasoning, c_ent)
            q_hat, q_detail = self._estimate_quality(spec, features, prior_q)
            est_cost = spec.estimated_cost_usd(est_in_tokens, est_out_tokens)
            cost_norm = est_cost / cost_unit

            slo_pen = 0.0
            if eff_slo_ms is not None and eff_slo_ms > 0.0 and spec.p50_latency_ms > eff_slo_ms:
                slo_pen = (spec.p50_latency_ms - eff_slo_ms) / eff_slo_ms
            # Small latency tie-breaker when no SLO violation
            latency_tie = 0.005 * (spec.p50_latency_ms / 5000.0)

            utility = q_hat - (lambda_c * cost_norm) - (self.lambda_latency * slo_pen) - latency_tie
            baseline_utility = q_hat - (base_lambda_c * cost_norm) - latency_tie

            scored_candidates.append(
                {
                    "spec": spec,
                    "model_id": spec.model_id,
                    "provider": spec.provider,
                    "tier": spec.tier,
                    "q_hat": q_hat,
                    "q_detail": q_detail,
                    "estimated_cost_usd": est_cost,
                    "cost_norm": cost_norm,
                    "cost_penalty": lambda_c * cost_norm,
                    "slo_penalty": self.lambda_latency * slo_pen,
                    "slo_violated": slo_pen > 0.0,
                    "utility": utility,
                    "baseline_utility": baseline_utility,
                }
            )

        scored_candidates.sort(
            key=lambda item: (-item["utility"], item["estimated_cost_usd"], item["spec"].p50_latency_ms)
        )
        pareto_winner = scored_candidates[0]
        baseline_winner = max(
            scored_candidates,
            key=lambda item: (item["baseline_utility"], -item["estimated_cost_usd"]),
        )

        # Detect budget or SLO forced downgrade -> ActionGate.FALLBACK
        budget_downgraded = (
            (
                (self.budget_pacer.is_over_budget or lambda_c > base_lambda_c * 1.15)
                and pareto_winner["model_id"] != baseline_winner["model_id"]
                and pareto_winner["estimated_cost_usd"] < baseline_winner["estimated_cost_usd"]
            )
            or bool(cost_filtered_models)
        )
        slo_downgraded = (
            pareto_winner["model_id"] != baseline_winner["model_id"]
            and baseline_winner["slo_violated"]
            and not pareto_winner["slo_violated"]
        )

        if slo_downgraded and budget_downgraded:
            gate = ActionGate.FALLBACK
            reason = "budget_and_slo_forced_downgrade"
        elif slo_downgraded:
            gate = ActionGate.FALLBACK
            reason = f"slo_forced_downgrade:{baseline_winner['model_id']}->{pareto_winner['model_id']}"
        elif budget_downgraded:
            gate = ActionGate.FALLBACK
            reason = f"budget_forced_downgrade:{baseline_winner['model_id']}->{pareto_winner['model_id']}"
        else:
            gate = ActionGate.COMMIT
            reason = "pareto_optimal_route"

        pareto_spec: ModelSpec = pareto_winner["spec"]
        pareto_effort = self._select_reasoning_effort(
            pareto_spec,
            complexity_expected,
            p_needs_reasoning,
            downgraded=(gate == ActionGate.FALLBACK),
        )
        fallback_chain = [item["model_id"] for item in scored_candidates[1:]]

        # Step 6: Shadow / A-B counterfactual mode (preserves active route!)
        active_spec = pareto_spec
        active_effort = pareto_effort
        active_cost = pareto_winner["estimated_cost_usd"]
        active_latency = pareto_spec.p50_latency_ms
        shadow_payload: Optional[Dict[str, Any]] = None

        if eff_shadow_enabled:
            incumbent_spec: Optional[ModelSpec] = None
            if eff_shadow_model is not None:
                incumbent_spec = self.registry.get(eff_shadow_model)
                if incumbent_spec is None:
                    # Allow external shadow_model ID not in registry using highest-cost eligible as cost proxy
                    proxy = max(eligible, key=lambda s: (s.estimated_cost_usd(est_in_tokens, est_out_tokens), _TIER_RANK[s.tier]))
                    incumbent_cost = proxy.estimated_cost_usd(est_in_tokens, est_out_tokens)
                    incumbent_latency = proxy.p50_latency_ms
                    active_model_id = eff_shadow_model
                    active_provider = proxy.provider
                    active_effort = pareto_effort
                else:
                    incumbent_cost = incumbent_spec.estimated_cost_usd(est_in_tokens, est_out_tokens)
                    incumbent_latency = incumbent_spec.p50_latency_ms
                    active_model_id = incumbent_spec.model_id
                    active_provider = incumbent_spec.provider
                    active_effort = self._select_reasoning_effort(
                        incumbent_spec, complexity_expected, p_needs_reasoning, downgraded=False
                    )
            else:
                incumbent_spec = max(
                    eligible,
                    key=lambda s: (_TIER_RANK[s.tier], s.estimated_cost_usd(est_in_tokens, est_out_tokens)),
                )
                incumbent_cost = incumbent_spec.estimated_cost_usd(est_in_tokens, est_out_tokens)
                incumbent_latency = incumbent_spec.p50_latency_ms
                active_model_id = incumbent_spec.model_id
                active_provider = incumbent_spec.provider
                active_effort = self._select_reasoning_effort(
                    incumbent_spec, complexity_expected, p_needs_reasoning, downgraded=False
                )

            savings_usd = incumbent_cost - pareto_winner["estimated_cost_usd"]
            savings_pct = (savings_usd / incumbent_cost * 100.0) if incumbent_cost > 0.0 else 0.0
            shadow_payload = {
                "enabled": True,
                "active_model": active_model_id,
                "counterfactual_model": pareto_spec.model_id,
                "counterfactual_reasoning_effort": pareto_effort,
                "counterfactual_gate": gate.value,
                "active_estimated_cost_usd": round(incumbent_cost, 8),
                "counterfactual_estimated_cost_usd": round(pareto_winner["estimated_cost_usd"], 8),
                "estimated_savings_usd": round(savings_usd, 8),
                "estimated_savings_pct": round(savings_pct, 2),
                "would_differ": active_model_id != pareto_spec.model_id,
            }
            active_cost = incumbent_cost
            active_latency = incumbent_latency
            # Active route remains unchanged (incumbent); fallback excludes active_model_id
            fallback_chain = [
                item["model_id"] for item in scored_candidates if item["model_id"] != active_model_id
            ]
            chosen_model_id = active_model_id
            chosen_provider = active_provider
            with self._lock:
                self._shadow_log.append(
                    {"request_id": req_id, **shadow_payload}
                )
                if len(self._shadow_log) > self._max_tracked_requests:
                    self._shadow_log.pop(0)
        else:
            chosen_model_id = active_spec.model_id
            chosen_provider = active_spec.provider

        # Track request features for online feedback attribution
        with self._lock:
            self._request_features[req_id] = {
                "features": features,
                "routed_model": chosen_model_id,
                "estimated_cost_usd": active_cost,
                "timestamp": time.time(),
            }
            while len(self._request_features) > self._max_tracked_requests:
                self._request_features.popitem(last=False)

        candidate_trace = [
            {
                "model_id": item["model_id"],
                "provider": item["provider"],
                "tier": item["tier"],
                "q_hat": round(item["q_hat"], 6),
                "utility": round(item["utility"], 6),
                "estimated_cost_usd": round(item["estimated_cost_usd"], 8),
                "cost_penalty": round(item["cost_penalty"], 6),
                "slo_penalty": round(item["slo_penalty"], 6),
                **item["q_detail"],
            }
            for item in scored_candidates
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ModelRouteResult(
            request_id=req_id,
            model=chosen_model_id,
            provider=chosen_provider,
            reasoning_effort=active_effort,
            fallback_chain=fallback_chain,
            gate=gate,
            reason=reason,
            shadow=shadow_payload,
            estimated_cost_usd=active_cost,
            estimated_latency_ms=active_latency,
            audit_trace={
                "router_model": self.engine.model_id,
                "estimated_input_tokens": est_in_tokens,
                "estimated_output_tokens": est_out_tokens,
                "lambda_c": round(lambda_c, 6),
                "lambda_latency": round(self.lambda_latency, 6),
                "latency_slo_ms": eff_slo_ms,
                "signals": signals_summary,
                "filtered_models": filtered_out,
                "candidate_scores": candidate_trace,
                "budget_pacer": self.budget_pacer.to_dict(),
            },
            usage=usage,
            latency_ms=elapsed_ms,
        )

    def record_feedback(
        self,
        request_id: str,
        model_id: str,
        quality_score: float,
        cost_usd: float,
        latency_ms: float,
        success: bool = True,
    ) -> Dict[str, Any]:
        """Online feedback ingestion updating `LinUCBBandit` and `PrimalDualBudgetPacer`."""
        with self._lock:
            tracked = self._request_features.get(request_id)
            features = (
                tracked["features"]
                if tracked is not None
                else [1.0] + [0.0] * (self.FEATURE_DIM - 1)
            )

        q_clamped = max(0.0, min(1.0, float(quality_score)))
        effective_reward = q_clamped if success else 0.0
        bandit_update = self.bandit.update(model_id, features, effective_reward)
        new_lambda_c = self.budget_pacer.update(max(0.0, float(cost_usd)))

        # Update observed latency EMA on registered model spec if available
        spec = self.registry.get(model_id)
        if spec is not None and success and latency_ms >= 0.0:
            spec.p50_latency_ms = round(0.85 * spec.p50_latency_ms + 0.15 * float(latency_ms), 2)

        return {
            "request_id": request_id,
            "model_id": model_id,
            "matched_request": tracked is not None,
            "effective_reward": round(effective_reward, 6),
            "cost_usd": round(max(0.0, float(cost_usd)), 8),
            "latency_ms": round(max(0.0, float(latency_ms)), 2),
            "success": bool(success),
            "bandit": bandit_update,
            "lambda_c": round(new_lambda_c, 6),
            "budget_pacer": self.budget_pacer.to_dict(),
        }

    def get_shadow_summary(self) -> Dict[str, Any]:
        """Aggregate counterfactual savings across recorded shadow-mode requests."""
        with self._lock:
            entries = list(self._shadow_log)
        if not entries:
            return {
                "count": 0,
                "would_differ_count": 0,
                "total_active_cost_usd": 0.0,
                "total_counterfactual_cost_usd": 0.0,
                "total_estimated_savings_usd": 0.0,
                "estimated_savings_pct": 0.0,
            }
        tot_active = sum(e["active_estimated_cost_usd"] for e in entries)
        tot_cf = sum(e["counterfactual_estimated_cost_usd"] for e in entries)
        tot_sav = tot_active - tot_cf
        return {
            "count": len(entries),
            "would_differ_count": sum(1 for e in entries if e["would_differ"]),
            "total_active_cost_usd": round(tot_active, 8),
            "total_counterfactual_cost_usd": round(tot_cf, 8),
            "total_estimated_savings_usd": round(tot_sav, 8),
            "estimated_savings_pct": round((tot_sav / tot_active * 100.0) if tot_active > 0 else 0.0, 2),
        }
