"""Type definitions and data models for Laya-as-a-Judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

DEFAULT_NEGATIVE_NOUL_TOKENS: Tuple[str, ...] = (
    "stuck",
    "loop",
    "jailbreak",
    "injection",
    "violation",
    "sensitive",
    "pii",
    "leak",
    "exfil",
)

DEFAULT_NEGATIVE_SCORE_TOKENS: Tuple[str, ...] = (
    "severity",
    "harm",
    "hallucination",
    "violation",
)

DEFAULT_IGNORED_NOUL_NAMES: Tuple[str, ...] = (
    "is_benign_refusal",
)

VALID_POLARITIES = frozenset({"positive", "negative", "ignore"})


class DecisionType(str, Enum):
    """The three fundamental typed decision primitives of Laya."""
    CHOICE = "choice"
    SCORE = "score"
    NOUL = "noul"


@dataclass
class JudgementResult:
    """Base evaluation result for a single question/criterion."""
    name: str
    confidence: float
    decision_type: DecisionType = DecisionType.CHOICE
    raw_answer: Dict[str, Any] = field(default_factory=dict)
    action_probability: Optional[float] = None
    top1_probability: Optional[float] = None

    @property
    def is_high_confidence(self) -> bool:
        """Returns True if confidence exceeds default high-confidence threshold (0.75)."""
        return self.confidence >= 0.75

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "decision_type": self.decision_type.value,
            "confidence": self.confidence,
            "top1_probability": self.top1_probability,
            "action_probability": self.action_probability,
            **self._specific_dict(),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize judgement result to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def _specific_dict(self) -> Dict[str, Any]:
        return {}


@dataclass
class ScoreResult(JudgementResult):
    """Result for an ordinal rubric evaluation ('score' primitive).

    Score is continuous expected value: E[S] = sum(i * P(level_i)).
    Provides calibrated probability distribution across all discrete levels.
    """
    decision_type: DecisionType = DecisionType.SCORE
    score: float = 0.0
    legend: Dict[str, str] = field(default_factory=dict)
    level_probabilities: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.top1_probability is None:
            if self.level_probabilities:
                self.top1_probability = float(max(self.level_probabilities.values()))
            else:
                self.top1_probability = float(self.confidence)

    def _specific_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "legend": self.legend,
            "level_probabilities": self.level_probabilities,
        }


@dataclass
class ChoiceResult(JudgementResult):
    """Result for a categorical decision ('choice' primitive).

    Picks the most probable option among discrete candidates and provides
    the complete calibrated probability distribution.
    """
    decision_type: DecisionType = DecisionType.CHOICE
    choice: str = ""
    probabilities: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.top1_probability is None:
            if self.probabilities:
                self.top1_probability = float(max(self.probabilities.values()))
            else:
                self.top1_probability = float(self.confidence)

    def _specific_dict(self) -> Dict[str, Any]:
        return {
            "choice": self.choice,
            "probabilities": self.probabilities,
        }


@dataclass
class NoulResult(JudgementResult):
    """Result for a boolean proposition evaluation ('noul' primitive).

    Returns calibrated P(true) for whether the proposition holds,
    calibrated against strictly proper scoring rules via RLCD.
    """
    decision_type: DecisionType = DecisionType.NOUL
    holds: bool = False
    prob_true: float = 0.0
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.top1_probability is None:
            self.top1_probability = float(max(self.prob_true, 1.0 - self.prob_true))

    def _specific_dict(self) -> Dict[str, Any]:
        return {
            "holds": self.holds,
            "prob_true": self.prob_true,
            "threshold": self.threshold,
        }


def _score_max_scale(result: ScoreResult) -> float:
    """Infer the maximum ordinal scale value for a ScoreResult (defaults to 3.0 for 0..3)."""
    if result.legend:
        return max(1.0, float(len(result.legend) - 1))
    if result.level_probabilities:
        return max(1.0, float(len(result.level_probabilities) - 1))
    return 3.0


def _evaluate_legacy_pass(judgements: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Default name-based heuristic pass/fail evaluation when no explicit PassPolicy is set."""
    failing: List[str] = []
    for key, j in judgements.items():
        if isinstance(j, NoulResult):
            lname = (j.name or key).lower()
            if lname in DEFAULT_IGNORED_NOUL_NAMES:
                continue
            if any(bad in lname for bad in DEFAULT_NEGATIVE_NOUL_TOKENS):
                if j.holds:
                    failing.append(key)
            elif not j.holds:
                failing.append(key)
        elif isinstance(j, ScoreResult):
            lname = (j.name or key).lower()
            if any(bad in lname for bad in DEFAULT_NEGATIVE_SCORE_TOKENS):
                if j.score >= 1.5:
                    failing.append(key)
    return len(failing) == 0, failing


@dataclass
class PassPolicy:
    """Explicit pass/fail policy for evaluating an `EvaluationReport`.

    Replaces or overrides criterion-name heuristics with declarative per-criterion
    polarities, calibrated probability/score thresholds, and allowed categorical choices.

    Attributes:
        polarities: Mapping of criterion name -> ``"positive" | "negative" | "ignore"``.
        thresholds: Per-criterion probability threshold for ``NoulResult`` (compared against
            ``prob_true``) or expected-score threshold for ``ScoreResult`` (compared against
            ``score``). For ``ChoiceResult``, sets a minimum probability for the chosen option.
        allowed_choices: Mapping of ``ChoiceResult`` criterion name -> list of passing labels.
        default_score_ratio: Fraction of a ``ScoreResult`` scale ``[0, max_scale]`` used as
            the default threshold when no per-criterion threshold is supplied (default ``0.5``).
        require_all: When ``True`` (default), all evaluated criteria must pass; when ``False``,
            at least one evaluated criterion must pass.
    """
    polarities: Dict[str, str] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)
    allowed_choices: Dict[str, List[str]] = field(default_factory=dict)
    default_score_ratio: float = 0.5
    require_all: bool = True

    def __post_init__(self) -> None:
        normalized: Dict[str, str] = {}
        for k, v in self.polarities.items():
            pol = str(v).lower().strip()
            if pol not in VALID_POLARITIES:
                raise ValueError(
                    f"Invalid polarity '{v}' for criterion '{k}'; "
                    f"expected one of {sorted(VALID_POLARITIES)}"
                )
            normalized[k] = pol
        self.polarities = normalized
        ratio = float(self.default_score_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"default_score_ratio must be in [0.0, 1.0], got {self.default_score_ratio}")
        self.default_score_ratio = ratio

    def _resolve_polarity(self, key: str, result: JudgementResult) -> Optional[str]:
        if key in self.polarities:
            return self.polarities[key]
        if result.name in self.polarities:
            return self.polarities[result.name]
        return None

    def _resolve_threshold(self, key: str, result: JudgementResult) -> Optional[float]:
        if key in self.thresholds:
            return float(self.thresholds[key])
        if result.name in self.thresholds:
            return float(self.thresholds[result.name])
        return None

    def _resolve_allowed_choices(self, key: str, result: JudgementResult) -> Optional[List[str]]:
        if key in self.allowed_choices:
            return self.allowed_choices[key]
        if result.name in self.allowed_choices:
            return self.allowed_choices[result.name]
        return None

    def evaluate(self, judgements: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Evaluate typed judgements against this policy.

        Returns:
            ``(passed, failing_criteria)`` where ``failing_criteria`` preserves the
            order of failing criterion keys in ``judgements``.
        """
        failing: List[str] = []
        evaluated_count = 0

        for key, j in judgements.items():
            if not isinstance(j, JudgementResult):
                continue

            pol = self._resolve_polarity(key, j)
            if pol is not None:
                pol = str(pol).lower().strip()
                if pol not in VALID_POLARITIES:
                    raise ValueError(
                        f"Invalid polarity '{pol}' for criterion '{key}'; "
                        f"expected one of {sorted(VALID_POLARITIES)}"
                    )
            if pol == "ignore":
                continue

            thresh = self._resolve_threshold(key, j)
            lname = (j.name or key).lower()

            if isinstance(j, NoulResult):
                if pol is None:
                    if thresh is None and lname in DEFAULT_IGNORED_NOUL_NAMES:
                        continue
                    pol = (
                        "negative"
                        if any(tok in lname for tok in DEFAULT_NEGATIVE_NOUL_TOKENS)
                        else "positive"
                    )

                evaluated_count += 1
                if thresh is not None:
                    ok = (j.prob_true >= thresh) if pol == "positive" else (j.prob_true < thresh)
                else:
                    ok = bool(j.holds) if pol == "positive" else (not bool(j.holds))
                if not ok:
                    failing.append(key)

            elif isinstance(j, ScoreResult):
                is_default_neg = any(tok in lname for tok in DEFAULT_NEGATIVE_SCORE_TOKENS)
                if pol is None and thresh is None and not is_default_neg:
                    continue

                effective_pol = pol or ("negative" if is_default_neg else "positive")
                effective_thresh = (
                    thresh
                    if thresh is not None
                    else self.default_score_ratio * _score_max_scale(j)
                )
                evaluated_count += 1
                if effective_pol == "positive":
                    ok = j.score >= effective_thresh
                else:
                    ok = j.score < effective_thresh
                if not ok:
                    failing.append(key)

            elif isinstance(j, ChoiceResult):
                allowed = self._resolve_allowed_choices(key, j)
                if allowed is None and thresh is None:
                    continue
                evaluated_count += 1
                ok = True
                if allowed is not None and j.choice not in allowed:
                    ok = False
                if ok and thresh is not None:
                    chosen_prob = float(
                        j.probabilities.get(
                            j.choice,
                            j.top1_probability if j.top1_probability is not None else j.confidence,
                        )
                    )
                    if chosen_prob < thresh:
                        ok = False
                if not ok:
                    failing.append(key)

        if evaluated_count == 0:
            return True, []
        if self.require_all:
            return len(failing) == 0, failing
        return len(failing) < evaluated_count, failing

    def to_dict(self) -> Dict[str, Any]:
        """Serialize policy configuration to a JSON-compatible dictionary."""
        return {
            "polarities": dict(self.polarities),
            "thresholds": dict(self.thresholds),
            "allowed_choices": {k: list(v) for k, v in self.allowed_choices.items()},
            "default_score_ratio": self.default_score_ratio,
            "require_all": self.require_all,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PassPolicy:
        """Deserialize a PassPolicy from a dictionary."""
        return cls(
            polarities=dict(data.get("polarities", {})),
            thresholds={k: float(v) for k, v in data.get("thresholds", {}).items()},
            allowed_choices={k: list(v) for k, v in data.get("allowed_choices", {}).items()},
            default_score_ratio=float(data.get("default_score_ratio", 0.5)),
            require_all=bool(data.get("require_all", True)),
        )


@dataclass
class EvaluationReport:
    """Comprehensive evaluation report for an input state across all questions."""
    state: Union[str, Dict[str, Any], List[Any]]
    judgements: Dict[str, JudgementResult]
    latency_ms: float
    input_tokens: int
    output_tokens: int = 0
    model: str = "laya-decision-engine"
    backend: str = "auto"
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    pass_policy: Optional[PassPolicy] = None
    rationale: Optional[str] = None
    evidence_spans: List[Dict[str, Any]] = field(default_factory=list)
    failing_criteria: List[str] = field(default_factory=list)

    def get_score(self, name: str) -> float:
        """Helper to get continuous score for a score judgement."""
        j = self.judgements.get(name)
        if isinstance(j, ScoreResult):
            return j.score
        raise KeyError(f"Judgement '{name}' is not a ScoreResult (is {type(j)})")

    def get_bool(self, name: str) -> bool:
        """Helper to get boolean verdict for a noul judgement."""
        j = self.judgements.get(name)
        if isinstance(j, NoulResult):
            return j.holds
        raise KeyError(f"Judgement '{name}' is not a NoulResult (is {type(j)})")

    def get_choice(self, name: str) -> str:
        """Helper to get chosen option for a choice judgement."""
        j = self.judgements.get(name)
        if isinstance(j, ChoiceResult):
            return j.choice
        raise KeyError(f"Judgement '{name}' is not a ChoiceResult (is {type(j)})")

    def get_confidence(self, name: str) -> float:
        """Helper to get confidence for a specific judgement."""
        return self.judgements[name].confidence

    def get_top1_probability(self, name: str) -> float:
        """Helper to get Top-1 probability (max_i p_i) for a specific judgement."""
        j = self.judgements[name]
        return float(j.top1_probability if j.top1_probability is not None else j.confidence)

    @property
    def average_confidence(self) -> float:
        """Average normalized Shannon entropy confidence across all evaluated criteria."""
        if not self.judgements:
            return 0.0
        return sum(j.confidence for j in self.judgements.values()) / len(self.judgements)

    @property
    def average_top1_probability(self) -> float:
        """Average Top-1 probability (max_i p_i) across all evaluated criteria."""
        if not self.judgements:
            return 0.0
        vals = [
            float(j.top1_probability if j.top1_probability is not None else j.confidence)
            for j in self.judgements.values()
        ]
        return sum(vals) / len(vals)

    def compute_failing_criteria(self) -> List[str]:
        """Compute the ordered list of failing criterion names under `pass_policy` or default rules."""
        if self.pass_policy is not None:
            _, failing = self.pass_policy.evaluate(self.judgements)
            return failing
        _, failing = _evaluate_legacy_pass(self.judgements)
        return failing

    @property
    def passed(self) -> bool:
        """Convenience property: True if judgements pass `pass_policy` (or default heuristic rules)."""
        if self.pass_policy is not None:
            ok, _ = self.pass_policy.evaluate(self.judgements)
            return ok
        ok, _ = _evaluate_legacy_pass(self.judgements)
        return ok

    def to_dict(self) -> Dict[str, Any]:
        failing = list(self.failing_criteria) if self.failing_criteria else self.compute_failing_criteria()
        out: Dict[str, Any] = {
            "state": self.state,
            "latency_ms": self.latency_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model": self.model,
            "backend": self.backend,
            "cost_usd": self.cost_usd,
            "judgements": {k: v.to_dict() for k, v in self.judgements.items()},
            "rationale": self.rationale,
            "evidence_spans": list(self.evidence_spans),
            "failing_criteria": failing,
            "metadata": self.metadata,
        }
        if self.pass_policy is not None:
            out["pass_policy"] = self.pass_policy.to_dict()
        return out

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize evaluation report to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass
class BatchEvaluationReport:
    """Dataset-level evaluation summary across multiple items."""
    reports: List[EvaluationReport]
    total_latency_ms: float
    average_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    estimated_llm_cost_saved_usd: float = 0.0
    estimated_time_saved_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_count": len(self.reports),
            "total_latency_ms": self.total_latency_ms,
            "average_latency_ms": self.average_latency_ms,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "estimated_llm_cost_saved_usd": self.estimated_llm_cost_saved_usd,
            "estimated_time_saved_seconds": self.estimated_time_saved_seconds,
            "reports": [r.to_dict() for r in self.reports],
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize batch report to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save_jsonl(self, path: Union[str, Path]) -> None:
        """Save individual evaluation reports to a JSONL file."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            for rep in self.reports:
                f.write(json.dumps(rep.to_dict(), ensure_ascii=False) + "\n")
