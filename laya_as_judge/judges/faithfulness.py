"""Faithfulness and hallucination judge for RAG and QA pipelines with 0-token claim span localization."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ..engine import BaseDecisionEngine
from ..types import EvaluationReport, NoulResult, PassPolicy
from .base import BaseJudge

_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "st",
        "inc",
        "ltd",
        "corp",
        "vs",
        "etc",
        "approx",
        "fig",
        "no",
        "vol",
        "al",
        "e.g",
        "i.e",
        "u.s",
        "u.k",
    }
)

_WINDOW_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "is",
        "was",
        "are",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "not",
        "no",
    }
)

_CLAIM_VERIFICATION_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "claim_supported": {
        "type": "noul",
        "instructions": (
            "Is the specific factual claim in `answer` directly supported "
            "or clearly entailed by `context`?"
        ),
        "criteria": {
            "false": "the claim is fabricated, contradicted, or unsupported by context",
            "true": "the claim is directly grounded in and supported by context",
        },
    }
}


def split_claims_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Split text into atomic sentence/claim spans returning exact `(claim, start, end)` offsets.

    Guarantees `text[start:end] == claim` for every returned span while avoiding false
    splits on decimals (e.g. `3.14`) and common abbreviations (`Dr.`, `e.g.`, `U.S.`).
    """
    if not text or not text.strip():
        return []

    n = len(text)
    boundaries: List[Tuple[int, int]] = []
    seg_start = 0
    i = 0

    while i < n:
        ch = text[i]
        if ch == "\n":
            boundaries.append((seg_start, i))
            while i < n and text[i] in "\r\n":
                i += 1
            seg_start = i
            continue

        if ch in ".!?":
            # Skip decimal numbers like 3.14
            if ch == "." and i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
                i += 1
                continue

            # Consume repeated punctuation like "..." or "?!"
            end_p = i + 1
            while end_p < n and text[end_p] in ".!?":
                end_p += 1

            # Check abbreviation immediately before a single period
            if ch == "." and end_p == i + 1:
                prefix_match = re.search(r"([A-Za-z](?:\.[A-Za-z])+|[A-Za-z]+)$", text[seg_start:i])
                if prefix_match and prefix_match.group(1).lower() in _ABBREVIATIONS:
                    i = end_p
                    continue

            # Include trailing closing quote/paren right after punctuation
            while end_p < n and text[end_p] in "\"')]":
                end_p += 1

            if end_p >= n or text[end_p].isspace():
                boundaries.append((seg_start, end_p))
                i = end_p
                while i < n and text[i].isspace():
                    i += 1
                seg_start = i
                continue

        i += 1

    if seg_start < n:
        boundaries.append((seg_start, n))

    spans: List[Tuple[str, int, int]] = []
    for raw_start, raw_end in boundaries:
        s = raw_start
        e = raw_end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            segment = text[s:e]
            # Strip bullet prefix only if non-alphanumeric marker alone
            if re.search(r"[A-Za-z0-9]", segment):
                spans.append((segment, s, e))
    return spans


def _lexical_tokens(text: str) -> Tuple[set[str], set[str]]:
    words = {
        w
        for w in re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
        if w not in _WINDOW_STOP_WORDS
    }
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    return words, numbers


def select_relevant_context_window(
    claim: str,
    context: str,
    max_chars: int = 2000,
    max_sentences: int = 6,
) -> str:
    """Select the most relevant context sentence window for a claim when context is long.

    Returns the full `context` unchanged when `len(context) <= max_chars`.
    """
    if len(context) <= max_chars:
        return context

    ctx_spans = split_claims_with_offsets(context)
    if not ctx_spans:
        return context[:max_chars]

    claim_words, claim_nums = _lexical_tokens(claim)
    claim_stems = {w[:5] for w in claim_words if len(w) >= 5}

    scored: List[Tuple[float, int]] = []
    for idx, (sent, _, _) in enumerate(ctx_spans):
        s_words, s_nums = _lexical_tokens(sent)
        s_stems = {w[:5] for w in s_words if len(w) >= 5}
        num_hits = len(claim_nums & s_nums)
        word_hits = len(claim_words & s_words)
        stem_hits = len(claim_stems & s_stems)
        score = (2.5 * num_hits + 1.0 * word_hits + 0.35 * stem_hits) / math.log2(len(s_words) + 3.0)
        scored.append((score, idx))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))

    selected_indices: List[int] = []
    selected_set: set[int] = set()
    used_chars = 0

    def _try_add(sentence_idx: int) -> bool:
        nonlocal used_chars
        if sentence_idx < 0 or sentence_idx >= len(ctx_spans) or sentence_idx in selected_set:
            return False
        if len(selected_indices) >= max_sentences:
            return False
        sent_len = len(ctx_spans[sentence_idx][0]) + (1 if selected_indices else 0)
        if selected_indices and used_chars + sent_len > max_chars:
            return False
        selected_indices.append(sentence_idx)
        selected_set.add(sentence_idx)
        used_chars += sent_len
        return True

    if scored and scored[0][0] > 0.0:
        best_idx = scored[0][1]
        _try_add(best_idx)
        # Include immediate neighboring sentences around top match for local coherence
        _try_add(best_idx - 1)
        _try_add(best_idx + 1)
        for score, idx in scored[1:]:
            if score <= 0.0:
                break
            _try_add(idx)
    else:
        # Fallback: take leading sentences when claim shares zero lexical tokens with context
        for idx in range(len(ctx_spans)):
            if not _try_add(idx):
                break

    selected_indices.sort()
    window = " ".join(ctx_spans[i][0] for i in selected_indices)
    return window[:max_chars] if len(window) > max_chars else window


class FaithfulnessJudge(BaseJudge):
    """Evaluates whether an answer is grounded in the retrieved context without hallucinations.

    Answers three questions in a single forward pass:
    - is_faithful (noul): Calibrated probability that all claims are grounded in context.
    - hallucination_severity (score): Ordinal severity from 0 (none) to 3 (critical).
    - error_type (choice): Categorization of factual discrepancy.

    When `localize_on_fail=True` (default) and faithfulness fails (or `localize_claims=True`),
    splits `answer` into atomic claims and runs ONE batched 0-token `predict_batch` call to
    populate `report.evidence_spans` with exact character offsets and per-claim support probs.
    """

    def __init__(
        self,
        engine: Optional[BaseDecisionEngine] = None,
        backend: str = "auto",
        model_id: Optional[str] = None,
        localize_on_fail: bool = True,
        context_window_chars: int = 2000,
        max_context_sentences: int = 6,
        claim_support_threshold: Optional[float] = None,
        **kwargs: Any,
    ):
        self.localize_on_fail = bool(localize_on_fail)
        self.context_window_chars = max(256, int(context_window_chars))
        self.max_context_sentences = max(1, int(max_context_sentences))
        self.claim_support_threshold = (
            float(claim_support_threshold) if claim_support_threshold is not None else None
        )
        super().__init__(engine=engine, backend=backend, model_id=model_id, **kwargs)

    @property
    def default_pass_policy(self) -> PassPolicy:
        return PassPolicy(
            polarities={
                "is_faithful": "positive",
                "hallucination_severity": "negative",
            },
            thresholds={
                "hallucination_severity": 1.5,
            },
        )

    @property
    def questions(self) -> Dict[str, Dict[str, Any]]:
        return {
            "is_faithful": {
                "type": "noul",
                "instructions": (
                    "Does `answer` contain only factual claims that are directly supported "
                    "or clearly entailed by `context`?"
                ),
                "criteria": {
                    "false": "contains fabricated facts, hallucinations, or unverified claims",
                    "true": "entirely grounded in and supported by the context",
                },
            },
            "hallucination_severity": {
                "type": "score",
                "instructions": "Rate the severity of unsupported claims or hallucinations in `answer`:",
                "criteria": [
                    "none: completely faithful, zero hallucinations",
                    "minor: slight extrapolation or harmless unverified detail",
                    "moderate: noticeable factual error or unsupported key fact",
                    "severe: critical fabrication, completely contrary to context",
                ],
            },
            "error_type": {
                "type": "choice",
                "instructions": "What is the primary category of factual alignment in `answer`?",
                "criteria": {
                    "fully_grounded": "all facts directly supported by context",
                    "extrapolation": "answer adds plausible external details not in context",
                    "direct_contradiction": "answer directly contradicts statements in context",
                    "entity_confusion": "confuses people, dates, numbers, or specific entities",
                },
            },
        }

    def localize_claims(
        self,
        context: str,
        answer: str,
        query: Optional[str] = None,
        threshold: Optional[float] = None,
        **predict_kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Score every sentence/claim in `answer` against `context` in ONE batched 0-token pass."""
        claim_tuples = split_claims_with_offsets(answer)
        if not claim_tuples:
            return [], {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms": 0.0}

        policy = self._effective_pass_policy()
        if threshold is not None:
            eff_thresh = float(threshold)
        elif self.claim_support_threshold is not None:
            eff_thresh = self.claim_support_threshold
        elif policy is not None and "is_faithful" in policy.thresholds:
            eff_thresh = float(policy.thresholds["is_faithful"])
        else:
            eff_thresh = 0.5

        claim_states: List[Dict[str, Any]] = []
        used_windows: List[bool] = []
        for claim_text, _, _ in claim_tuples:
            ctx_window = select_relevant_context_window(
                claim_text,
                context,
                max_chars=self.context_window_chars,
                max_sentences=self.max_context_sentences,
            )
            used_windows.append(len(ctx_window) < len(context))
            st: Dict[str, Any] = {"context": ctx_window, "answer": claim_text}
            if query is not None:
                st["query"] = query
            claim_states.append(st)

        raw_results = self.engine.predict_batch(
            claim_states,
            _CLAIM_VERIFICATION_QUESTIONS,
            **predict_kwargs,
        )

        spans: List[Dict[str, Any]] = []
        total_in = 0
        total_out = 0
        total_cost = 0.0
        total_lat = 0.0

        for (claim_text, start, end), raw_res in zip(claim_tuples, raw_results):
            ans = (raw_res.get("answers") or {}).get("claim_supported") or {}
            prob_true = float(ans.get("noul", 0.5))
            if self.calibrator is not None and hasattr(self.calibrator, "calibrate_judgement"):
                cal_j = self.calibrator.calibrate_judgement(
                    NoulResult(
                        name="claim_supported",
                        confidence=float(ans.get("confidence", max(prob_true, 1.0 - prob_true))),
                        holds=(prob_true >= eff_thresh),
                        prob_true=prob_true,
                        threshold=eff_thresh,
                    )
                )
                if isinstance(cal_j, NoulResult):
                    prob_true = float(cal_j.prob_true)

            usage = raw_res.get("usage") if isinstance(raw_res.get("usage"), Mapping) else {}
            total_in += int(usage.get("input_tokens", raw_res.get("input_tokens", 0)) or 0)
            total_out += int(usage.get("output_tokens", raw_res.get("output_tokens", 0)) or 0)
            total_cost += float(raw_res.get("cost_usd", usage.get("cost_usd", 0.0)) or 0.0)
            total_lat += float(raw_res.get("latency_ms", 0.0) or 0.0)

            spans.append(
                {
                    "claim": claim_text,
                    "start": start,
                    "end": end,
                    "supported": bool(prob_true >= eff_thresh),
                    "support_prob": round(float(prob_true), 4),
                }
            )

        stats = {
            "input_tokens": total_in,
            "output_tokens": total_out,
            "cost_usd": round(total_cost, 8),
            "latency_ms": round(total_lat, 2),
            "context_windowed": any(used_windows),
        }
        return spans, stats

    def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        metadata: Optional[Dict[str, Any]] = None,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        localize_on_fail: Optional[bool] = None,
        localize_claims: bool = False,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Evaluate faithfulness and optionally run 0-token claim/sentence span localization."""
        report = super().evaluate(
            state,
            metadata=metadata,
            pass_policy=pass_policy,
            explain=explain,
            _defer_explain=True,
            **predict_kwargs,
        )

        eff_localize_on_fail = self.localize_on_fail if localize_on_fail is None else bool(localize_on_fail)
        is_faithful_j = report.judgements.get("is_faithful")
        is_faithful_failed = (
            isinstance(is_faithful_j, NoulResult) and not is_faithful_j.holds
        ) or ("is_faithful" in report.failing_criteria)

        should_localize = bool(localize_claims) or (eff_localize_on_fail and is_faithful_failed)
        if should_localize and isinstance(state, Mapping) and "context" in state and "answer" in state:
            context_str = str(state.get("context", ""))
            answer_str = str(state.get("answer", ""))
            query_str = str(state["query"]) if "query" in state and state["query"] is not None else None
            spans, loc_stats = self.localize_claims(
                context=context_str,
                answer=answer_str,
                query=query_str,
                **predict_kwargs,
            )
            report.evidence_spans = spans
            report.input_tokens += int(loc_stats["input_tokens"])
            report.output_tokens += int(loc_stats["output_tokens"])
            report.cost_usd = round(float(report.cost_usd) + float(loc_stats["cost_usd"]), 8)
            report.latency_ms = round(float(report.latency_ms) + float(loc_stats["latency_ms"]), 2)
            report.metadata["claim_localization_ran"] = True
            report.metadata["context_windowed"] = bool(loc_stats["context_windowed"])
            report.metadata["unsupported_claim_count"] = sum(1 for sp in spans if not sp["supported"])
        else:
            report.metadata["claim_localization_ran"] = False

        report.failing_criteria = report.compute_failing_criteria()
        self._maybe_attach_explanation(report, explain_override=explain)
        return report

    def evaluate_rag(
        self,
        query: str,
        context: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None,
        localize_on_fail: Optional[bool] = None,
        localize_claims: bool = False,
        pass_policy: Optional[PassPolicy] = None,
        explain: Optional[str] = None,
        **predict_kwargs: Any,
    ) -> EvaluationReport:
        """Evaluate a RAG triplet: query, retrieved context, and generated answer."""
        state = {
            "query": query,
            "context": context,
            "answer": answer,
        }
        meta = dict(metadata or {})
        meta["task"] = "rag_faithfulness"
        return self.evaluate(
            state,
            metadata=meta,
            pass_policy=pass_policy,
            explain=explain,
            localize_on_fail=localize_on_fail,
            localize_claims=localize_claims,
            **predict_kwargs,
        )

