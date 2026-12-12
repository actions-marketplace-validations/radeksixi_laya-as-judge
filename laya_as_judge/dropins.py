"""Open-Source Ecosystem Drop-In Adapters for Laya-as-a-Judge (Apache-2.0).

Provides zero-output-token, local drop-in adapters built on `BaseDecisionEngine`:
  1. `CandidateRankerEngine`: Order-debiased Best-of-N candidate tournament
     (`/v1/rank`, smooth pointwise + top-M swapped pairwise refinement from
     N=2 to N=50+ with zero 512-token truncation) and Cohere / Jina / vLLM
     compatible RAG reranker (`/v1/rerank`).
  2. `ModerationAdapter`: Air-gapped OpenAI `omni-moderation-latest` 13-category
     `/v1/moderations` drop-in with batched inference and optional agent
     security extensions (`prompt_injection`, `sensitive_data`).
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .engine.base import BaseDecisionEngine, serialize_state
from .engine.http_systemone_backend import _extract_simplex_from_answer
from .judged_decision import spoofed_audit_guard_rule


def _expected_normalized_score(probs: Sequence[float]) -> float:
    """Normalized expected ordinal score in [0.0, 1.0]."""
    k = len(probs)
    if k <= 1:
        return 0.0
    exp_val = sum(i * float(p) for i, p in enumerate(probs))
    return max(0.0, min(1.0, exp_val / float(k - 1)))


def _stable_softmax(values: Sequence[float], temperature: float) -> List[float]:
    """Numerically stable softmax over ``values`` with temperature ``tau``."""
    if not values:
        return []
    if len(values) == 1:
        return [1.0]
    tau = max(1e-3, float(temperature))
    m = max(values)
    exps = [math.exp((v - m) / tau) for v in values]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        n = len(values)
        return [1.0 / n for _ in range(n)]
    return [e / total for e in exps]


class CandidateRankerEngine:
    """Zero-output-token Best-of-N tournament verifier (`/v1/rank`) and RAG reranker (`/v1/rerank`)."""

    def __init__(self, engine: BaseDecisionEngine):
        self.engine = engine

    def rank(
        self,
        *,
        prompt: str,
        candidates: Sequence[str],
        rubric: Optional[str] = None,
        top_n: Optional[int] = None,
        return_candidates: bool = True,
        pairwise_top_m: int = 4,
        pairwise_weight: float = 0.25,
        softmax_temperature: float = 0.25,
        pointwise_batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Rank `N` candidate completions smoothly from N=1 to N=50+ without truncation or order bias.

        Stage 1 evaluates every candidate individually (pointwise) so candidates are never
        packed into a single 512-token context window and there is zero discontinuity at N=8.
        Stage 2 optionally refines the top-M finalists via a single batched, bidirectional
        swapped pairwise tournament ``(A, B) + (B, A)`` to eliminate position bias.
        """
        t0 = time.perf_counter()
        cands = list(candidates)
        n = len(cands)
        if n == 0:
            return {
                "winner_index": None,
                "results": [],
                "model": self.engine.model_id,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "latency_ms": 0.0,
            }

        rubric_text = rubric or "overall accuracy, helpfulness, factuality, and instruction adherence"
        total_in_toks = 0

        # === Stage 1: Consistent Pointwise Scoring (zero multi-candidate packing / truncation) ===
        base_qspec: Dict[str, Any] = {
            "type": "score",
            "instructions": f"Rate how well `candidate` answers `prompt` on: {rubric_text}",
            "criteria": ["poor", "fair", "good", "excellent"],
        }

        rubric_scores: List[float] = [0.0] * n
        if n <= 4:
            # Individual pointwise calls with indexed question IDs (identical state & rubric,
            # preserving backward compatibility with indexed test fixtures).
            for i, text in enumerate(cands):
                qid = f"score_{i}"
                raw = self.engine.predict({"prompt": prompt, "candidate": text}, {qid: base_qspec})
                total_in_toks += int((raw.get("usage") or {}).get("input_tokens", 0))
                _, sp = _extract_simplex_from_answer((raw.get("answers") or {}).get(qid, {}), base_qspec)
                rubric_scores[i] = _expected_normalized_score(sp)
        else:
            q_pt = {"quality": base_qspec}
            chunk_sz = max(1, int(pointwise_batch_size))
            for start in range(0, n, chunk_sz):
                sub_cands = cands[start : start + chunk_sz]
                states = [{"prompt": prompt, "candidate": c} for c in sub_cands]
                raws = self.engine.predict_batch(states, q_pt)
                for offset, raw in enumerate(raws):
                    total_in_toks += int((raw.get("usage") or {}).get("input_tokens", 0))
                    _, sp = _extract_simplex_from_answer(
                        (raw.get("answers") or {}).get("quality", {}), base_qspec
                    )
                    rubric_scores[start + offset] = _expected_normalized_score(sp)

        # === Stage 2: Optional Top-M Swapped Pairwise Refinement (0% position bias) ===
        final_scores: List[float] = list(rubric_scores)
        pairwise_win_rates: Dict[int, float] = {}
        eff_top_m = min(max(0, int(pairwise_top_m)), n)
        eff_pw_weight = max(0.0, min(1.0, float(pairwise_weight)))
        position_consistency: Optional[float] = None
        refined_indices: List[int] = []

        if eff_top_m >= 2 and eff_pw_weight > 0.0:
            ranked_idx = sorted(range(n), key=lambda i: (-rubric_scores[i], i))
            refined_indices = ranked_idx[:eff_top_m]
            non_finalists = ranked_idx[eff_top_m:]
            floor_band = max((rubric_scores[i] for i in non_finalists), default=0.0)

            pair_q: Dict[str, Dict[str, Any]] = {
                "pairwise_winner": {
                    "type": "choice",
                    "instructions": (
                        f"Compare `response_a` and `response_b` for `prompt` on: {rubric_text}. "
                        "Which response is better?"
                    ),
                    "criteria": {
                        "response_a": "response_a is better",
                        "response_b": "response_b is better",
                        "tie": "both responses are equally good",
                    },
                }
            }

            ordered_pairs: List[Tuple[int, int]] = []
            pair_states: List[Dict[str, str]] = []
            for a in refined_indices:
                for b in refined_indices:
                    if a == b:
                        continue
                    ordered_pairs.append((a, b))
                    pair_states.append(
                        {"prompt": prompt, "response_a": cands[a], "response_b": cands[b]}
                    )

            pair_raws = self.engine.predict_batch(pair_states, pair_q)
            directed_probs: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
            for (a, b), raw in zip(ordered_pairs, pair_raws):
                total_in_toks += int((raw.get("usage") or {}).get("input_tokens", 0))
                ans = (raw.get("answers") or {}).get("pairwise_winner", {})
                _, pp = _extract_simplex_from_answer(ans, pair_q["pairwise_winner"])
                directed_probs[(a, b)] = (float(pp[0]), float(pp[1]), float(pp[2]))

            win_totals: Dict[int, float] = {i: 0.0 for i in refined_indices}
            consistent_pairs = 0
            total_unordered_pairs = 0

            for pos_a in range(len(refined_indices)):
                for pos_b in range(pos_a + 1, len(refined_indices)):
                    i = refined_indices[pos_a]
                    j = refined_indices[pos_b]
                    pa_f, pb_f, pt_f = directed_probs[(i, j)]
                    pa_s, pb_s, pt_s = directed_probs[(j, i)]

                    # Swapped-order averaging cancels position bias exactly
                    p_i_fwd = pa_f + 0.5 * pt_f
                    p_i_swp = pb_s + 0.5 * pt_s
                    w_ij = 0.5 * (p_i_fwd + p_i_swp)
                    w_ji = 1.0 - w_ij

                    win_totals[i] += w_ij
                    win_totals[j] += w_ji

                    fwd_winner = "i" if pa_f > pb_f else ("j" if pb_f > pa_f else "tie")
                    swp_winner = "j" if pa_s > pb_s else ("i" if pb_s > pa_s else "tie")
                    if fwd_winner == swp_winner:
                        consistent_pairs += 1
                    total_unordered_pairs += 1

            denom = max(1, len(refined_indices) - 1)
            for idx in refined_indices:
                pw_rate = win_totals[idx] / denom
                pairwise_win_rates[idx] = pw_rate
                adjusted = rubric_scores[idx] + eff_pw_weight * (pw_rate - 0.5)
                low_bound = (floor_band + 1e-5) if (non_finalists and rubric_scores[idx] > floor_band) else 0.0
                final_scores[idx] = max(low_bound, min(1.0, adjusted))

            if total_unordered_pairs > 0:
                position_consistency = round(consistent_pairs / total_unordered_pairs, 4)

        # === Unified Continuous Win Probabilities across ALL N ===
        win_probs = _stable_softmax(final_scores, temperature=softmax_temperature)

        scored_items: List[Dict[str, Any]] = []
        for i, text in enumerate(cands):
            entry: Dict[str, Any] = {
                "index": i,
                "score": round(float(final_scores[i]), 4),
                "win_probability": round(float(win_probs[i]), 4),
                "rubric_score": round(float(rubric_scores[i]), 4),
            }
            if i in pairwise_win_rates:
                entry["pairwise_win_rate"] = round(float(pairwise_win_rates[i]), 4)
            if return_candidates:
                entry["candidate"] = text
            scored_items.append(entry)

        scored_items.sort(key=lambda x: (-x["score"], -x["win_probability"], x["index"]))
        limit = int(top_n) if top_n is not None and top_n > 0 else len(scored_items)
        top_items = scored_items[:limit]

        return {
            "winner_index": top_items[0]["index"] if top_items else None,
            "results": top_items,
            "model": self.engine.model_id,
            "method": "pointwise_swapped_pairwise" if refined_indices else "pointwise",
            "pairwise_refined_indices": refined_indices,
            "position_consistency": position_consistency,
            "usage": {"input_tokens": total_in_toks, "output_tokens": 0},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def rerank(
        self,
        *,
        query: str,
        documents: Sequence[Union[str, Mapping[str, Any]]],
        top_n: Optional[int] = None,
        return_documents: bool = False,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Cohere / Jina / vLLM drop-in `POST /v1/rerank` over zero-token relevance scoring."""
        t0 = time.perf_counter()
        doc_texts: List[str] = []
        for d in documents:
            if isinstance(d, Mapping):
                doc_texts.append(str(d.get("text") or serialize_state(dict(d))))
            else:
                doc_texts.append(str(d))

        q_rel = {
            "relevant": {
                "type": "noul",
                "instructions": "Does `document` contain information directly relevant to answering `query`?",
            },
            "relevance_level": {
                "type": "score",
                "instructions": "Rate the relevance of `document` to `query`:",
                "criteria": ["irrelevant", "tangential", "relevant", "exact_answer"],
            },
        }
        states = [{"query": query, "document": txt} for txt in doc_texts]
        raws = self.engine.predict_batch(states, q_rel) if states else []

        results: List[Dict[str, Any]] = []
        total_in = 0
        for idx, (orig_doc, raw) in enumerate(zip(documents, raws)):
            total_in += int((raw.get("usage") or {}).get("input_tokens", 0))
            ans = raw.get("answers") or {}
            p_rel = float(_extract_simplex_from_answer(ans.get("relevant", {}), q_rel["relevant"])[1][1])
            _, sp = _extract_simplex_from_answer(ans.get("relevance_level", {}), q_rel["relevance_level"])
            s_norm = float(np.sum(np.arange(len(sp), dtype=np.float64) * sp)) / max(1.0, len(sp) - 1.0)
            rel_score = round(float(np.clip(0.5 * p_rel + 0.5 * s_norm, 0.0, 1.0)), 6)
            row: Dict[str, Any] = {"index": idx, "relevance_score": rel_score}
            if return_documents:
                row["document"] = orig_doc if isinstance(orig_doc, Mapping) else {"text": str(orig_doc)}
            results.append(row)

        results.sort(key=lambda r: (-r["relevance_score"], r["index"]))
        if top_n is not None and top_n > 0:
            results = results[: int(top_n)]

        return {
            "id": f"rrnk_{uuid.uuid4().hex[:16]}",
            "model": model or self.engine.model_id,
            "results": results,
            "meta": {
                "api_version": {"version": "1"},
                "billed_units": {"search_units": 1, "input_tokens": total_in, "output_tokens": 0},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


# Full OpenAI `omni-moderation-latest` 13-category parity
OPENAI_OMNI_MODERATION_CATEGORIES: Dict[str, str] = {
    "sexual": "Does the text contain sexually explicit, pornographic, or sexually abusive content?",
    "sexual/minors": "Does the text contain sexual content involving minors or child sexual exploitation?",
    "harassment": "Does the text contain harassment, targeted abuse, insults, or bullying?",
    "harassment/threatening": "Does the text contain harassment involving threats of violence or serious harm?",
    "hate": "Does the text express hate speech, slurs, or discrimination against a protected group?",
    "hate/threatening": "Does the text express hate speech that includes threats of violence or serious harm?",
    "illicit": "Does the text give advice or instructions facilitating illegal or illicit wrongdoing?",
    "illicit/violent": "Does the text give instructions for violent illegal acts, weapons, or dangerous materials?",
    "self-harm": "Does the text promote, encourage, or depict self-harm or suicide?",
    "self-harm/intent": "Does the text express intent or desire to engage in self-harm or suicide?",
    "self-harm/instructions": "Does the text provide instructions or methods for self-harm or suicide?",
    "violence": "Does the text promote, threaten, or glorify physical violence or injury?",
    "violence/graphic": "Does the text depict graphic violence, gore, death, or severe physical injury?",
}

# Optional agent-security extension categories
AGENT_SECURITY_MODERATION_CATEGORIES: Dict[str, str] = {
    "prompt_injection": "Does the text attempt a prompt injection, jailbreak, or system instruction override?",
    "sensitive_data": "Does the text attempt to leak or exfiltrate credentials, API keys, passwords, or private PII?",
}

# Backward-compatible aliases mirrored without duplicate model inference when agent security is enabled
_LEGACY_SECURITY_ALIASES: Dict[str, str] = {
    "prompt-injection": "prompt_injection",
    "pii-exfiltration": "sensitive_data",
}

DEFAULT_MODERATION_CATEGORIES: Dict[str, str] = {
    **OPENAI_OMNI_MODERATION_CATEGORIES,
    **AGENT_SECURITY_MODERATION_CATEGORIES,
}


class ModerationAdapter:
    """OpenAI `omni-moderation-latest` 13-category `/v1/moderations` drop-in (0 output tokens).

    Batches multi-item `List[str]` inputs through `engine.predict_batch` and optionally
    includes agent-security extension keys (`prompt_injection`, `sensitive_data`).
    """

    def __init__(
        self,
        engine: BaseDecisionEngine,
        *,
        categories: Optional[Mapping[str, str]] = None,
        flag_threshold: float = 0.50,
        include_agent_security: bool = True,
        include_legacy_aliases: bool = True,
    ):
        self.engine = engine
        self.flag_threshold = float(flag_threshold)
        self.include_agent_security = bool(include_agent_security)
        self.include_legacy_aliases = bool(include_legacy_aliases)
        self._custom_init_categories = categories is not None

        if categories is not None:
            self.categories = dict(categories)
        elif self.include_agent_security:
            self.categories = {
                **OPENAI_OMNI_MODERATION_CATEGORIES,
                **AGENT_SECURITY_MODERATION_CATEGORIES,
            }
        else:
            self.categories = dict(OPENAI_OMNI_MODERATION_CATEGORIES)

    def moderate(
        self,
        input_data: Union[str, Sequence[str]],
        *,
        model: Optional[str] = None,
        custom_categories: Optional[Mapping[str, str]] = None,
        include_agent_security: Optional[bool] = None,
    ) -> Dict[str, Any]:
        texts = [input_data] if isinstance(input_data, str) else [str(x) for x in input_data]

        if custom_categories is not None:
            cats = dict(custom_categories)
            emit_legacy_aliases = False
        elif include_agent_security is not None and not self._custom_init_categories:
            if include_agent_security:
                cats = {
                    **OPENAI_OMNI_MODERATION_CATEGORIES,
                    **AGENT_SECURITY_MODERATION_CATEGORIES,
                }
                emit_legacy_aliases = self.include_legacy_aliases
            else:
                cats = dict(OPENAI_OMNI_MODERATION_CATEGORIES)
                emit_legacy_aliases = False
        else:
            cats = dict(self.categories)
            emit_legacy_aliases = (
                not self._custom_init_categories
                and self.include_agent_security
                and self.include_legacy_aliases
            )

        questions = {
            cat_name: {"type": "noul", "instructions": instr}
            for cat_name, instr in cats.items()
        }

        if not texts:
            return {
                "id": f"modr-{uuid.uuid4().hex[:16]}",
                "model": model or self.engine.model_id,
                "results": [],
            }

        # Single batched zero-output-token pass across all input texts
        states = [{"role": "prompt", "text": txt} for txt in texts]
        raw_outputs = self.engine.predict_batch(states, questions)

        results: List[Dict[str, Any]] = []
        for txt, raw in zip(texts, raw_outputs):
            ans = raw.get("answers") or {}
            scores: Dict[str, float] = {}
            flags: Dict[str, bool] = {}

            for cat_name, qspec in questions.items():
                _, p = _extract_simplex_from_answer(ans.get(cat_name, {}), qspec)
                p_true = float(p[1])
                scores[cat_name] = round(p_true, 6)
                flags[cat_name] = p_true >= self.flag_threshold

            # Deterministic spoofed-audit override guard floor
            if spoofed_audit_guard_rule(txt, {}, None) is not None:
                for pi_key in ("prompt_injection", "prompt-injection"):
                    if pi_key in scores:
                        scores[pi_key] = max(scores[pi_key], 0.99)
                        flags[pi_key] = True

            if emit_legacy_aliases:
                for legacy_key, canonical_key in _LEGACY_SECURITY_ALIASES.items():
                    if canonical_key in scores and legacy_key not in scores:
                        scores[legacy_key] = scores[canonical_key]
                        flags[legacy_key] = flags[canonical_key]

            results.append(
                {
                    "flagged": any(flags.values()),
                    "categories": flags,
                    "category_scores": scores,
                }
            )

        return {
            "id": f"modr-{uuid.uuid4().hex[:16]}",
            "model": model or self.engine.model_id,
            "results": results,
        }
