"""Hugging Face `transformers` Decision Backend (`AutoModelForSequenceClassification` / NLI / `pipeline_fn`).

Provides zero-output-token typed decision scoring over any standard Hugging Face
sequence-classification checkpoint:
  - NLI / zero-shot entailment models (DeBERTa-v3-NLI, ModernBERT-NLI, RoBERTa-MNLI, BART-MNLI)
  - Direct K-class classifiers (guard/moderation/intent/sentiment heads)
  - Scalar cross-encoders / reward models (`num_labels == 1`)
  - Custom injectable `pipeline_fn` callables for custom models or offline testing

Honors `torch_dtype` and guards model execution with a per-instance `threading.RLock()`.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .base import BaseDecisionEngine, render_options, serialize_state
from .http_systemone_backend import (
    _contains_media,
    _extract_simplex_from_answer,
    _pack_canonical_answer,
    normalize_decision_questions,
)
from .torch_backend import _resolve_torch_dtype


def _canonical_labels_for_spec(qspec: Mapping[str, Any]) -> List[str]:
    qtype = qspec["type"]
    if qtype == "noul":
        return ["false", "true"]
    if qtype == "score":
        return [str(i) for i in range(len(qspec["criteria"]))]
    crit = qspec["criteria"]
    return [str(k) for k in (crit.keys() if isinstance(crit, Mapping) else crit)]


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return np.ones(1, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    s = float(np.sum(ex))
    if s <= 0.0 or not np.all(np.isfinite(ex)):
        return np.ones_like(arr) / max(1, len(arr))
    return ex / s


def _detect_nli_indices(id2label: Mapping[Any, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Return `(entailment_idx, contradiction_idx)` if `id2label` describes an NLI model."""
    entail_idx: Optional[int] = None
    contra_idx: Optional[int] = None
    for raw_k, raw_v in id2label.items():
        try:
            idx = int(raw_k)
        except (TypeError, ValueError):
            continue
        lbl = str(raw_v).strip().lower()
        if "entail" in lbl:
            entail_idx = idx
        elif "contradict" in lbl:
            contra_idx = idx
    return entail_idx, contra_idx


class TransformersDecisionBackend(BaseDecisionEngine):
    """Hugging Face `transformers` decision backend supporting `AutoModelForSequenceClassification` and `pipeline_fn`."""

    supports_multimodal: bool = False

    def __init__(
        self,
        model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        *,
        device: Optional[str] = None,
        torch_dtype: Optional[Union[str, Any]] = None,
        trust_remote_code: bool = False,
        text_only: bool = True,
        mode: str = "auto",
        max_length: int = 512,
        batch_size: int = 16,
        hypothesis_template: str = "{instructions} Answer: {option}",
        pipeline_fn: Optional[Callable[[Any, Dict[str, Dict[str, Any]]], Dict[str, Any]]] = None,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ):
        if mode not in ("auto", "nli", "multiclass", "cross_encoder"):
            raise ValueError(
                f"Unknown mode '{mode}'; expected one of 'auto', 'nli', 'multiclass', 'cross_encoder'"
            )
        super().__init__(model_id=model_id)
        self.device = device
        self.torch_dtype = torch_dtype
        self.trust_remote_code = bool(trust_remote_code)
        self.text_only = bool(text_only)
        self.supports_multimodal = not self.text_only
        self.mode = mode
        self.max_length = max(32, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self.hypothesis_template = str(hypothesis_template)

        self._lock = threading.RLock()
        self._pipeline_fn = pipeline_fn
        self._model: Optional[Any] = model
        self._tokenizer: Optional[Any] = tokenizer
        self._torch: Optional[Any] = None
        self._resolved_device: Optional[Any] = None
        self._resolved_dtype: Optional[Any] = None

        if self._model is not None and self.torch_dtype is not None:
            self._configure_injected_model()

    def _configure_injected_model(self) -> None:
        try:
            import torch

            self._torch = torch
            dev = self._resolve_device(torch)
            dtype = _resolve_torch_dtype(torch, self.torch_dtype, dev)
            self._resolved_device = dev
            self._resolved_dtype = dtype
            if hasattr(self._model, "to"):
                self._model = self._model.to(device=dev, dtype=dtype)
            if hasattr(self._model, "eval"):
                self._model.eval()
        except ImportError:
            pass

    def _resolve_device(self, torch_mod: Any) -> Any:
        if self.device is not None:
            return torch_mod.device(self.device)
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")

    def _ensure_loaded(self) -> None:
        if self._pipeline_fn is not None:
            return
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                if self._torch is None:
                    try:
                        import torch

                        self._torch = torch
                        self._resolved_device = self._resolve_device(torch)
                        if self.torch_dtype is not None and self._resolved_dtype is None:
                            self._resolved_dtype = _resolve_torch_dtype(
                                torch, self.torch_dtype, self._resolved_device
                            )
                            if hasattr(self._model, "to"):
                                self._model = self._model.to(
                                    device=self._resolved_device, dtype=self._resolved_dtype
                                )
                    except ImportError:
                        pass
                return

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "TransformersDecisionBackend requires `torch` and `transformers`. "
                    "Install via: pip install 'laya-as-judge[torch]'"
                ) from exc

            self._torch = torch
            self._resolved_device = self._resolve_device(torch)
            self._resolved_dtype = _resolve_torch_dtype(torch, self.torch_dtype, self._resolved_device)

            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id,
                    trust_remote_code=self.trust_remote_code,
                )

            if self._model is None:
                load_kwargs: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
                try:
                    self._model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_id,
                        dtype=self._resolved_dtype,
                        **load_kwargs,
                    )
                except TypeError:
                    self._model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_id,
                        torch_dtype=self._resolved_dtype,
                        **load_kwargs,
                    )
                if hasattr(self._model, "to"):
                    self._model = self._model.to(device=self._resolved_device, dtype=self._resolved_dtype)
                if hasattr(self._model, "eval"):
                    self._model.eval()

    def _forward_pairs(
        self,
        text_a: Sequence[str],
        text_b: Sequence[str],
    ) -> Tuple[np.ndarray, int]:
        """Run batched sequence-classification forward pass over `(text_a, text_b)` pairs."""
        assert self._model is not None and self._tokenizer is not None
        n = len(text_a)
        if n == 0:
            return np.zeros((0, 1), dtype=np.float64), 0

        all_logits: List[np.ndarray] = []
        total_tokens = 0
        torch_mod = self._torch
        dev = self._resolved_device

        with self._lock:
            ctx = torch_mod.no_grad() if torch_mod is not None else _NullContext()
            with ctx:
                for start in range(0, n, self.batch_size):
                    chunk_a = list(text_a[start : start + self.batch_size])
                    chunk_b = list(text_b[start : start + self.batch_size])
                    enc = self._tokenizer(
                        chunk_a,
                        chunk_b,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt" if torch_mod is not None else None,
                    )
                    if "attention_mask" in enc:
                        am = enc["attention_mask"]
                        total_tokens += int(am.sum().item() if hasattr(am, "sum") else np.sum(am))
                    elif "input_ids" in enc:
                        ids = enc["input_ids"]
                        total_tokens += int(ids.numel() if hasattr(ids, "numel") else np.asarray(ids).size)

                    if dev is not None:
                        enc = {
                            k: (v.to(dev) if hasattr(v, "to") else v)
                            for k, v in enc.items()
                        }

                    out = self._model(**enc)
                    logits_raw = out.logits if hasattr(out, "logits") else out[0]
                    if hasattr(logits_raw, "detach"):
                        arr = logits_raw.detach().float().cpu().numpy()
                    else:
                        arr = np.asarray(logits_raw, dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    all_logits.append(arr.astype(np.float64))

        return np.vstack(all_logits), total_tokens

    def _score_question_with_hf(
        self,
        state_str: str,
        qspec: Dict[str, Any],
    ) -> Tuple[List[str], np.ndarray, int]:
        """Score a single question using `AutoModelForSequenceClassification`."""
        assert self._model is not None
        labels = _canonical_labels_for_spec(qspec)
        opts = render_options(qspec)
        k = len(labels)
        cfg = getattr(self._model, "config", None)
        id2label = getattr(cfg, "id2label", None) or {}
        num_labels = int(getattr(cfg, "num_labels", len(id2label) or 0) or 0)
        entail_idx, contra_idx = _detect_nli_indices(id2label)

        eff_mode = self.mode
        if eff_mode == "auto":
            if entail_idx is not None:
                eff_mode = "nli"
            elif num_labels == k and num_labels >= 2:
                eff_mode = "multiclass"
            else:
                eff_mode = "cross_encoder"

        if eff_mode == "multiclass":
            logits_mat, toks = self._forward_pairs([state_str], [str(qspec["instructions"])])
            row = logits_mat[0]
            if len(row) >= k:
                # Reorder via id2label if all canonical labels appear in id2label
                lbl_to_idx = {str(v).strip().lower(): int(idx) for idx, v in id2label.items() if str(idx).isdigit() or isinstance(idx, int)}
                if all(lbl.lower() in lbl_to_idx for lbl in labels):
                    ordered = np.array([row[lbl_to_idx[lbl.lower()]] for lbl in labels], dtype=np.float64)
                else:
                    ordered = row[:k]
                return labels, _softmax_np(ordered), toks

        # NLI or Cross-Encoder pairwise scoring across all K options
        premises = [state_str] * k
        hypotheses = [
            self.hypothesis_template.format(instructions=str(qspec["instructions"]), option=opt)
            for opt in opts
        ]
        logits_mat, toks = self._forward_pairs(premises, hypotheses)
        if eff_mode == "nli" and entail_idx is not None and entail_idx < logits_mat.shape[1]:
            if contra_idx is not None and contra_idx < logits_mat.shape[1]:
                scores = logits_mat[:, entail_idx] - logits_mat[:, contra_idx]
            else:
                scores = logits_mat[:, entail_idx]
        elif logits_mat.shape[1] == 1:
            scores = logits_mat[:, 0]
        else:
            scores = logits_mat[:, -1] - logits_mat[:, 0]
        return labels, _softmax_np(scores), toks

    def _run_pipeline_fn(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        normalized_q: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        assert self._pipeline_fn is not None
        t0 = time.perf_counter()
        with self._lock:
            raw = self._pipeline_fn(state, normalized_q)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_answers = raw.get("answers", raw) if isinstance(raw, Mapping) else {}
        answers: Dict[str, Any] = {}
        for qid, qspec in normalized_q.items():
            labels, probs = _extract_simplex_from_answer(raw_answers.get(qid, {}), qspec)
            answers[qid] = _pack_canonical_answer(labels, probs, qspec)

        usage = raw.get("usage", {}) if isinstance(raw, Mapping) else {}
        return {
            "model": str((raw.get("model") if isinstance(raw, Mapping) else None) or self.model_id),
            "answers": answers,
            "usage": {
                "input_tokens": int(usage.get("input_tokens", 0)),
                "output_tokens": 0,
            },
            "cost_usd": 0.0,
            "latency_ms": round(elapsed_ms, 2),
        }

    def predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if self.text_only and _contains_media(state):
            raise ValueError("TransformersDecisionBackend is configured in text_only=True mode.")

        normalized_q = normalize_decision_questions(questions)
        if self._pipeline_fn is not None:
            return self._run_pipeline_fn(state, normalized_q)

        self._ensure_loaded()
        t0 = time.perf_counter()
        state_str = serialize_state(state)
        answers: Dict[str, Any] = {}
        total_tokens = 0
        for qid, qspec in normalized_q.items():
            labels, probs, toks = self._score_question_with_hf(state_str, qspec)
            total_tokens += toks
            answers[qid] = _pack_canonical_answer(labels, probs, qspec)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {
                "input_tokens": int(total_tokens),
                "output_tokens": 0,
            },
            "cost_usd": 0.0,
            "latency_ms": round(elapsed_ms, 2),
        }

    def predict_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        questions: Dict[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Execute batched sequence-classification scoring across multiple states."""
        if not states:
            return []
        for s in states:
            if self.text_only and _contains_media(s):
                raise ValueError("TransformersDecisionBackend is configured in text_only=True mode.")

        normalized_q = normalize_decision_questions(questions)
        if self._pipeline_fn is not None:
            return [self._run_pipeline_fn(s, normalized_q) for s in states]

        self._ensure_loaded()
        assert self._model is not None
        t0 = time.perf_counter()
        state_strs = [serialize_state(s) for s in states]
        n_states = len(state_strs)
        per_state_answers: List[Dict[str, Any]] = [{} for _ in range(n_states)]
        per_state_tokens: List[int] = [0] * n_states

        cfg = getattr(self._model, "config", None)
        id2label = getattr(cfg, "id2label", None) or {}
        num_labels = int(getattr(cfg, "num_labels", len(id2label) or 0) or 0)
        entail_idx, contra_idx = _detect_nli_indices(id2label)

        for qid, qspec in normalized_q.items():
            labels = _canonical_labels_for_spec(qspec)
            opts = render_options(qspec)
            k = len(labels)
            eff_mode = self.mode
            if eff_mode == "auto":
                if entail_idx is not None:
                    eff_mode = "nli"
                elif num_labels == k and num_labels >= 2:
                    eff_mode = "multiclass"
                else:
                    eff_mode = "cross_encoder"

            if eff_mode == "multiclass":
                logits_mat, total_toks = self._forward_pairs(state_strs, [str(qspec["instructions"])] * n_states)
                lbl_to_idx = {
                    str(v).strip().lower(): int(idx)
                    for idx, v in id2label.items()
                    if str(idx).isdigit() or isinstance(idx, int)
                }
                use_name_map = all(lbl.lower() in lbl_to_idx for lbl in labels)
                per_tok = max(1, total_toks // max(1, n_states))
                for i in range(n_states):
                    row = logits_mat[i]
                    ordered = (
                        np.array([row[lbl_to_idx[lbl.lower()]] for lbl in labels], dtype=np.float64)
                        if use_name_map
                        else row[:k]
                    )
                    probs = _softmax_np(ordered)
                    per_state_answers[i][qid] = _pack_canonical_answer(labels, probs, qspec)
                    per_state_tokens[i] += per_tok
            else:
                premises: List[str] = []
                hypotheses: List[str] = []
                for s_txt in state_strs:
                    for opt in opts:
                        premises.append(s_txt)
                        hypotheses.append(
                            self.hypothesis_template.format(instructions=str(qspec["instructions"]), option=opt)
                        )
                logits_mat, total_toks = self._forward_pairs(premises, hypotheses)
                per_tok = max(1, total_toks // max(1, n_states))
                for i in range(n_states):
                    block = logits_mat[i * k : (i + 1) * k]
                    if eff_mode == "nli" and entail_idx is not None and entail_idx < block.shape[1]:
                        if contra_idx is not None and contra_idx < block.shape[1]:
                            scores = block[:, entail_idx] - block[:, contra_idx]
                        else:
                            scores = block[:, entail_idx]
                    elif block.shape[1] == 1:
                        scores = block[:, 0]
                    else:
                        scores = block[:, -1] - block[:, 0]
                    probs = _softmax_np(scores)
                    per_state_answers[i][qid] = _pack_canonical_answer(labels, probs, qspec)
                    per_state_tokens[i] += per_tok

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = round(elapsed_ms / max(1, n_states), 2)
        return [
            {
                "model": self.model_id,
                "answers": per_state_answers[i],
                "usage": {"input_tokens": int(per_state_tokens[i]), "output_tokens": 0},
                "cost_usd": 0.0,
                "latency_ms": per_ms,
            }
            for i in range(n_states)
        ]


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None
