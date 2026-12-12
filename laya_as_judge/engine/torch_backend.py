"""PyTorch / Transformers / Upstream Laya backend for Linux and NVIDIA/AMD/CPU hardware."""

from __future__ import annotations

import json
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .base import (
    QTYPES,
    QTYPE_NAMES,
    BaseDecisionEngine,
    confidence_from_probs,
    render_options,
    serialize_state,
    validate_question_spec,
)


def _temp_bucket(qtype: int, k: int) -> str:
    """Cardinality temperature bucket matching upstream Laya checkpoints."""
    size = "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"
    return f"{QTYPE_NAMES[int(qtype)]}:{size}"


def _resolve_torch_dtype(torch_mod: Any, torch_dtype: Optional[Union[str, Any]], device: Any) -> Any:
    """Resolve a user-supplied dtype string/object into a concrete `torch.dtype`."""
    if torch_dtype is None:
        return torch_mod.float16 if getattr(device, "type", "cpu") in ("cuda", "mps") else torch_mod.float32
    if isinstance(torch_dtype, torch_mod.dtype):
        return torch_dtype
    name = str(torch_dtype).strip().lower()
    if name == "auto":
        return torch_mod.float16 if getattr(device, "type", "cpu") in ("cuda", "mps") else torch_mod.float32
    mapping = {
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "half": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
        "float": torch_mod.float32,
    }
    if name not in mapping:
        raise ValueError(
            f"Unsupported torch_dtype '{torch_dtype}'; expected one of 'auto', 'float16', 'bfloat16', 'float32'"
        )
    return mapping[name]


def _max_options_per_chunk(max_len: int, head_max_len: int, min_tokens_per_opt: int = 4) -> Tuple[int, int]:
    """Compute `(max_opts_per_chunk, eff_head_max_len)` preserving a guaranteed state token budget."""
    ml = max(32, int(max_len))
    # Guarantee state retains at least min(128, ml // 2) tokens even when head_max_len is large
    min_state_tokens = min(128, ml // 2)
    eff_head_max_len = min(max(32, int(head_max_len)), max(32, ml - min_state_tokens))
    min_head_tokens = min(24, max(8, eff_head_max_len // 8))
    eff_opt_budget = max(8, eff_head_max_len - min_head_tokens - 3)
    max_opts = max(2, eff_opt_budget // max(2, int(min_tokens_per_opt)))
    return max_opts, eff_head_max_len


def _build_decision_model_class(torch_mod: Any, nn_mod: Any) -> Any:
    """Create the Laya `_DecisionModel` nn.Module class with `kmax=1` and dtype guards."""

    class _DecisionModel(nn_mod.Module):
        def __init__(self, enc: Any, head_layers: int, n_act: int) -> None:
            super().__init__()
            self.encoder = enc
            d = enc.config.hidden_size
            nhead = max(1, d // 64)
            layer = nn_mod.TransformerEncoderLayer(
                d, nhead, 4 * d, 0.1, batch_first=True, norm_first=True
            )
            self.head = (
                nn_mod.TransformerEncoder(layer, head_layers, enable_nested_tensor=False)
                if head_layers > 0
                else None
            )
            self.type_emb = nn_mod.Embedding(3, d)
            self.scorer = nn_mod.Sequential(nn_mod.LayerNorm(d), nn_mod.Linear(d, d), nn_mod.GELU(), nn_mod.Linear(d, 1))
            self.act_head = nn_mod.Sequential(nn_mod.Linear(d + 4, 256), nn_mod.GELU(), nn_mod.Linear(256, n_act))
            self.register_buffer("temperature", torch_mod.ones(3))

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any,
            marker_pos: Any,
            marker_mask: Any,
            qtype: Any,
        ) -> Any:
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = h + self.type_emb(qtype)[:, None, :].to(h.dtype)
            if self.head is not None:
                pad = ~attention_mask.bool()
                for lyr in self.head.layers:
                    h = lyr(h, src_key_padding_mask=pad)
            idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
            m = torch_mod.gather(h, 1, idx)
            logits = self.scorer(m).squeeze(-1).float()
            logits = logits.masked_fill(~marker_mask, -1e4)
            p = torch_mod.softmax(logits.detach(), -1)
            k = marker_mask.sum(-1).clamp(min=2).float()
            ent = -(p * torch_mod.log(p.clamp_min(1e-9))).sum(-1) / torch_mod.log(k)
            if p.size(-1) >= 2:
                top2 = p.topk(2, -1).values
                top1_v = top2[:, 0]
                margin_v = top2[:, 0] - top2[:, 1]
            elif p.size(-1) == 1:
                top1_v = p[:, 0]
                margin_v = p[:, 0]
            else:
                top1_v = torch_mod.ones(p.size(0), device=p.device, dtype=torch_mod.float32)
                margin_v = top1_v
            feats = torch_mod.stack([top1_v, margin_v, ent, k / 255.0], -1)
            pooled = h[:, 0].float()
            act_in = torch_mod.cat([pooled, feats], -1)
            act_weight_dtype = self.act_head[0].weight.dtype
            act_logits = self.act_head(act_in.to(act_weight_dtype)).float()
            return logits, act_logits

    return _DecisionModel


class TorchBackend(BaseDecisionEngine):
    """PyTorch / Upstream Laya backend for Linux and NVIDIA/AMD/CPU hardware.

    Supports:
    1. Official upstream 'laya' runtime (`pip install laya`) including `Agent`,
       subfolders (`"typed-decisions"`, `"multilingual"`), `Router`, `VegaAgent`,
       `max_len` overrides (up to 8192 on multilingual), and native `predict_batch`.
    2. Direct PyTorch + Transformers + Safetensors execution of Laya's `DecisionModel`
       architecture when `laya` is not installed, with:
       - Honored `torch_dtype` casting (`float16`, `bfloat16`, `float32`, `auto`).
       - Safe `kmax=1` single-option guard.
       - Shared-anchor chunked + tournament scoring for large-K (`K > 40`) choices
         so `state` is never wiped out and all `K` choices receive normalized probabilities.
       - Real batched PyTorch forward passes in `predict_batch`.
       - Per-instance `threading.RLock()` for thread safety under concurrent FastAPI load.
       - Loud failure (`RuntimeError`) on missing/corrupt checkpoint weights unless
         `allow_scaffold_fallback=True` is explicitly passed.
    """

    def __init__(
        self,
        model_id: str = "convaiinnovations/laya",
        device: Optional[str] = None,
        torch_dtype: str = "float16",
        preload: bool = False,
        subfolder: Optional[str] = None,
        use_router: bool = False,
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
        batch_size: int = 32,
        vegaml: Optional[Union[bool, str]] = None,
        allow_scaffold_fallback: bool = False,
    ):
        # Allow shorthand aliases such as "router", "english", "typed-decisions", "multilingual"
        if model_id == "router":
            use_router = True
            model_id = "convaiinnovations/laya"
        elif model_id in ("english", "default", "laya") and subfolder is None:
            model_id = "convaiinnovations/laya"
        elif ":" in model_id and subfolder is None and not Path(model_id).exists():
            model_id, subfolder = model_id.split(":", 1)
        elif model_id in ("typed-decisions", "multilingual") and subfolder is None:
            subfolder = model_id
            model_id = "convaiinnovations/laya"

        display_id = f"{model_id}/router" if use_router else (f"{model_id}/{subfolder}" if subfolder else model_id)
        super().__init__(model_id=display_id)
        self._repo_id = model_id
        self.subfolder = subfolder
        self.default_max_len = max_len
        self.default_head_max_len = head_max_len
        self.batch_size = max(1, int(batch_size))
        self.torch_dtype_spec = torch_dtype
        self.allow_scaffold_fallback = bool(allow_scaffold_fallback)
        self._lock = threading.RLock()
        self._is_router = False
        self._is_upstream_laya = False
        self._has_neural_model = False
        self._torch_dtype: Optional[Any] = None

        # 1. Prefer official upstream 'laya' package if installed
        try:
            import laya

            self._laya = laya
            if use_router and hasattr(laya, "Router"):
                router_kwargs: Dict[str, Any] = {"device": device, "preload": preload}
                if vegaml is None:
                    router_kwargs["vega"] = False
                else:
                    router_kwargs["vega"] = vegaml
                try:
                    self._agent = laya.Router(**router_kwargs)
                except TypeError:
                    self._agent = laya.Router(device=device, preload=preload)
                self._is_router = True
            elif hasattr(laya, "load"):
                load_kwargs: Dict[str, Any] = {"device": device}
                if subfolder is not None:
                    load_kwargs["subfolder"] = subfolder
                if vegaml is not None:
                    load_kwargs["vegaml"] = vegaml
                self._agent = laya.load(model_id, **load_kwargs)
            elif hasattr(laya, "Agent"):
                self._agent = laya.Agent(model_id, device=device, subfolder=subfolder)
            else:
                self._agent = laya.Router(device=device, preload=preload)
                self._is_router = True
            self._is_upstream_laya = True
            return
        except ImportError:
            self._is_upstream_laya = False

        # 2. Direct PyTorch + Transformers + Safetensors execution of Laya DecisionModel
        try:
            import torch
            import torch.nn as nn
            from huggingface_hub import snapshot_download
            from transformers import AutoConfig, AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "TorchBackend requires the official 'laya' runtime (pip install laya) "
                "or 'torch' and 'transformers'. Install with: pip install 'laya-as-judge[torch]'"
            ) from e

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self._torch_dtype = _resolve_torch_dtype(torch, torch_dtype, self.device)

        local_path = Path(model_id).expanduser()
        if not local_path.exists():
            allow = [f"{subfolder}/*"] if subfolder else None
            local_path = Path(snapshot_download(model_id, allow_patterns=allow))
        if subfolder:
            local_path = local_path / subfolder
        self.model_dir = local_path

        cfg_path = self.model_dir / "rl_agent_config.json"
        if cfg_path.is_file():
            self.cfg = json.loads(cfg_path.read_text())
        else:
            self.cfg = {"temperature": [1.0, 1.0, 1.0], "max_len": 512, "head_max_len": 192, "head_layers": 2}

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / "tokenizer"))

        weights_path = self.model_dir / "model.safetensors"
        encoder_dir = self.model_dir / "encoder"
        try:
            if not (weights_path.is_file() and encoder_dir.is_dir()):
                raise FileNotFoundError(
                    f"Missing checkpoint artifacts in '{self.model_dir}' "
                    f"(expected '{weights_path.name}' and '{encoder_dir.name}/')"
                )
            from safetensors.torch import load_file

            ecfg = AutoConfig.from_pretrained(str(encoder_dir))
            enc = AutoModel.from_config(ecfg, attn_implementation="sdpa")
            head_layers = int(self.cfg.get("head_layers", 2))
            n_act = len(self.cfg.get("act_costs", {"escalate": 0.5})) + 1

            decision_model_cls = _build_decision_model_class(torch, nn)
            self._model = decision_model_cls(enc, head_layers, n_act)
            self._model.load_state_dict(load_file(str(weights_path)), strict=True)
            self._model.to(device=self.device, dtype=self._torch_dtype).eval()
            if hasattr(self._model.encoder, "config"):
                self._model.encoder.config.reference_compile = False
            self._has_neural_model = True
        except Exception as exc:
            if not self.allow_scaffold_fallback:
                raise RuntimeError(
                    f"TorchBackend failed to load neural checkpoint from '{self.model_dir}': {exc}. "
                    "Pass allow_scaffold_fallback=True only if uniform scaffold fallback is explicitly desired."
                ) from exc
            warnings.warn(
                f"TorchBackend could not load neural checkpoint ({exc}); falling back to uniform scaffold "
                "because allow_scaffold_fallback=True.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _build_sequence(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        q: Dict[str, Any],
        max_len: int,
        head_max_len: int,
        option_subset: Optional[Sequence[str]] = None,
    ) -> Tuple[List[int], List[int]]:
        tok = self.tokenizer
        mask_tok = tok.mask_token or "[MASK]"
        opts = list(option_subset) if option_subset is not None else render_options(q)
        ins = str(q["instructions"]).replace(mask_tok, " ")
        head_ids = tok(f"{q['type']} question: {ins}", add_special_tokens=False)["input_ids"]

        _, eff_head_max_len = _max_options_per_chunk(max_len, head_max_len)
        min_head_tokens = min(24, max(8, eff_head_max_len // 8))
        eff_opt_cap = max(8, eff_head_max_len - min_head_tokens - 3)

        opt_ids = [
            [tok.mask_token_id] + tok(" " + o.replace(mask_tok, " "), add_special_tokens=False)["input_ids"][:48]
            for o in opts
        ]
        if sum(len(o) for o in opt_ids) > eff_opt_cap:
            per = max(2, eff_opt_cap // max(1, len(opt_ids)))
            opt_ids = [o[:per] for o in opt_ids]

        opt_budget = eff_head_max_len - sum(len(o) for o in opt_ids) - 3
        head_ids = head_ids[: max(min_head_tokens, opt_budget)]
        ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
        markers: List[int] = []
        for o in opt_ids:
            markers.append(len(ids))
            ids.extend(o)
        ids.append(tok.sep_token_id)
        room = max(0, max_len - len(ids) - 1)
        st = tok(serialize_state(state).replace(mask_tok, " "), add_special_tokens=False)["input_ids"][:room]
        ids = ids + st + [tok.sep_token_id]
        return ids[:max_len], [m for m in markers if m < max_len]

    def _forward_sequences(
        self,
        seqs: Sequence[List[int]],
        markers_list: Sequence[List[int]],
        qtypes: Sequence[int],
        *,
        batch_size: Optional[int] = None,
        sort_by_length: bool = True,
    ) -> Tuple[List[np.ndarray], List[float], List[int]]:
        """Run thread-safe batched forward passes over variable-length sequences."""
        if not seqs:
            return [], [], []
        torch = self.torch
        n = len(seqs)
        bs = max(1, int(batch_size or self.batch_size))
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        order = list(range(n))
        if sort_by_length and n > 1:
            order.sort(key=lambda idx: len(seqs[idx]))

        logits_out: List[Optional[np.ndarray]] = [None] * n
        act_out: List[float] = [0.0] * n
        tok_counts: List[int] = [len(s) for s in seqs]

        with self._lock, torch.no_grad():
            for start in range(0, n, bs):
                chunk_idx = order[start : start + bs]
                chunk_seqs = [seqs[i] for i in chunk_idx]
                chunk_markers = [markers_list[i] for i in chunk_idx]
                chunk_qtypes = [qtypes[i] for i in chunk_idx]

                b_n = len(chunk_seqs)
                L = max(1, max(len(s) for s in chunk_seqs))
                kmax = max(1, max(len(m) for m in chunk_markers))
                ids_t = torch.full((b_n, L), pad_id, dtype=torch.long)
                att_t = torch.zeros((b_n, L), dtype=torch.long)
                mpos_t = torch.zeros((b_n, kmax), dtype=torch.long)
                mmask_t = torch.zeros((b_n, kmax), dtype=torch.bool)
                for row, (s, m) in enumerate(zip(chunk_seqs, chunk_markers)):
                    ids_t[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                    att_t[row, : len(s)] = 1
                    if m:
                        mpos_t[row, : len(m)] = torch.tensor(m, dtype=torch.long)
                        mmask_t[row, : len(m)] = True

                logits_t, act_t = self._model(
                    ids_t.to(self.device),
                    att_t.to(self.device),
                    mpos_t.to(self.device),
                    mmask_t.to(self.device),
                    torch.tensor(chunk_qtypes, dtype=torch.long, device=self.device),
                )
                logits_np = logits_t.float().cpu().numpy()
                act_np = torch.softmax(act_t.float(), -1).cpu().numpy()

                for row, orig_i in enumerate(chunk_idx):
                    k_i = len(chunk_markers[row])
                    logits_out[orig_i] = logits_np[row, :k_i].astype(np.float64)
                    act_out[orig_i] = float(act_np[row, 0]) if act_np.shape[-1] >= 1 else 0.0

        final_logits = [arr if arr is not None else np.zeros(0, dtype=np.float64) for arr in logits_out]
        return final_logits, act_out, tok_counts

    def _pack_answer_from_logits(
        self,
        q: Dict[str, Any],
        logits: np.ndarray,
        act_prob: float,
    ) -> Dict[str, Any]:
        """Convert raw option logits + act_prob into canonical Laya answer schema."""
        qt = QTYPES[q["type"]]
        k = max(1, len(logits))
        temps = self.cfg.get("temperature", [1.0, 1.0, 1.0])
        temp_by_opts = self.cfg.get("temperature_by_options", {})
        t_val = float(temp_by_opts.get(_temp_bucket(qt, k), temps[qt]))
        z = np.asarray(logits, dtype=np.float64) / max(0.05, t_val)
        z = z - float(np.max(z))
        probs = np.exp(z)
        probs /= float(np.sum(probs))
        conf = confidence_from_probs(probs, k)
        ext = {"act_probability": round(float(act_prob), 4)}

        if q["type"] == "choice":
            labels = list(q["criteria"].keys())
            return {
                "type": "choice",
                "choice": labels[int(np.argmax(probs))],
                "probabilities": {lbl: round(float(p), 6) for lbl, p in zip(labels, probs)},
                "confidence": round(conf, 4),
                "answer_confidence": round(float(np.max(probs)), 6),
                "rl_agent": ext,
            }
        if q["type"] == "score":
            expected_score = float(np.sum(np.arange(k, dtype=np.float64) * probs))
            return {
                "type": "score",
                "score": round(expected_score, 4),
                "legend": {str(i): str(c) for i, c in enumerate(q["criteria"])},
                "probabilities": {str(i): round(float(p), 6) for i, p in enumerate(probs)},
                "confidence": round(conf, 4),
                "answer_confidence": round(float(np.max(probs)), 6),
                "rl_agent": ext,
            }
        p_true = float(probs[1]) if k >= 2 else 0.5
        return {
            "type": "noul",
            "noul": round(p_true, 6),
            "confidence": round(conf, 4),
            "answer_confidence": round(float(max(p_true, 1.0 - p_true)), 6),
            "rl_agent": ext,
        }

    def _run_neural_batch(
        self,
        states: Sequence[Union[str, Dict[str, Any], List[Any]]],
        normalized_q: Dict[str, Dict[str, Any]],
        ml: int,
        hml: int,
        *,
        batch_size: Optional[int] = None,
        sort_by_length: bool = True,
    ) -> List[Dict[str, Any]]:
        """Execute direct PyTorch batched scoring with transparent large-K chunked/tournament support."""
        t0 = time.perf_counter()
        n_states = len(states)
        qids = list(normalized_q.keys())
        max_opts, _ = _max_options_per_chunk(ml, hml)

        # Round 1: build all sequences (single-pass OR anchor-aligned chunks for large-K choices)
        seqs: List[List[int]] = []
        markers_list: List[List[int]] = []
        qtypes: List[int] = []
        # Track mapping: single-pass items vs chunked large-K items
        single_items: List[Tuple[int, str, int]] = []  # (state_idx, qid, seq_idx)
        # (state_idx, qid, all_opts, chunks_meta=[(seq_idx, opt_indices), ...])
        chunked_items: List[Tuple[int, str, List[str], List[Tuple[int, List[int]]]]] = []

        for s_idx, state in enumerate(states):
            for qid in qids:
                q = normalized_q[qid]
                qt = QTYPES[q["type"]]
                opts = render_options(q)
                if q["type"] == "choice" and len(opts) > max_opts:
                    # Shared-anchor chunking: option 0 anchors every subsequent chunk onto a common logit scale
                    chunk_span = max(1, max_opts - 1)
                    chunks_meta: List[Tuple[int, List[int]]] = []
                    # Chunk 0: indices [0 .. max_opts - 1]
                    c0_indices = list(range(min(len(opts), max_opts)))
                    seq0, m0 = self._build_sequence(
                        state, q, ml, hml, option_subset=[opts[i] for i in c0_indices]
                    )
                    chunks_meta.append((len(seqs), c0_indices))
                    seqs.append(seq0)
                    markers_list.append(m0)
                    qtypes.append(qt)

                    pos = max_opts
                    while pos < len(opts):
                        tail = list(range(pos, min(len(opts), pos + chunk_span)))
                        c_indices = [0] + tail
                        seq_c, m_c = self._build_sequence(
                            state, q, ml, hml, option_subset=[opts[i] for i in c_indices]
                        )
                        chunks_meta.append((len(seqs), c_indices))
                        seqs.append(seq_c)
                        markers_list.append(m_c)
                        qtypes.append(qt)
                        pos += chunk_span

                    chunked_items.append((s_idx, qid, opts, chunks_meta))
                else:
                    seq, markers = self._build_sequence(state, q, ml, hml, option_subset=opts)
                    single_items.append((s_idx, qid, len(seqs)))
                    seqs.append(seq)
                    markers_list.append(markers)
                    qtypes.append(qt)

        r1_logits, r1_acts, r1_toks = self._forward_sequences(
            seqs, markers_list, qtypes, batch_size=batch_size, sort_by_length=sort_by_length
        )

        per_state_answers: List[Dict[str, Any]] = [{} for _ in range(n_states)]
        per_state_tokens: List[int] = [0] * n_states

        for s_idx, qid, seq_idx in single_items:
            per_state_tokens[s_idx] += r1_toks[seq_idx]
            per_state_answers[s_idx][qid] = self._pack_answer_from_logits(
                normalized_q[qid], r1_logits[seq_idx], r1_acts[seq_idx]
            )

        # Round 2 (tournament finalist pass) for chunked large-K choice questions
        if chunked_items:
            aligned_store: List[Tuple[int, str, np.ndarray, List[int]]] = []
            r2_seqs: List[List[int]] = []
            r2_markers: List[List[int]] = []
            r2_qtypes: List[int] = []

            for s_idx, qid, opts, chunks_meta in chunked_items:
                k_total = len(opts)
                aligned = np.zeros(k_total, dtype=np.float64)
                # Chunk 0 establishes the anchor logit scale
                seq0_idx, idx0 = chunks_meta[0]
                per_state_tokens[s_idx] += r1_toks[seq0_idx]
                l0 = r1_logits[seq0_idx]
                for local_pos, opt_idx in enumerate(idx0):
                    if local_pos < len(l0):
                        aligned[opt_idx] = float(l0[local_pos])
                anchor_logit = aligned[0]

                for seq_c_idx, idx_c in chunks_meta[1:]:
                    per_state_tokens[s_idx] += r1_toks[seq_c_idx]
                    lc = r1_logits[seq_c_idx]
                    if len(lc) == 0:
                        continue
                    offset = anchor_logit - float(lc[0])
                    for local_pos in range(1, min(len(idx_c), len(lc))):
                        aligned[idx_c[local_pos]] = float(lc[local_pos]) + offset

                # Tournament finalist re-scoring among top-M options so finalists cross-attend directly
                top_m = min(k_total, max_opts)
                finalist_indices = sorted(
                    np.argsort(-aligned, kind="mergesort")[:top_m].tolist()
                )
                seq_f, m_f = self._build_sequence(
                    states[s_idx],
                    normalized_q[qid],
                    ml,
                    hml,
                    option_subset=[opts[i] for i in finalist_indices],
                )
                r2_seqs.append(seq_f)
                r2_markers.append(m_f)
                r2_qtypes.append(QTYPES["choice"])
                aligned_store.append((s_idx, qid, aligned, finalist_indices))

            r2_logits, r2_acts, r2_toks = self._forward_sequences(
                r2_seqs, r2_markers, r2_qtypes, batch_size=batch_size, sort_by_length=sort_by_length
            )
            for item_i, (s_idx, qid, aligned, finalist_indices) in enumerate(aligned_store):
                per_state_tokens[s_idx] += r2_toks[item_i]
                lf = r2_logits[item_i]
                if len(lf) == len(finalist_indices) and len(lf) > 0:
                    prev_mean = float(np.mean([aligned[i] for i in finalist_indices]))
                    new_mean = float(np.mean(lf))
                    shift = prev_mean - new_mean
                    for local_pos, opt_idx in enumerate(finalist_indices):
                        aligned[opt_idx] = float(lf[local_pos]) + shift
                per_state_answers[s_idx][qid] = self._pack_answer_from_logits(
                    normalized_q[qid], aligned, r2_acts[item_i]
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(elapsed_ms / max(1, n_states), 2)
        return [
            {
                "model": f"laya-torch ({self.model_id})",
                "answers": per_state_answers[i],
                "usage": {"input_tokens": int(per_state_tokens[i]), "output_tokens": 0},
                "latency_ms": per_item_ms,
            }
            for i in range(n_states)
        ]

    def predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute decision questions forward pass."""
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        eff_max_len = max_len if max_len is not None else self.default_max_len
        eff_head_len = head_max_len if head_max_len is not None else self.default_head_max_len
        t0 = time.perf_counter()

        if self._is_upstream_laya:
            call_kwargs: Dict[str, Any] = {}
            if eff_max_len is not None:
                call_kwargs["max_len"] = eff_max_len
            if eff_head_len is not None:
                call_kwargs["head_max_len"] = eff_head_len
            call_kwargs.update(kwargs)
            with self._lock:
                raw_result = self._agent.predict(state, normalized_q, **call_kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw_result["latency_ms"] = round(latency_ms, 2)
            return raw_result

        ml = eff_max_len or int(self.cfg.get("max_len", 512))
        hml = eff_head_len or int(self.cfg.get("head_max_len", 192))

        if self._has_neural_model:
            return self._run_neural_batch([state], normalized_q, ml, hml, sort_by_length=False)[0]

        # Explicit scaffold fallback (only reached when allow_scaffold_fallback=True)
        state_str = serialize_state(state)
        answers: Dict[str, Any] = {}
        total_input_tokens = 0
        for qid, q in normalized_q.items():
            opts = render_options(q)
            prompt = f"{q['type']} question: {q['instructions']} Options: {'; '.join(opts)} State: {state_str}"
            tokens = self.tokenizer(prompt, truncation=True, max_length=ml)
            total_input_tokens += len(tokens["input_ids"])
            k = len(opts)
            probs = np.ones(k, dtype=np.float32) / max(1, k)
            conf = confidence_from_probs(probs, k)
            ans: Dict[str, Any] = {
                "type": q["type"],
                "confidence": round(conf, 4),
                "action": {"act_probability": 0.05},
            }
            if q["type"] == "choice":
                labels = list(q["criteria"].keys())
                ans["choice"] = labels[int(np.argmax(probs))]
                ans["probabilities"] = {lbl: round(float(p), 6) for lbl, p in zip(labels, probs)}
            elif q["type"] == "score":
                expected_score = float(np.sum(np.arange(k) * probs))
                ans["score"] = round(expected_score, 4)
                ans["legend"] = {str(i): str(c) for i, c in enumerate(q["criteria"])}
                ans["probabilities"] = {str(i): round(float(p), 6) for i, p in enumerate(probs)}
            else:
                ans["noul"] = 0.5
            answers[qid] = ans

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": f"laya-torch-scaffold ({self.model_id})",
            "answers": answers,
            "usage": {"input_tokens": total_input_tokens, "output_tokens": 0},
            "latency_ms": round(latency_ms, 2),
        }

    def predict_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        questions: Dict[str, Dict[str, Any]],
        batch_size: Optional[int] = None,
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
        sort_by_length: bool = True,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Execute batched forward passes across multiple states."""
        if not states:
            return []
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        bs = max(1, int(batch_size or self.batch_size))
        eff_max_len = max_len if max_len is not None else self.default_max_len
        eff_head_len = head_max_len if head_max_len is not None else self.default_head_max_len

        if self._is_upstream_laya and hasattr(self._agent, "predict_batch"):
            results: List[Dict[str, Any]] = []
            for start in range(0, len(states), bs):
                chunk = states[start : start + bs]
                t0 = time.perf_counter()
                with self._lock:
                    if self._is_router:
                        reqs: List[Dict[str, Any]] = []
                        for s in chunk:
                            req: Dict[str, Any] = {"state": s, "questions": normalized_q}
                            if eff_max_len is not None:
                                req["max_len"] = eff_max_len
                            if eff_head_len is not None:
                                req["head_max_len"] = eff_head_len
                            reqs.append(req)
                        chunk_res = self._agent.predict_batch(
                            reqs, batch_size=bs, sort_by_length=sort_by_length
                        )
                    else:
                        call_kwargs: Dict[str, Any] = {
                            "batch_size": bs,
                            "sort_by_length": sort_by_length,
                        }
                        if eff_max_len is not None:
                            call_kwargs["max_len"] = eff_max_len
                        if eff_head_len is not None:
                            call_kwargs["head_max_len"] = eff_head_len
                        call_kwargs.update(kwargs)
                        chunk_res = self._agent.predict_batch(chunk, normalized_q, **call_kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = round(elapsed_ms / max(1, len(chunk)), 2)
                for r in chunk_res:
                    r.setdefault("latency_ms", per_item_ms)
                results.extend(chunk_res)
            return results

        if self._has_neural_model:
            ml = eff_max_len or int(self.cfg.get("max_len", 512))
            hml = eff_head_len or int(self.cfg.get("head_max_len", 192))
            return self._run_neural_batch(
                states,
                normalized_q,
                ml,
                hml,
                batch_size=bs,
                sort_by_length=sort_by_length,
            )

        return [
            self.predict(s, normalized_q, max_len=eff_max_len, head_max_len=eff_head_len, **kwargs)
            for s in states
        ]
