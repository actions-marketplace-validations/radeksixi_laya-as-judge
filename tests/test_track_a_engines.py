"""Fast, 100% offline unit tests for Wave 1 Track A (core engines, profiles, Omega, OpenAI Tier-2)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional
import urllib.error

import numpy as np
import pytest

from laya_as_judge.calibration import TemperatureScaler, macro_f1_score
from laya_as_judge.engine.base import BaseDecisionEngine
from laya_as_judge.engine.emulator_backend import EmulatorBackend
from laya_as_judge.engine.factory import get_engine
from laya_as_judge.engine.http_systemone_backend import (
    SystemOneHTTPBackend,
    SystemOneHTTPError,
    _stride_spaced_shifts,
)
from laya_as_judge.engine.mlx_backend import MLXBackend
from laya_as_judge.engine.torch_backend import (
    TorchBackend,
    _build_decision_model_class,
    _max_options_per_chunk,
)
from laya_as_judge.engine.transformers_decision_backend import TransformersDecisionBackend
from laya_as_judge.omega import OmegaDecisionEngine, _log_linear_pool
from laya_as_judge.profiles import HARDWARE_PROFILES, build_local_profile_engines, get_hardware_profile
from laya_as_judge.tier2_gemini import BudgetExceededError
from laya_as_judge.tier2_openai import OpenAICompatibleTier2Engine
from laya_as_judge.types import EvaluationReport, NoulResult, ScoreResult


# ---------------------------------------------------------------------------
# 1. SystemOneHTTPBackend Tests
# ---------------------------------------------------------------------------


def test_systemone_httpx_pooling_headers_cache_prompt_and_close():
    httpx = pytest.importorskip("httpx")
    captured: List[Dict[str, Any]] = []

    def handler(request: Any) -> Any:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "vllm-clef-flash",
                "answers": {"ok": {"type": "noul", "noul": 0.91}},
                "usage": {"input_tokens": 42, "output_tokens": 0},
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    with SystemOneHTTPBackend(
        base_url="http://127.0.0.1:8000",
        model_id="Cloudflare/clef-flash",
        api_key="tok-123",
        cache_prompt=False,
        long_context=True,
        extra_headers={"X-Tenant-Id": "acme"},
        retry_backoff_s=0.0,
    ) as backend:
        backend._httpx_client = mock_client
        q = {"ok": {"type": "noul", "instructions": "Is it ok?"}}
        r1 = backend.predict("hello world", q)
        r2 = backend.predict("second call", q, cache_prompt=True, extra_headers={"X-Req": "2"})
        assert r1["answers"]["ok"]["noul"] == pytest.approx(0.91, abs=1e-4)
        assert r2["answers"]["ok"]["noul"] == pytest.approx(0.91, abs=1e-4)
        # Same pooled client instance stayed alive across calls
        assert backend._httpx_client is mock_client

    # Cleaned up on context manager exit
    assert backend._httpx_client is None
    assert backend._executor is None

    # Default cache_prompt=False must omit cache_prompt key; override True includes it
    assert "cache_prompt" not in captured[0]["body"]
    assert captured[1]["body"]["cache_prompt"] is True

    # Headers check (httpx normalizes header keys to lowercase)
    assert captured[0]["headers"]["typesafe-danger-zone-long-context"] == "true"
    assert captured[0]["headers"]["x-tenant-id"] == "acme"
    assert captured[0]["headers"]["authorization"] == "Bearer tok-123"
    assert captured[1]["headers"]["x-req"] == "2"


def test_systemone_urllib_fallback_and_async_apredict_batch():
    httpx = pytest.importorskip("httpx")
    sync_calls = 0

    def fake_urlopen(req: Any, timeout: float = 30.0) -> Any:
        nonlocal sync_calls
        sync_calls += 1

        class _Resp:
            def read(self) -> bytes:
                return json.dumps(
                    {
                        "model": "urllib-srv",
                        "answers": {"ok": {"type": "noul", "noul": 0.87}},
                        "usage": {"input_tokens": 11, "output_tokens": 0},
                    }
                ).encode("utf-8")

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *a: Any) -> None:
                return None

        return _Resp()

    # Force urllib fallback via use_httpx=False
    import urllib.request as ur

    orig_urlopen = ur.urlopen
    ur.urlopen = fake_urlopen  # type: ignore[assignment]
    try:
        eng_urllib = SystemOneHTTPBackend(
            base_url="http://127.0.0.1:8080",
            use_httpx=False,
            retry_backoff_s=0.0,
        )
        res = eng_urllib.predict("state", {"ok": {"type": "noul", "instructions": "ok?"}})
        assert sync_calls == 1
        assert res["answers"]["ok"]["noul"] == pytest.approx(0.87, abs=1e-4)

        # Async fallback via asyncio.to_thread when use_httpx=False
        ares = asyncio.run(eng_urllib.apredict_batch(["s1", "s2"], {"ok": {"type": "noul", "instructions": "ok?"}}))
        assert len(ares) == 2
        assert sync_calls == 3
    finally:
        ur.urlopen = orig_urlopen

    # Native httpx.AsyncClient path via MockTransport
    async_calls = 0

    async def async_handler(request: Any) -> Any:
        nonlocal async_calls
        async_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        p = 0.92 if body["state"] == "good" else 0.12
        return httpx.Response(
            200,
            json={
                "model": "async-srv",
                "answers": {"ok": {"type": "noul", "noul": p}},
                "usage": {"input_tokens": 15, "output_tokens": 0},
            },
        )

    async def _run_async() -> None:
        async with SystemOneHTTPBackend(
            base_url="http://127.0.0.1:8000",
            max_workers=4,
            retry_backoff_s=0.0,
        ) as aeng:
            aeng._httpx_async_client = httpx.AsyncClient(transport=httpx.MockTransport(async_handler))
            q = {"ok": {"type": "noul", "instructions": "ok?"}}
            single = await aeng.apredict("good", q)
            assert single["answers"]["ok"]["noul"] == pytest.approx(0.92, abs=1e-4)
            batch = await aeng.apredict_batch(["good", "bad", "good"], q)
            assert [round(r["answers"]["ok"]["noul"], 2) for r in batch] == [0.92, 0.12, 0.92]
        assert aeng._httpx_async_client is None

    asyncio.run(_run_async())
    assert async_calls == 4


def test_systemone_never_retries_non_retryable_4xx_but_retries_429_and_5xx():
    attempts = 0

    def fail_400(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise SystemOneHTTPError("HTTP 400 from server: invalid schema", status_code=400)

    eng_400 = SystemOneHTTPBackend(max_retries=4, retry_backoff_s=0.0, transport_fn=fail_400)
    with pytest.raises(SystemOneHTTPError) as exc_info:
        eng_400.predict("s", {"ok": {"type": "noul", "instructions": "ok?"}})
    assert exc_info.value.status_code == 400
    assert attempts == 1  # NEVER retried!

    # Also test 422 raised as plain RuntimeError("HTTP 422 ...")
    attempts = 0

    def fail_422(*args: Any) -> Dict[str, Any]:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("HTTP 422 from server: unprocessable")

    eng_422 = SystemOneHTTPBackend(max_retries=4, retry_backoff_s=0.0, transport_fn=fail_422)
    with pytest.raises(SystemOneHTTPError):
        eng_422.predict("s", {"ok": {"type": "noul", "instructions": "ok?"}})
    assert attempts == 1

    # Retry 429 and 503 until success on 3rd attempt
    attempts = 0

    def flaky_5xx(*args: Any) -> Dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise SystemOneHTTPError("HTTP 429 rate limited", status_code=429)
        if attempts == 2:
            raise SystemOneHTTPError("HTTP 503 unavailable", status_code=503)
        return {"model": "recovered", "answers": {"ok": {"type": "noul", "noul": 0.85}}, "usage": {"input_tokens": 5}}

    eng_ok = SystemOneHTTPBackend(max_retries=3, retry_backoff_s=0.0, transport_fn=flaky_5xx)
    res = eng_ok.predict("s", {"ok": {"type": "noul", "instructions": "ok?"}})
    assert attempts == 3
    assert res["answers"]["ok"]["noul"] == pytest.approx(0.85, abs=1e-4)


def test_systemone_persistent_executor_and_stride_spaced_symmetry():
    seen_first_labels: List[str] = []

    def transport(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        crit = payload["questions"]["pick"]["criteria"]
        keys = list(crit.keys())
        seen_first_labels.append(keys[0])
        probs = {k: (0.40 if k == "opt_7" else 0.60 / (len(keys) - 1)) for k in keys}
        return {
            "model": "mock",
            "answers": {"pick": {"type": "choice", "choice": "opt_7", "probabilities": probs}},
            "usage": {"input_tokens": 20, "output_tokens": 0},
        }

    # Unit check stride spacing formula
    assert _stride_spaced_shifts(12, 3) == [4, 8]
    assert _stride_spaced_shifts(10, 3) == [3, 6]
    assert _stride_spaced_shifts(4, 2) == [2]
    assert _stride_spaced_shifts(3, 3) == [1, 2]

    eng = SystemOneHTTPBackend(max_workers=4, symmetry_permutations=3, transport_fn=transport)
    q12 = {
        "pick": {
            "type": "choice",
            "instructions": "Pick among 12",
            "criteria": [f"opt_{i}" for i in range(12)],
        }
    }
    res = eng.predict("s", q12)
    assert res["answers"]["pick"]["choice"] == "opt_7"
    assert res["answers"]["pick"]["symmetry_runs"] == 3
    # Stride-spaced shifts 0, 4, 8 -> NOT consecutive 0, 1, 2!
    assert seen_first_labels == ["opt_0", "opt_4", "opt_8"]

    # Persistent ThreadPoolExecutor reused across predict_batch calls and closed on close()
    eng.symmetry_permutations = 1
    out1 = eng.predict_batch(["a", "b", "c"], q12)
    exec_first = eng._executor
    assert exec_first is not None
    out2 = eng.predict_batch(["d", "e"], q12)
    assert eng._executor is exec_first
    assert len(out1) == 3 and len(out2) == 2
    eng.close()
    assert eng._executor is None


# ---------------------------------------------------------------------------
# 2. TorchBackend & MLXBackend Tests (Tiny CPU Torch Modules — Zero Downloads)
# ---------------------------------------------------------------------------


class _TinyFakeTokenizer:
    """Fast deterministic injective word tokenizer for offline TorchBackend testing."""

    cls_token_id = 101
    sep_token_id = 102
    mask_token_id = 103
    pad_token_id = 0
    mask_token = "[MASK]"
    _vocab_lock = threading.Lock()
    _vocab: Dict[str, int] = {}

    @classmethod
    def _token_id(cls, word: str) -> int:
        with cls._vocab_lock:
            tid = cls._vocab.get(word)
            if tid is None:
                tid = 200 + (len(cls._vocab) % 800)
                cls._vocab[word] = tid
            return tid

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, List[int]]:
        toks = [self._token_id(w) for w in str(text).split()]
        if not toks:
            toks = [201]
        if add_special_tokens:
            toks = [self.cls_token_id] + toks + [self.sep_token_id]
        if truncation and max_length is not None:
            toks = toks[:max_length]
        return {"input_ids": toks}


def _make_tiny_torch_backend(
    *,
    torch_dtype: str = "float32",
    max_len: int = 256,
    head_max_len: int = 128,
    batch_size: int = 4,
    target_token_id: Optional[int] = None,
) -> Tuple[TorchBackend, Dict[str, Any]]:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    stats: Dict[str, Any] = {
        "batch_sizes": [],
        "active": 0,
        "max_active": 0,
        "seq_lengths": [],
        "marker_counts": [],
        "state_token_counts": [],
    }
    stats_lock = threading.Lock()

    class _TinyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16, reference_compile=False)
            self.emb = nn.Embedding(1024, 16)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    decision_cls = _build_decision_model_class(torch, nn)
    base_model = decision_cls(_TinyEncoder(), head_layers=1, n_act=2)

    class _SpyDecisionWrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any,
            marker_pos: Any,
            marker_mask: Any,
            qtype: Any,
        ) -> Any:
            with stats_lock:
                stats["active"] += 1
                stats["max_active"] = max(stats["max_active"], stats["active"])
                stats["batch_sizes"].append(int(input_ids.size(0)))
                for row in range(input_ids.size(0)):
                    valid_len = int(attention_mask[row].sum().item())
                    stats["seq_lengths"].append(valid_len)
                    m_cnt = int(marker_mask[row].sum().item())
                    stats["marker_counts"].append(m_cnt)
                    # Count state tokens between second-to-last SEP and final SEP
                    seq_list = input_ids[row, :valid_len].tolist()
                    sep_positions = [i for i, tid in enumerate(seq_list) if tid == _TinyFakeTokenizer.sep_token_id]
                    if len(sep_positions) >= 3:
                        stats["state_token_counts"].append(sep_positions[-1] - sep_positions[-2] - 1)
                    else:
                        stats["state_token_counts"].append(0)
            try:
                time.sleep(0.003)
                logits, act_logits = self.inner(input_ids, attention_mask, marker_pos, marker_mask, qtype)
                if target_token_id is not None:
                    # Boost the marker whose immediate next token matches target_token_id
                    boosted = logits.clone()
                    for row in range(input_ids.size(0)):
                        for j in range(marker_pos.size(1)):
                            if marker_mask[row, j]:
                                pos = int(marker_pos[row, j].item())
                                if pos + 1 < input_ids.size(1) and int(input_ids[row, pos + 1].item()) == target_token_id:
                                    boosted[row, j] += 12.0
                    logits = boosted
                return logits, act_logits
            finally:
                with stats_lock:
                    stats["active"] -= 1

    from laya_as_judge.engine.torch_backend import _resolve_torch_dtype

    dev = torch.device("cpu")
    dt = _resolve_torch_dtype(torch, torch_dtype, dev)
    model = _SpyDecisionWrapper(base_model).to(device=dev, dtype=dt).eval()

    eng = object.__new__(TorchBackend)
    BaseDecisionEngine.__init__(eng, model_id="tiny-offline-laya")
    eng._repo_id = "tiny-offline-laya"
    eng.subfolder = None
    eng.default_max_len = max_len
    eng.default_head_max_len = head_max_len
    eng.batch_size = batch_size
    eng.torch_dtype_spec = torch_dtype
    eng.allow_scaffold_fallback = False
    eng._lock = threading.RLock()
    eng._is_router = False
    eng._is_upstream_laya = False
    eng._has_neural_model = True
    eng.torch = torch
    eng.device = dev
    eng._torch_dtype = dt
    eng.cfg = {"temperature": [1.0, 1.0, 1.0], "max_len": max_len, "head_max_len": head_max_len, "head_layers": 1}
    eng.tokenizer = _TinyFakeTokenizer()
    eng._model = model
    return eng, stats


def test_torch_backend_kmax_one_dtype_batching_and_thread_lock():
    torch = pytest.importorskip("torch")

    # 1. kmax=1 guard + float16 & bfloat16 dtype execution without crash
    for dt_name, expected_dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        eng, _ = _make_tiny_torch_backend(torch_dtype=dt_name)
        first_param = next(eng._model.parameters())
        assert first_param.dtype == expected_dt
        res1 = eng.predict(
            "single option state",
            {"only": {"type": "choice", "instructions": "Pick only", "criteria": ["solo"]}},
        )
        assert res1["answers"]["only"]["choice"] == "solo"
        assert res1["answers"]["only"]["probabilities"]["solo"] == pytest.approx(1.0, abs=1e-4)

    # 2. Real batched forward pass in predict_batch
    eng_b, stats_b = _make_tiny_torch_backend(batch_size=4)
    q = {"ok": {"type": "noul", "instructions": "Is ok?"}}
    batch_res = eng_b.predict_batch([f"state number {i}" for i in range(6)], q)
    assert len(batch_res) == 6
    assert stats_b["batch_sizes"] == [4, 2]  # True batching (4 + 2), NOT 6x1!

    # 3. Per-instance RLock prevents concurrent forward execution under threads
    eng_t, stats_t = _make_tiny_torch_backend()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(eng_t.predict, f"concurrent state {i}", q) for i in range(8)]
        outs = [f.result() for f in futs]
    assert len(outs) == 8
    assert stats_t["max_active"] == 1


def test_torch_backend_large_k_preserves_state_and_scores_all_choices():
    tok = _TinyFakeTokenizer()
    winner_label = "tool_137"
    winner_tok_id = tok(" " + winner_label, add_special_tokens=False)["input_ids"][0]

    eng, stats = _make_tiny_torch_backend(
        max_len=256,
        head_max_len=128,
        batch_size=8,
        target_token_id=winner_tok_id,
    )
    max_opts, _ = _max_options_per_chunk(256, 128)
    assert max_opts < 140

    k_total = 140
    q_big = {
        "tool": {
            "type": "choice",
            "instructions": "Select the single best tool for the user task.",
            "criteria": [f"tool_{i}" for i in range(k_total)],
        }
    }
    rich_state = " ".join(f"context_word_{i}" for i in range(80))
    res = eng.predict(rich_state, q_big)
    ans = res["answers"]["tool"]

    # All 140 options must be present and form a valid simplex!
    assert len(ans["probabilities"]) == k_total
    assert sum(ans["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    # True winner at index 137 (> 48 and > 120) must win cleanly!
    assert ans["choice"] == winner_label
    # State was NEVER wiped out in ANY chunk or finalist sequence!
    assert len(stats["state_token_counts"]) >= 4
    assert all(cnt >= 40 for cnt in stats["state_token_counts"])


def test_torch_backend_fails_loudly_on_missing_or_corrupt_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    import transformers

    # Hide upstream `laya` so TorchBackend exercises its direct PyTorch checkpoint loader
    monkeypatch.setitem(sys.modules, "laya", None)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _TinyFakeTokenizer()),
    )

    bad_dir = tmp_path / "broken_ckpt"
    bad_dir.mkdir()
    (bad_dir / "tokenizer").mkdir()

    # Default allow_scaffold_fallback=False MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="failed to load neural checkpoint"):
        TorchBackend(model_id=str(bad_dir), device="cpu")

    # Explicit allow_scaffold_fallback=True warns and falls back
    with pytest.warns(RuntimeWarning, match="allow_scaffold_fallback=True"):
        eng_fb = TorchBackend(model_id=str(bad_dir), device="cpu", allow_scaffold_fallback=True)
    assert eng_fb._has_neural_model is False
    out = eng_fb.predict("hello", {"ok": {"type": "noul", "instructions": "ok?"}})
    assert out["answers"]["ok"]["noul"] == pytest.approx(0.5, abs=1e-4)

    # Also test corrupt model.safetensors file raises RuntimeError loudly
    (bad_dir / "encoder").mkdir()
    (bad_dir / "model.safetensors").write_bytes(b"corrupt-bytes")
    with pytest.raises(RuntimeError, match="failed to load neural checkpoint"):
        TorchBackend(model_id=str(bad_dir), device="cpu", allow_scaffold_fallback=False)


def test_mlx_backend_predict_batch_and_thread_lock(monkeypatch: pytest.MonkeyPatch):
    active = 0
    max_active = 0
    batch_calls: List[int] = []
    lock_check = threading.Lock()

    class _FakeMLXAgent:
        def predict(self, state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal active, max_active
            with lock_check:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.005)
                return {
                    "model": "fake-mlx",
                    "answers": {"ok": {"type": "noul", "noul": 0.9}},
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                }
            finally:
                with lock_check:
                    active -= 1

        def predict_batch(self, states: List[Any], questions: Dict[str, Any], batch_size: int = 16) -> List[Dict[str, Any]]:
            batch_calls.append(len(states))
            return [self.predict(s, questions) for s in states]

    fake_mod = ModuleType("laya_mlx")
    fake_mod.load = lambda *a, **kw: _FakeMLXAgent()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "laya_mlx", fake_mod)

    mlx_eng = MLXBackend(model_id="aac6fef/laya-mlx", batch_size=3)
    q = {"ok": {"type": "noul", "instructions": "ok?"}}

    # Chunked batch execution (5 items with batch_size=3 -> chunks [3, 2])
    outs = mlx_eng.predict_batch(["s0", "s1", "s2", "s3", "s4"], q)
    assert len(outs) == 5
    assert batch_calls == [3, 2]
    assert all("latency_ms" in r for r in outs)

    # Concurrent threads serialize via RLock
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(mlx_eng.predict, f"s{i}", q) for i in range(6)]
        res = [f.result() for f in futs]
    assert len(res) == 6
    assert max_active == 1


# ---------------------------------------------------------------------------
# 3. TransformersDecisionBackend Tests
# ---------------------------------------------------------------------------


def test_transformers_decision_backend_nli_multiclass_dtype_and_lock(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    transformers = pytest.importorskip("transformers")

    class _FakePairTokenizer:
        def __call__(
            self,
            text_a: List[str],
            text_b: List[str],
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 512,
            return_tensors: Optional[str] = None,
        ) -> Dict[str, Any]:
            # Encode a simple indicator of matching keywords between premise & hypothesis
            rows = []
            for a, b in zip(text_a, text_b):
                al, bl = a.lower(), b.lower()
                hit = 1 if ("billing" in al and "billing" in bl) or ("safe" in al and "true:" in bl) else 0
                rows.append([1, hit + 2, 3])
            t = torch.tensor(rows, dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    active = 0
    max_active = 0
    lck = threading.Lock()

    class _FakeNLIModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                num_labels=3,
                id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
            )
            self.dummy = nn.Linear(4, 3)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            nonlocal active, max_active
            with lck:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.003)
                # Column 1 == 3 means match -> high entailment (idx 2), low contradiction (idx 0)
                match = (input_ids[:, 1] == 3).to(self.dummy.weight.dtype)
                logits = torch.stack([-2.0 * match + 1.5 * (1 - match), torch.zeros_like(match), 2.5 * match - 1.5 * (1 - match)], dim=-1)
                return SimpleNamespace(logits=logits)
            finally:
                with lck:
                    active -= 1

    # Verify AutoModelForSequenceClassification loading path + torch_dtype honoring
    fake_nli = _FakeNLIModel()
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakePairTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        staticmethod(lambda *a, **kw: fake_nli),
    )

    eng = TransformersDecisionBackend(
        model_id="mock/deberta-nli",
        device="cpu",
        torch_dtype="bfloat16",
    )
    qs = {
        "team": {"type": "choice", "instructions": "Pick team", "criteria": {"shipping": "parcel", "billing": "invoice"}},
        "safe": {"type": "noul", "instructions": "Is safe?"},
    }
    res = eng.predict("safe billing question", qs)
    assert eng._model is fake_nli
    assert next(eng._model.parameters()).dtype == torch.bfloat16
    assert res["answers"]["team"]["choice"] == "billing"
    assert res["answers"]["safe"]["noul"] > 0.75
    assert res["usage"]["output_tokens"] == 0

    # Batch scoring + thread lock
    batch_res = eng.predict_batch(["safe billing 1", "safe billing 2"], qs)
    assert len(batch_res) == 2
    assert all(r["answers"]["team"]["choice"] == "billing" for r in batch_res)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(eng.predict, "safe billing", qs) for _ in range(6)]
        assert len([f.result() for f in futs]) == 6
    assert max_active == 1

    # Direct multiclass mode with label name reordering via id2label
    class _FakeMultiClassModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                num_labels=3,
                id2label={0: "tech", 1: "billing", 2: "shipping"},
            )
            self.dummy = nn.Linear(4, 3)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            b = input_ids.size(0)
            # Highest logit on index 1 ("billing")
            logits = torch.tensor([[0.1, 3.5, -0.4]] * b, dtype=torch.float32)
            return SimpleNamespace(logits=logits)

    mc_eng = TransformersDecisionBackend(
        model_id="mock/multiclass",
        device="cpu",
        model=_FakeMultiClassModel(),
        tokenizer=_FakePairTokenizer(),
    )
    mc_out = mc_eng.predict(
        "invoice issue",
        {"dept": {"type": "choice", "instructions": "Dept", "criteria": ["shipping", "tech", "billing"]}},
    )
    assert mc_out["answers"]["dept"]["choice"] == "billing"


# ---------------------------------------------------------------------------
# 4. Factory & Profiles Tests
# ---------------------------------------------------------------------------


def test_factory_omega_device_and_openai_tier2_registration(monkeypatch: pytest.MonkeyPatch):
    # Register openai-tier2 / openai_tier2
    eng1 = get_engine("openai-tier2", model_id="o3-mini", base_url="http://127.0.0.1:8000")
    eng2 = get_engine("openai_tier2", model_id="gpt-4o-mini")
    assert isinstance(eng1, OpenAICompatibleTier2Engine)
    assert isinstance(eng2, OpenAICompatibleTier2Engine)
    assert eng1.model_id == "o3-mini"

    # get_engine("omega", device="cpu", ...) MUST NOT crash with TypeError!
    mock_laya = EmulatorBackend(model_id="mock-laya")
    mock_t2 = OpenAICompatibleTier2Engine(model_id="mock-o3", base_url="http://127.0.0.1:8000")
    omega_eng = get_engine(
        "omega",
        device="cpu",
        local_laya=mock_laya,
        local_vega=None,
        tier2_engine=mock_t2,
        escalation_threshold=0.80,
        window_size=50,
    )
    assert isinstance(omega_eng, OmegaDecisionEngine)
    assert omega_eng.window_size == 50
    assert omega_eng.tier2_engine is mock_t2

    # Even when auto-probing local backends with device="cpu" and unavailable torch/vega, no TypeError!
    import laya_as_judge.engine.torch_backend as tb_mod
    import laya_as_judge.engine.vega_backend as vb_mod

    monkeypatch.setattr(tb_mod, "TorchBackend", lambda *a, **kw: (_ for _ in ()).throw(ImportError("no torch")))
    monkeypatch.setattr(vb_mod, "VegaBackend", lambda *a, **kw: (_ for _ in ()).throw(ImportError("no vega")))
    omega_auto = get_engine("omega", device="cpu", tier2_backend="openai-tier2", model_id="o3-mini")
    assert isinstance(omega_auto, OmegaDecisionEngine)
    assert isinstance(omega_auto.tier2_engine, OpenAICompatibleTier2Engine)


def test_profiles_new_entries_and_builder_bugfixes(monkeypatch: pytest.MonkeyPatch):
    # New profiles exist with valid specs
    vllm_prof = get_hardware_profile("vllm-systemone")
    clef27_prof = get_hardware_profile("workstation-24gb-clef")
    assert "vllm-systemone" in HARDWARE_PROFILES
    assert "workstation-24gb-clef" in HARDWARE_PROFILES
    assert vllm_prof.cache_prompt is True
    assert vllm_prof.joint_schema_tier2 is True
    assert vllm_prof.tier2_default_url == "http://127.0.0.1:8000"
    assert vllm_prof.tier1_vram_gb + vllm_prof.tier2_vram_gb < vllm_prof.max_vram_gb

    assert clef27_prof.cache_prompt is True
    assert clef27_prof.joint_schema_tier2 is True
    assert clef27_prof.tier1_vram_gb + clef27_prof.tier2_vram_gb < clef27_prof.max_vram_gb

    # Patch guard lookup so test never loads real GPU weights
    import laya_as_judge.profiles as prof_mod

    real_get_engine = prof_mod.get_engine

    def fake_get_engine(backend: str = "auto", model_id: Optional[str] = None, **kwargs: Any) -> BaseDecisionEngine:
        if backend == "torch":
            raise RuntimeError("torch GPU disabled in unit test")
        return real_get_engine(backend=backend, model_id=model_id, **kwargs)

    monkeypatch.setattr(prof_mod, "get_engine", fake_get_engine)

    # 1. Honors tier2_default_url, symmetry_permutations, cache_prompt, and calibrator!
    cal = TemperatureScaler(global_temperature=1.8)
    decider, judge, guard, prof = build_local_profile_engines(
        profile_name="workstation-24gb",
        calibrator=cal,
        fallback_to_emulator=True,
    )
    assert isinstance(decider, OmegaDecisionEngine)
    assert isinstance(judge, SystemOneHTTPBackend)
    assert judge.base_url == prof.tier2_default_url
    assert judge.symmetry_permutations == prof.symmetry_permutations == 3
    assert judge.calibrator is cal
    assert judge.cache_prompt is True
    assert isinstance(decider.local_laya, SystemOneHTTPBackend)
    assert decider.local_laya.calibrator is cal
    assert decider.local_laya.cache_prompt is True
    assert isinstance(guard, EmulatorBackend)

    # 2. fallback_to_emulator=False raises loudly when guard_engine fails!
    with pytest.raises(RuntimeError, match="torch GPU disabled"):
        build_local_profile_engines(
            profile_name="vllm-systemone",
            fallback_to_emulator=False,
        )


# ---------------------------------------------------------------------------
# 5. OmegaDecisionEngine Tests
# ---------------------------------------------------------------------------


class _FixedProbEngine(BaseDecisionEngine):
    def __init__(
        self,
        model_id: str,
        probs_by_qid: Dict[str, List[float]],
        *,
        supports_multimodal: bool = False,
        cost_per_call: float = 0.0,
    ):
        super().__init__(model_id=model_id)
        self.probs_by_qid = probs_by_qid
        self.supports_multimodal = supports_multimodal
        self.cost_per_call = cost_per_call
        self.calls = 0
        self.seen_states: List[Any] = []
        self._lock = threading.Lock()

    def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            self.calls += 1
            self.seen_states.append(state)
        answers: Dict[str, Any] = {}
        for qid, qspec in questions.items():
            p = list(self.probs_by_qid[qid])
            if qspec["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": float(p[1]), "probabilities": {"false": p[0], "true": p[1]}}
            elif qspec["type"] == "choice":
                crit = qspec["criteria"]
                labels = list(crit.keys() if isinstance(crit, dict) else crit)
                answers[qid] = {
                    "type": "choice",
                    "choice": labels[int(np.argmax(p))],
                    "probabilities": {lbl: val for lbl, val in zip(labels, p)},
                }
            else:
                answers[qid] = {
                    "type": "score",
                    "score": float(sum(i * v for i, v in enumerate(p))),
                    "probabilities": {str(i): val for i, val in enumerate(p)},
                }
        return {
            "model": self.model_id,
            "answers": answers,
            "usage": {"input_tokens": 30, "output_tokens": 0},
            "cost_usd": self.cost_per_call,
            "latency_ms": 1.0,
        }


def test_omega_online_sliding_window_budget_controller():
    uncertain_local = _FixedProbEngine("local", {"ok": [0.45, 0.55]})
    confident_t2 = _FixedProbEngine("t2", {"ok": [0.05, 0.95]}, cost_per_call=0.01)

    omega = OmegaDecisionEngine(
        local_laya=uncertain_local,
        local_vega=None,
        tier2_engine=confident_t2,
        escalation_threshold=0.80,
        max_escalation_fraction=0.20,
        window_size=10,
    )
    q = {"ok": {"type": "noul", "instructions": "Is ok?"}}

    # 10 consecutive uncertain single predict() calls with max_escalation_fraction=0.20 -> ONLY 2 escalate!
    for i in range(10):
        omega.predict(f"uncertain_{i}", q)
    assert confident_t2.calls == 2
    assert omega.stats["tier2_escalated"] == 2.0
    assert omega.stats["budget_capped_local"] == 8.0
    assert omega.online_escalation_rate == pytest.approx(0.20, abs=1e-6)

    # Next 10 uncertain calls over sliding window=10 -> still strictly <= 20% (4 total across 20 calls)!
    for i in range(10, 20):
        omega.predict(f"uncertain_{i}", q)
    assert confident_t2.calls == 4
    assert omega.online_escalation_rate <= 0.20 + 1e-6

    # Easy calls build window capacity so subsequent hard calls can escalate
    omega.reset_escalation_window()
    t2_before = confident_t2.calls
    for _ in range(8):
        omega.predict("easy", q, escalation_threshold=0.50)  # min_top1=0.55 >= 0.50 -> local (0)
    assert confident_t2.calls == t2_before
    for _ in range(2):
        omega.predict("hard", q, escalation_threshold=0.80)  # both fit within 2/10 = 0.20!
    assert confident_t2.calls == t2_before + 2


def test_omega_per_item_multimodal_partitioning_and_vega_multimodal():
    q = {"ok": {"type": "noul", "instructions": "Is ok?"}}

    # Case A: 9 text + 1 image with text-only local_laya -> ONLY the 1 image goes to Tier-2!
    text_local = _FixedProbEngine("laya-text", {"ok": [0.08, 0.92]}, supports_multimodal=False)
    cloud_t2 = _FixedProbEngine("cloud-t2", {"ok": [0.90, 0.10]}, supports_multimodal=True)
    omega = OmegaDecisionEngine(
        local_laya=text_local,
        local_vega=None,
        tier2_engine=cloud_t2,
        escalation_threshold=0.80,
        max_escalation_fraction=0.0,
    )
    batch: List[Any] = [f"text_{i}" for i in range(9)]
    batch.insert(4, {"text": "check pic", "image": b"fake-jpeg-bytes"})  # index 4 is multimodal
    outs = omega.predict_batch(batch, q)

    assert len(outs) == 10
    assert text_local.calls == 9
    assert cloud_t2.calls == 1
    assert omega.stats["multimodal_routed"] == 1.0
    assert omega.stats["local_resolved"] == 9.0
    # Index 4 got Tier-2 answer (0.10); all 9 text items kept local answer (0.92)!
    assert outs[4]["answers"]["ok"]["noul"] == pytest.approx(0.10, abs=1e-3)
    for idx in range(10):
        if idx != 4:
            assert outs[idx]["answers"]["ok"]["noul"] == pytest.approx(0.92, abs=1e-3)

    # Case B: local_vega.supports_multimodal=True handles multimodal locally without cloud Tier-2!
    mm_vega = _FixedProbEngine("vega-mm", {"ok": [0.06, 0.94]}, supports_multimodal=True)
    cloud_t2_b = _FixedProbEngine("cloud-t2-b", {"ok": [0.90, 0.10]}, supports_multimodal=True)
    omega_mm = OmegaDecisionEngine(
        local_laya=text_local,
        local_vega=mm_vega,
        tier2_engine=cloud_t2_b,
        escalation_threshold=0.80,
        max_escalation_fraction=0.50,
    )
    res_single = omega_mm.predict({"text": "image item", "image": b"bytes"}, q)
    assert cloud_t2_b.calls == 0
    assert mm_vega.calls == 1
    assert res_single["answers"]["ok"]["noul"] == pytest.approx(0.94, abs=1e-3)

    res_batch = omega_mm.predict_batch(["txt1", {"text": "img2", "image": b"bytes"}], q)
    assert len(res_batch) == 2
    assert cloud_t2_b.calls == 0


def test_omega_consistent_log_linear_pooling_and_thread_safe_stats():
    p_loc = np.array([0.20, 0.80], dtype=np.float64)
    p_t2 = np.array([0.85, 0.15], dtype=np.float64)
    w_t2 = 0.70

    loc_eng = _FixedProbEngine("loc", {"ok": p_loc.tolist()})
    t2_eng = _FixedProbEngine("t2", {"ok": p_t2.tolist()})
    omega = OmegaDecisionEngine(
        local_laya=loc_eng,
        local_vega=None,
        tier2_engine=t2_eng,
        escalation_threshold=0.95,
        max_escalation_fraction=1.0,
        tier2_blend_weight=w_t2,
    )
    q = {"ok": {"type": "noul", "instructions": "ok?"}}
    res = omega.predict("state", q)

    expected = _log_linear_pool(p_loc, p_t2, w_t2)
    linear = (1.0 - w_t2) * p_loc + w_t2 * p_t2
    # Confirm log-linear (NOT linear) pooling was applied!
    assert abs(expected[1] - linear[1]) > 0.03
    assert res["answers"]["ok"]["noul"] == pytest.approx(expected[1], abs=1e-4)

    # Thread-safe stats under concurrent threads
    omega_conc = OmegaDecisionEngine(
        local_laya=_FixedProbEngine("loc", {"ok": [0.1, 0.9]}),
        local_vega=None,
        tier2_engine=_FixedProbEngine("t2", {"ok": [0.1, 0.9]}),
        escalation_threshold=0.80,
    )
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(omega_conc.predict, f"s{i}", q) for i in range(100)]
        for f in futs:
            f.result()
    snap = omega_conc.get_stats()
    assert snap["total_cases"] == 100.0
    assert snap["local_resolved"] + snap["tier2_escalated"] == 100.0


def test_omega_few_shot_adapt_and_save_load_adapter_roundtrip(tmp_path: Path):
    """Verify `adapt()` fits ClassMultiplierOptimizer + TemperatureScaler + optional TTT and round-trips via JSON."""

    class _SkewedLocalEngine(BaseDecisionEngine):
        def __init__(self) -> None:
            super().__init__(model_id="skewed-local")
            self.ttt_fit_calls = 0
            self.fitted_heads: List[str] = []

        def fit_ttt(self, rows: Any, questions: Any, save_dir: Any = None) -> Dict[str, Any]:
            self.ttt_fit_calls += 1
            self.fitted_heads = list(questions.keys())
            return {"status": "ok"}

        def predict(self, state: Any, questions: Dict[str, Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            tag = str(state)
            if tag.startswith("rare_"):
                # Minority class 'B' sits slightly below 'A' before multiplier adaptation
                probs = {"A": 0.44, "B": 0.38, "C": 0.18}
            elif tag.startswith("mid_"):
                probs = {"A": 0.10, "B": 0.05, "C": 0.85}
            else:
                probs = {"A": 0.82, "B": 0.06, "C": 0.12}
            return {
                "model": self.model_id,
                "answers": {"cls": {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}},
                "usage": {"input_tokens": 20, "output_tokens": 0},
                "latency_ms": 1.0,
            }

    t2_spy = _FixedProbEngine("t2-unused", {"cls": [0.33, 0.33, 0.34]})
    local_eng = _SkewedLocalEngine()
    omega = OmegaDecisionEngine(
        local_laya=None,
        local_vega=local_eng,
        tier2_engine=t2_spy,
        escalation_threshold=0.10,
        max_escalation_fraction=0.0,
    )
    q = {"cls": {"type": "choice", "instructions": "Classify", "criteria": ["A", "B", "C"]}}

    labeled = (
        [{"state": f"maj_{i}", "expected": {"cls": "A"}} for i in range(30)]
        + [{"state": f"mid_{i}", "expected": {"cls": "C"}} for i in range(15)]
        + [{"state": f"rare_{i}", "expected": {"cls": "B"}} for i in range(15)]
    )

    bundle_path = tmp_path / "omega_adapter.json"
    report = omega.adapt(labeled, q, save_path=bundle_path)
    assert t2_spy.calls == 0  # 100% local $0 adaptation!
    assert local_eng.ttt_fit_calls == 1
    assert report["ttt_fitted"] is True
    assert "cls" in report["fitted_questions"]
    assert report["metrics"]["cls"]["after_macro_f1"] > report["metrics"]["cls"]["before_macro_f1"] + 0.15
    assert report["temperature_scaler"] is not None
    assert bundle_path.is_file()

    # Predictions after adapt() recover minority class 'B'
    pred_adapted = omega.predict("rare_test", q)
    assert pred_adapted["answers"]["cls"]["choice"] == "B"

    # Load into a brand-new OmegaDecisionEngine and verify identical predictions!
    omega_reloaded = OmegaDecisionEngine(
        local_laya=None,
        local_vega=_SkewedLocalEngine(),
        tier2_engine=t2_spy,
        escalation_threshold=0.10,
        max_escalation_fraction=0.0,
        adapter_path=bundle_path,
    )
    pred_reloaded = omega_reloaded.predict("rare_test", q)
    assert pred_reloaded["answers"]["cls"]["choice"] == "B"
    assert pred_reloaded["answers"]["cls"]["probabilities"] == pytest.approx(
        pred_adapted["answers"]["cls"]["probabilities"], abs=1e-6
    )


# ---------------------------------------------------------------------------
# 6. OpenAICompatibleTier2Engine Tests
# ---------------------------------------------------------------------------


def test_openai_tier2_structured_verdict_reasoning_tags_cost_and_explain():
    captured_payloads: List[Dict[str, Any]] = []

    def fake_transport(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        captured_payloads.append(payload)
        # Explain call vs decision call
        if "EVALUATION_REPORT" in payload["messages"][-1]["content"]:
            return {
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": "<think>checking numbers 343 vs 999</think>\n"
                            "The response failed is_faithful because it stated 999 m/s instead of 343 m/s."
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 35},
            }
        json_body = {
            "team": {"c": "billing", "p": [12, 88]},
            "is_faithful": {"c": "false", "p": [86, 14]},
            "severity": {"c": "2", "p": [5, 15, 80]},
            "rationale": "Answer contradicts source context on speed of sound.",
        }
        return {
            "model": payload["model"],
            "choices": [
                {
                    "message": {
                        "content": f"<think>step by step reasoning</think>\n```json\n{json.dumps(json_body)}\n```"
                    }
                }
            ],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
        }

    eng = OpenAICompatibleTier2Engine(
        model_id="o3-mini",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        reasoning_effort="medium",
        retry_backoff_s=0.0,
        transport_fn=fake_transport,
    )
    assert eng.url == "https://api.openai.com/v1/chat/completions"

    qs = {
        "team": {"type": "choice", "instructions": "Pick team", "criteria": ["shipping", "billing"]},
        "is_faithful": {"type": "noul", "instructions": "Is grounded?"},
        "severity": {"type": "score", "instructions": "Severity", "criteria": ["none", "minor", "major"]},
    }
    out = eng.predict({"context": "343 m/s", "answer": "999 m/s"}, qs)

    # Reasoning model payload omits `temperature` and passes `reasoning_effort` + `max_completion_tokens`
    assert "temperature" not in captured_payloads[0]
    assert captured_payloads[0]["reasoning_effort"] == "medium"
    assert "max_completion_tokens" in captured_payloads[0]

    # Canonical output verification
    assert out["answers"]["team"]["choice"] == "billing"
    assert out["answers"]["team"]["probabilities"]["billing"] == pytest.approx(0.88, abs=1e-3)
    assert len(out["answers"]["team"]["probs"]) == 2
    assert out["answers"]["is_faithful"]["holds"] is False
    assert out["answers"]["is_faithful"]["noul"] == pytest.approx(0.14, abs=1e-3)
    assert out["answers"]["severity"]["score"] == pytest.approx(1.75, abs=1e-2)
    assert out["usage"]["input_tokens"] == 1000
    assert out["usage"]["output_tokens"] == 200
    assert out["cost_usd"] > 0.0
    assert "contradicts" in out["rationale"]

    # On-failure rationale synthesis via explain(state, report)
    rep = EvaluationReport(
        state={"context": "343 m/s", "answer": "999 m/s"},
        judgements={
            "is_faithful": NoulResult(name="is_faithful", confidence=0.8, holds=False, prob_true=0.14),
            "hallucination_severity": ScoreResult(name="hallucination_severity", confidence=0.8, score=1.75),
        },
        latency_ms=12.0,
        input_tokens=100,
    )
    explanation = eng.explain(rep.state, rep)
    assert "<think>" not in explanation
    assert "999 m/s" in explanation and "343 m/s" in explanation

    # Async apredict + aexplain
    aout = asyncio.run(eng.apredict({"context": "343 m/s", "answer": "999 m/s"}, qs))
    assert aout["answers"]["team"]["choice"] == "billing"
    aexp = asyncio.run(eng.aexplain(rep.state, rep))
    assert "343 m/s" in aexp

    # Localhost URL computes $0.00 cost; strict budget cap raises BudgetExceededError
    local_eng = OpenAICompatibleTier2Engine(
        model_id="compassjudger-2",
        base_url="http://127.0.0.1:8000",
        transport_fn=fake_transport,
    )
    l_out = local_eng.predict("s", qs)
    assert l_out["cost_usd"] == 0.0

    capped = OpenAICompatibleTier2Engine(
        model_id="gpt-4o",
        max_budget_usd=0.0001,
        transport_fn=fake_transport,
    )
    capped.predict("s1", qs)  # pushes total_cost_usd > $0.0001
    with pytest.raises(BudgetExceededError):
        capped.predict("s2", qs)
