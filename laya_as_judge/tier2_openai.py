"""Zero-mandatory-dependency OpenAI-compatible Tier-2 Decision & Explainer Engine.

Calls any OpenAI-compatible `/v1/chat/completions` endpoint — including OpenAI
(`o3-mini`, `o4-mini`, `gpt-4o-mini`, `gpt-4.1-mini`), vLLM, Ollama, llama.cpp
(`Atla Selene`, `CompassJudger-2`, `Flow-Judge`, `DeepSeek-R1`), and OpenRouter —
using pooled `httpx.Client` / `httpx.AsyncClient` when `httpx` is installed, with a
zero-dependency `urllib.request` fallback and an injectable `transport_fn` for
deterministic offline testing.

Capabilities:
  - Structured JSON verdict extraction into canonical `BaseDecisionEngine` output
    (`probabilities`/`probs`, `choice`, `holds`, `score`, `cost_usd`,
    `usage.input_tokens`, `usage.output_tokens`, `rationale`).
  - `explain(state, report) -> str` for on-failure rationale synthesis.
  - Reasoning-model friendly (`<think>...</think>` stripping, optional
    `reasoning_effort`, omitting unsupported `temperature` on `o1`/`o3`/`o4` models).
  - Smart retry policy (retries only 429, 5xx, and connection/timeout errors) and
    optional USD budget cap (`BudgetExceededError`).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import numpy as np

from .engine.base import (
    BaseDecisionEngine,
    confidence_from_probs,
    render_options,
    serialize_state,
)
from .engine.http_systemone_backend import (
    AsyncTransportFn,
    SystemOneHTTPError,
    TransportFn,
    _default_urllib_transport,
    _extract_http_status_code,
    _import_httpx,
    _is_retryable_error,
    _strip_media,
    normalize_decision_questions,
)
from .tier2_gemini import BudgetExceededError, CostTracker

# Reference USD per 1M tokens (input, output) for common OpenAI-compatible endpoints.
# Localhost endpoints default to (0.0, 0.0) unless explicit rates are provided.
OPENAI_MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4")


def _is_localhost_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def _is_reasoning_model(model_name: str) -> bool:
    base = model_name.rsplit("/", 1)[-1].lower()
    return any(base.startswith(pref) for pref in _REASONING_MODEL_PREFIXES)


def _canonical_labels(qspec: Mapping[str, Any]) -> List[str]:
    qtype = qspec["type"]
    if qtype == "noul":
        return ["false", "true"]
    if qtype == "score":
        return [str(i) for i in range(len(qspec["criteria"]))]
    crit = qspec["criteria"]
    return [str(k) for k in (crit.keys() if isinstance(crit, Mapping) else crit)]


def _strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extract the top-level JSON object from an LLM completion string."""
    cleaned = _strip_think_tags(raw_text)
    if not cleaned:
        return {}

    # 1. Direct JSON parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2. Markdown code fence
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    # 3. Balanced outermost braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    return {}


def build_openai_decision_messages(
    state: Union[str, Dict[str, Any], List[Any]],
    questions: Mapping[str, Mapping[str, Any]],
    *,
    system_hint: Optional[str] = None,
    include_rationale: bool = True,
) -> List[Dict[str, str]]:
    """Build concise system+user messages requesting strict JSON typed decisions."""
    clean_state = _strip_media(state)
    state_txt = serialize_state(clean_state)

    sys_lines = [
        "You are a calibrated typed-decision judge. Respond ONLY with a valid JSON object (no markdown prose).",
        'For every question ID, output an object with keys: "c" (exact option label string), '
        '"p" (calibrated probability list in exact listed option order summing to 100 or 1.0).',
    ]
    if include_rationale:
        sys_lines.append(
            'Optionally include a concise top-level "rationale" string (1-3 sentences) summarizing the key evidence.'
        )
    if system_hint:
        sys_lines.append(f"Domain guidance: {system_hint}")

    user_lines: List[str] = []
    if state_txt and state_txt != "{}":
        user_lines.append(f"STATE:\n{state_txt}\n")
    user_lines.append("QUESTIONS:")
    for qid, qspec in questions.items():
        labels = _canonical_labels(qspec)
        opts_rendered = render_options(dict(qspec))
        opt_summary = " | ".join(
            f"[{idx}:{lbl}] {txt}" for idx, (lbl, txt) in enumerate(zip(labels, opts_rendered))
        )
        user_lines.append(f"- {qid} ({qspec['type']}): {qspec['instructions']}\n  Options ({len(labels)}): {opt_summary}")

    return [
        {"role": "system", "content": "\n".join(sys_lines)},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def parse_openai_structured_verdict(
    raw_content: str,
    questions: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Parse OpenAI chat-completion JSON content into canonical `answers` and optional `rationale`."""
    parsed = _extract_json_object(raw_content)
    # Support both top-level `{qid: {...}, "rationale": ...}` and nested `{"answers": {qid: {...}}, "rationale": ...}`
    answers_container = (
        parsed["answers"]
        if isinstance(parsed.get("answers"), Mapping) and not any(qid in parsed for qid in questions)
        else parsed
    )

    rationale: Optional[str] = None
    if isinstance(parsed.get("rationale"), str) and parsed["rationale"].strip():
        rationale = parsed["rationale"].strip()
    elif isinstance(parsed.get("reason"), str) and parsed["reason"].strip():
        rationale = parsed["reason"].strip()

    per_q_rationales: List[str] = []
    answers: Dict[str, Dict[str, Any]] = {}

    for qid, qspec in questions.items():
        qtype = qspec["type"]
        labels = _canonical_labels(qspec)
        k = len(labels)
        raw_item = answers_container.get(qid)
        item = raw_item if isinstance(raw_item, Mapping) else {}

        # Extract chosen label from c / choice / holds / score / value
        chosen_raw: Optional[str] = None
        if "c" in item and item["c"] is not None:
            chosen_raw = str(item["c"])
        elif qtype == "choice" and "choice" in item and item["choice"] is not None:
            chosen_raw = str(item["choice"])
        elif qtype == "noul" and "holds" in item and isinstance(item["holds"], bool):
            chosen_raw = "true" if item["holds"] else "false"
        elif qtype == "noul" and "noul" in item:
            try:
                chosen_raw = "true" if float(item["noul"]) >= 0.5 else "false"
            except (TypeError, ValueError):
                chosen_raw = None
        elif qtype == "score" and "score" in item:
            try:
                lvl = int(round(float(item["score"])))
                chosen_raw = str(max(0, min(k - 1, lvl)))
            except (TypeError, ValueError):
                chosen_raw = None
        elif isinstance(raw_item, bool) and qtype == "noul":
            chosen_raw = "true" if raw_item else "false"
        elif isinstance(raw_item, (str, int, float)):
            chosen_raw = str(raw_item)

        chosen = labels[0]
        if chosen_raw is not None:
            if chosen_raw in labels:
                chosen = chosen_raw
            else:
                low_map = {lbl.lower(): lbl for lbl in labels}
                c_low = chosen_raw.lower().strip()
                if c_low in low_map:
                    chosen = low_map[c_low]
                elif qtype == "noul" and c_low in ("yes", "1", "pass", "passed"):
                    chosen = "true"
                elif qtype == "noul" and c_low in ("no", "0", "fail", "failed"):
                    chosen = "false"
        chosen_idx = labels.index(chosen)

        # Extract probability simplex from p / probs / probabilities / noul
        probs: Optional[np.ndarray] = None
        raw_p = item.get("p") if "p" in item else item.get("probs")
        if isinstance(raw_p, list) and len(raw_p) == k:
            try:
                arr = np.array([max(0.0, float(x)) for x in raw_p], dtype=np.float64)
                if np.all(np.isfinite(arr)) and float(np.sum(arr)) > 0.0:
                    probs = arr / float(np.sum(arr))
            except Exception:
                probs = None
        elif isinstance(item.get("probabilities"), Mapping):
            pdict = item["probabilities"]
            try:
                arr = np.array([max(0.0, float(pdict.get(lbl, 0.0))) for lbl in labels], dtype=np.float64)
                if np.all(np.isfinite(arr)) and float(np.sum(arr)) > 0.0:
                    probs = arr / float(np.sum(arr))
            except Exception:
                probs = None
        elif qtype == "noul" and "noul" in item:
            try:
                pt = float(np.clip(float(item["noul"]), 1e-4, 1.0 - 1e-4))
                probs = np.array([1.0 - pt, pt], dtype=np.float64)
            except Exception:
                probs = None

        if probs is None:
            if k > 1:
                probs = np.full(k, 0.15 / float(k - 1), dtype=np.float64)
                probs[chosen_idx] = 0.85
            else:
                probs = np.ones(1, dtype=np.float64)
        elif chosen_raw is not None and int(np.argmax(probs)) != chosen_idx:
            max_idx = int(np.argmax(probs))
            probs[chosen_idx], probs[max_idx] = probs[max_idx], probs[chosen_idx]

        probs = np.clip(probs, 1e-4, 1.0)
        probs /= float(np.sum(probs))
        conf = round(confidence_from_probs(probs, k), 4)
        probs_list_rounded = [round(float(v), 6) for v in probs]

        q_rat = item.get("rationale") or item.get("reason")
        if isinstance(q_rat, str) and q_rat.strip():
            per_q_rationales.append(f"{qid}: {q_rat.strip()}")

        if qtype == "choice":
            ans_dict: Dict[str, Any] = {
                "type": "choice",
                "choice": labels[int(np.argmax(probs))],
                "probabilities": {lbl: val for lbl, val in zip(labels, probs_list_rounded)},
                "probs": probs_list_rounded,
                "confidence": conf,
                "answer_confidence": round(float(np.max(probs)), 6),
            }
        elif qtype == "score":
            exp_score = float(np.sum(np.arange(k, dtype=np.float64) * probs))
            ans_dict = {
                "type": "score",
                "score": round(exp_score, 4),
                "legend": {str(i): str(c) for i, c in enumerate(qspec["criteria"])},
                "probabilities": {str(i): val for i, val in enumerate(probs_list_rounded)},
                "probs": probs_list_rounded,
                "confidence": conf,
                "answer_confidence": round(float(np.max(probs)), 6),
            }
        else:
            p_true = float(probs[1]) if k >= 2 else 0.5
            ans_dict = {
                "type": "noul",
                "noul": round(p_true, 6),
                "holds": bool(p_true >= 0.5),
                "probabilities": {"false": round(1.0 - p_true, 6), "true": round(p_true, 6)},
                "probs": [round(1.0 - p_true, 6), round(p_true, 6)],
                "confidence": conf,
                "answer_confidence": round(float(max(p_true, 1.0 - p_true)), 6),
            }

        if isinstance(q_rat, str) and q_rat.strip():
            ans_dict["rationale"] = q_rat.strip()
        answers[qid] = ans_dict

    if rationale is None and per_q_rationales:
        rationale = " ".join(per_q_rationales)
    return answers, rationale


class OpenAICompatibleTier2Engine(BaseDecisionEngine):
    """OpenAI-compatible `/v1/chat/completions` Tier-2 Decision & On-Failure Explainer Engine.

    Works with OpenAI (`o3-mini`, `gpt-4o-mini`), vLLM, Ollama, llama.cpp
    (`Atla Selene`, `CompassJudger-2`, `Flow-Judge`), and any OpenAI-compatible router.
    """

    supports_multimodal: bool = False

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        *,
        base_url: str = "https://api.openai.com",
        endpoint: str = "/v1/chat/completions",
        api_key: Optional[str] = None,
        timeout_s: float = 45.0,
        max_retries: int = 3,
        max_workers: int = 8,
        temperature: Optional[float] = 0.0,
        max_tokens: int = 512,
        reasoning_effort: Optional[str] = None,
        use_json_response_format: bool = True,
        include_rationale: bool = True,
        system_hint: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        input_usd_per_1m: Optional[float] = None,
        output_usd_per_1m: Optional[float] = None,
        max_budget_usd: Optional[float] = None,
        cost_tracker: Optional[CostTracker] = None,
        retry_backoff_s: float = 0.4,
        use_httpx: bool = True,
        transport_fn: Optional[TransportFn] = None,
        async_transport_fn: Optional[AsyncTransportFn] = None,
    ):
        super().__init__(model_id=model_id)
        self.base_url = base_url.rstrip("/")
        ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        # Avoid duplicating `/v1` when base_url already ends with `/v1`
        if self.base_url.endswith("/v1") and ep.startswith("/v1/"):
            ep = ep[3:]
        self.endpoint = ep
        self._api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.max_workers = max(1, int(max_workers))
        self.temperature = temperature
        self.max_tokens = max(32, int(max_tokens))
        self.reasoning_effort = reasoning_effort
        self.use_json_response_format = bool(use_json_response_format)
        self.include_rationale = bool(include_rationale)
        self.system_hint = system_hint
        self.extra_headers: Dict[str, str] = dict(extra_headers or {})
        self.input_usd_per_1m = float(input_usd_per_1m) if input_usd_per_1m is not None else None
        self.output_usd_per_1m = float(output_usd_per_1m) if output_usd_per_1m is not None else None
        self.max_budget_usd = float(max_budget_usd) if max_budget_usd is not None else None
        self.cost_tracker = cost_tracker
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._use_httpx = bool(use_httpx)

        self._custom_transport = transport_fn
        self._custom_async_transport = async_transport_fn

        self._client_lock = threading.RLock()
        self._httpx_client: Optional[Any] = None
        self._httpx_async_client: Optional[Any] = None
        self._executor_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None

        self._usage_lock = threading.RLock()
        self.total_calls: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cost_usd: float = 0.0

    @property
    def url(self) -> str:
        return f"{self.base_url}{self.endpoint}"

    def _resolve_api_key(self) -> Optional[str]:
        if self._api_key is not None:
            return self._api_key
        return os.environ.get("OPENAI_API_KEY")

    def _headers(self, extra_headers: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.extra_headers:
            headers.update({str(k): str(v) for k, v in self.extra_headers.items()})
        key = self._resolve_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if extra_headers:
            headers.update({str(k): str(v) for k, v in extra_headers.items()})
        return headers

    def _pricing_for_model(self, model_name: str) -> Tuple[float, float]:
        if self.input_usd_per_1m is not None or self.output_usd_per_1m is not None:
            return (
                float(self.input_usd_per_1m or 0.0),
                float(self.output_usd_per_1m or 0.0),
            )
        if _is_localhost_url(self.base_url):
            return (0.0, 0.0)
        if model_name in OPENAI_MODEL_PRICING_USD_PER_1M:
            return OPENAI_MODEL_PRICING_USD_PER_1M[model_name]
        base = model_name.rsplit("/", 1)[-1]
        if base in OPENAI_MODEL_PRICING_USD_PER_1M:
            return OPENAI_MODEL_PRICING_USD_PER_1M[base]
        return (0.0, 0.0)

    def _check_budget(self) -> None:
        if self.cost_tracker is not None:
            self.cost_tracker.check_can_spend(0.0005)
        if self.max_budget_usd is not None:
            with self._usage_lock:
                if self.total_cost_usd >= self.max_budget_usd:
                    raise BudgetExceededError(
                        f"OpenAICompatibleTier2Engine budget cap reached: "
                        f"${self.total_cost_usd:.4f} >= ${self.max_budget_usd:.4f}"
                    )

    def _record_usage(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        in_rate, out_rate = self._pricing_for_model(model_name)
        cost = (max(0, int(input_tokens)) / 1_000_000.0) * in_rate + (
            max(0, int(output_tokens)) / 1_000_000.0
        ) * out_rate
        with self._usage_lock:
            self.total_calls += 1
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            self.total_cost_usd += cost
        return cost

    def _get_httpx_client(self) -> Optional[Any]:
        if not self._use_httpx:
            return None
        with self._client_lock:
            if self._httpx_client is not None:
                return self._httpx_client
            httpx = _import_httpx()
            if httpx is None:
                return None
            limits = httpx.Limits(
                max_connections=max(16, self.max_workers * 2),
                max_keepalive_connections=max(8, self.max_workers),
            )
            self._httpx_client = httpx.Client(timeout=self.timeout_s, limits=limits)
            return self._httpx_client

    def _get_httpx_async_client(self) -> Optional[Any]:
        if not self._use_httpx:
            return None
        with self._client_lock:
            if self._httpx_async_client is not None:
                return self._httpx_async_client
            httpx = _import_httpx()
            if httpx is None:
                return None
            limits = httpx.Limits(
                max_connections=max(16, self.max_workers * 2),
                max_keepalive_connections=max(8, self.max_workers),
            )
            self._httpx_async_client = httpx.AsyncClient(timeout=self.timeout_s, limits=limits)
            return self._httpx_async_client

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_workers,
                    thread_name_prefix="laya-openai-t2",
                )
            return self._executor

    def close(self) -> None:
        with self._client_lock:
            if self._httpx_client is not None:
                try:
                    self._httpx_client.close()
                finally:
                    self._httpx_client = None
        with self._executor_lock:
            if self._executor is not None:
                try:
                    self._executor.shutdown(wait=True)
                finally:
                    self._executor = None

    async def aclose(self) -> None:
        async_client: Optional[Any] = None
        with self._client_lock:
            async_client = self._httpx_async_client
            self._httpx_async_client = None
        if async_client is not None:
            await async_client.aclose()
        self.close()

    def __enter__(self) -> OpenAICompatibleTier2Engine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> OpenAICompatibleTier2Engine:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _sync_send(self, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        if self._custom_transport is not None:
            return self._custom_transport(self.url, payload, headers, self.timeout_s)
        client = self._get_httpx_client()
        if client is None:
            return _default_urllib_transport(self.url, payload, headers, self.timeout_s)
        try:
            resp = client.post(self.url, json=payload, headers=headers, timeout=self.timeout_s)
        except Exception as exc:
            raise RuntimeError(f"Connection error calling {self.url}: {exc}") from exc
        if resp.status_code >= 400:
            body = resp.text[:500]
            raise SystemOneHTTPError(
                f"HTTP {resp.status_code} from {self.url}: {body}",
                status_code=int(resp.status_code),
                body=body,
            )
        return resp.json()

    async def _async_send(self, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        if self._custom_async_transport is not None:
            return await self._custom_async_transport(self.url, payload, headers, self.timeout_s)
        if self._custom_transport is not None:
            return await asyncio.to_thread(self._custom_transport, self.url, payload, headers, self.timeout_s)
        client = self._get_httpx_async_client()
        if client is None:
            return await asyncio.to_thread(_default_urllib_transport, self.url, payload, headers, self.timeout_s)
        try:
            resp = await client.post(self.url, json=payload, headers=headers, timeout=self.timeout_s)
        except Exception as exc:
            raise RuntimeError(f"Connection error calling {self.url}: {exc}") from exc
        if resp.status_code >= 400:
            body = resp.text[:500]
            raise SystemOneHTTPError(
                f"HTTP {resp.status_code} from {self.url}: {body}",
                status_code=int(resp.status_code),
                body=body,
            )
        return resp.json()

    def _post_with_retries(self, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return self._sync_send(payload, headers)
            except Exception as exc:
                last_err = exc
                if not _is_retryable_error(exc):
                    if isinstance(exc, SystemOneHTTPError):
                        raise
                    raise SystemOneHTTPError(
                        f"OpenAICompatibleTier2Engine non-retryable error from {self.url}: {exc}",
                        status_code=_extract_http_status_code(exc),
                    ) from exc
                if attempt + 1 < self.max_retries and self.retry_backoff_s > 0.0:
                    time.sleep(self.retry_backoff_s * (2**attempt))
        raise RuntimeError(
            f"OpenAICompatibleTier2Engine request to {self.url} failed after {self.max_retries} attempt(s): {last_err}"
        ) from last_err

    async def _apost_with_retries(self, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return await self._async_send(payload, headers)
            except Exception as exc:
                last_err = exc
                if not _is_retryable_error(exc):
                    if isinstance(exc, SystemOneHTTPError):
                        raise
                    raise SystemOneHTTPError(
                        f"OpenAICompatibleTier2Engine non-retryable error from {self.url}: {exc}",
                        status_code=_extract_http_status_code(exc),
                    ) from exc
                if attempt + 1 < self.max_retries and self.retry_backoff_s > 0.0:
                    await asyncio.sleep(self.retry_backoff_s * (2**attempt))
        raise RuntimeError(
            f"OpenAICompatibleTier2Engine request to {self.url} failed after {self.max_retries} attempt(s): {last_err}"
        ) from last_err

    def _build_chat_payload(
        self,
        messages: List[Dict[str, str]],
        *,
        model_name: str,
        json_mode: bool,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
        }
        is_reasoning = _is_reasoning_model(model_name)
        eff_max_tokens = int(max_tokens if max_tokens is not None else self.max_tokens)
        if is_reasoning:
            payload["max_completion_tokens"] = eff_max_tokens
            eff_effort = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
            if eff_effort:
                payload["reasoning_effort"] = eff_effort
        else:
            payload["max_tokens"] = eff_max_tokens
            if self.temperature is not None:
                payload["temperature"] = float(self.temperature)
            eff_effort = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
            if eff_effort:
                payload["reasoning_effort"] = eff_effort
        if json_mode and self.use_json_response_format:
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def _extract_completion_text_and_usage(raw_resp: Mapping[str, Any]) -> Tuple[str, int, int]:
        choices = raw_resp.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message") or {}
            if isinstance(msg, Mapping):
                raw_c = msg.get("content")
                if isinstance(raw_c, str):
                    content = raw_c
                elif isinstance(raw_c, list):
                    content = "".join(
                        str(part.get("text", ""))
                        for part in raw_c
                        if isinstance(part, Mapping)
                    )
            elif isinstance(choices[0].get("text"), str):
                content = str(choices[0]["text"])

        usage = raw_resp.get("usage") or {}
        in_toks = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        out_toks = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        return content, in_toks, out_toks

    def predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        model_override: Optional[str] = None,
        system_hint_override: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        include_rationale: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute structured typed decisions over an OpenAI-compatible `/v1/chat/completions` endpoint."""
        normalized_q = normalize_decision_questions(questions)
        self._check_budget()

        target_model = model_override or self.model_id
        hint = system_hint_override if system_hint_override is not None else self.system_hint
        want_rat = self.include_rationale if include_rationale is None else bool(include_rationale)
        messages = build_openai_decision_messages(
            state, normalized_q, system_hint=hint, include_rationale=want_rat
        )
        payload = self._build_chat_payload(
            messages,
            model_name=target_model,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )

        t0 = time.perf_counter()
        raw_resp = self._post_with_retries(payload, self._headers())
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content, in_toks, out_toks = self._extract_completion_text_and_usage(raw_resp)
        call_cost = self._record_usage(target_model, in_toks, out_toks)
        answers, rationale = parse_openai_structured_verdict(content, normalized_q)

        return {
            "model": str(raw_resp.get("model") or target_model),
            "answers": answers,
            "usage": {
                "input_tokens": in_toks,
                "output_tokens": out_toks,
            },
            "cost_usd": round(call_cost, 8),
            "latency_ms": round(latency_ms, 2),
            "rationale": rationale,
        }

    async def apredict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        model_override: Optional[str] = None,
        system_hint_override: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        include_rationale: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Async structured typed decisions via `httpx.AsyncClient` (or `to_thread` fallback)."""
        normalized_q = normalize_decision_questions(questions)
        self._check_budget()

        target_model = model_override or self.model_id
        hint = system_hint_override if system_hint_override is not None else self.system_hint
        want_rat = self.include_rationale if include_rationale is None else bool(include_rationale)
        messages = build_openai_decision_messages(
            state, normalized_q, system_hint=hint, include_rationale=want_rat
        )
        payload = self._build_chat_payload(
            messages,
            model_name=target_model,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )

        t0 = time.perf_counter()
        raw_resp = await self._apost_with_retries(payload, self._headers())
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content, in_toks, out_toks = self._extract_completion_text_and_usage(raw_resp)
        call_cost = self._record_usage(target_model, in_toks, out_toks)
        answers, rationale = parse_openai_structured_verdict(content, normalized_q)

        return {
            "model": str(raw_resp.get("model") or target_model),
            "answers": answers,
            "usage": {
                "input_tokens": in_toks,
                "output_tokens": out_toks,
            },
            "cost_usd": round(call_cost, 8),
            "latency_ms": round(latency_ms, 2),
            "rationale": rationale,
        }

    def predict_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        questions: Dict[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Execute a batch of states concurrently using a persistent lazy ThreadPoolExecutor."""
        if not states:
            return []
        workers = min(len(states), self.max_workers)
        if workers <= 1:
            return [self.predict(s, questions, **kwargs) for s in states]
        pool = self._get_executor()
        futs = [pool.submit(self.predict, s, questions, **kwargs) for s in states]
        return [f.result() for f in futs]

    def _build_explain_messages(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        report: Any,
        *,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Build concise critique synthesis messages for `explain(state, report)`."""
        clean_state = _strip_media(state)
        state_txt = serialize_state(clean_state)

        failing: List[str] = []
        judgements_summary: Dict[str, Any] = {}
        passed: Optional[bool] = None

        if hasattr(report, "compute_failing_criteria"):
            failing = list(getattr(report, "failing_criteria", None) or report.compute_failing_criteria())
            passed = bool(getattr(report, "passed", len(failing) == 0))
            for k, j in (getattr(report, "judgements", None) or {}).items():
                judgements_summary[str(k)] = j.to_dict() if hasattr(j, "to_dict") else str(j)
        elif isinstance(report, Mapping):
            failing = list(report.get("failing_criteria") or [])
            if "passed" in report:
                passed = bool(report["passed"])
            j_map = report.get("judgements") or report.get("answers") or {}
            if isinstance(j_map, Mapping):
                judgements_summary = dict(j_map)

        sys_text = system_prompt or (
            "You are a concise AI evaluation explainer. Given an evaluated input STATE and a typed "
            "evaluation REPORT, explain in 2-4 plain sentences why the verdict occurred, citing the "
            "exact failing criteria and concrete evidence from STATE."
        )
        report_blob = json.dumps(
            {
                "passed": passed,
                "failing_criteria": failing,
                "judgements": judgements_summary,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        user_text = f"STATE:\n{state_txt}\n\nEVALUATION_REPORT:\n{report_blob}\n\nProvide a concise grounded rationale:"
        return [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_text},
        ]

    def explain(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        report: Any,
        *,
        model_override: Optional[str] = None,
        max_tokens: int = 256,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Synthesize a concise human-readable failure rationale for `state` and `report`."""
        self._check_budget()
        target_model = model_override or self.model_id
        messages = self._build_explain_messages(state, report, system_prompt=system_prompt)
        payload = self._build_chat_payload(
            messages,
            model_name=target_model,
            json_mode=False,
            max_tokens=max_tokens,
        )
        raw_resp = self._post_with_retries(payload, self._headers())
        content, in_toks, out_toks = self._extract_completion_text_and_usage(raw_resp)
        self._record_usage(target_model, in_toks, out_toks)
        return _strip_think_tags(content)

    async def aexplain(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        report: Any,
        *,
        model_override: Optional[str] = None,
        max_tokens: int = 256,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Async version of `explain(state, report)`."""
        self._check_budget()
        target_model = model_override or self.model_id
        messages = self._build_explain_messages(state, report, system_prompt=system_prompt)
        payload = self._build_chat_payload(
            messages,
            model_name=target_model,
            json_mode=False,
            max_tokens=max_tokens,
        )
        raw_resp = await self._apost_with_retries(payload, self._headers())
        content, in_toks, out_toks = self._extract_completion_text_and_usage(raw_resp)
        self._record_usage(target_model, in_toks, out_toks)
        return _strip_think_tags(content)
