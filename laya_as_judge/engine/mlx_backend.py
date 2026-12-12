"""MLX backend for Apple Silicon hardware acceleration."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Union

from .base import BaseDecisionEngine, validate_question_spec


class MLXBackend(BaseDecisionEngine):
    """Executes Laya models natively on Apple Silicon GPU/ANE using MLX.

    Achieves sub-15ms end-to-end latency for typed decisions with zero output tokens.
    Guards MLX execution with a per-instance `threading.RLock()` for thread safety
    under concurrent FastAPI load and provides chunked `predict_batch` execution.
    """

    def __init__(
        self,
        model_id: str = "aac6fef/laya-mlx",
        device: str = "gpu",
        dtype: str = "float16",
        batch_size: int = 16,
    ):
        super().__init__(model_id=model_id)
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.RLock()
        try:
            import laya_mlx as laya

            self._agent = laya.load(model_id, device=device, dtype=dtype, batch_size=self.batch_size)
        except ImportError as e:
            raise ImportError(
                "MLXBackend requires Apple Silicon and 'laya-mlx'. "
                "Install with: pip install 'laya-as-judge[mlx]' on macOS."
            ) from e

    def predict(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        t0 = time.perf_counter()
        with self._lock:
            if kwargs:
                try:
                    raw_result = self._agent.predict(state, normalized_q, **kwargs)
                except TypeError:
                    raw_result = self._agent.predict(state, normalized_q)
            else:
                raw_result = self._agent.predict(state, normalized_q)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_result["latency_ms"] = round(latency_ms, 2)
        return raw_result

    def predict_batch(
        self,
        states: List[Union[str, Dict[str, Any], List[Any]]],
        questions: Dict[str, Dict[str, Any]],
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Execute batched forward passes under MLX thread lock."""
        if not states:
            return []
        normalized_q = {qid: validate_question_spec(qid, q) for qid, q in questions.items()}
        bs = max(1, int(batch_size or self.batch_size))

        if hasattr(self._agent, "predict_batch"):
            results: List[Dict[str, Any]] = []
            for start in range(0, len(states), bs):
                chunk = states[start : start + bs]
                t0 = time.perf_counter()
                with self._lock:
                    try:
                        chunk_res = self._agent.predict_batch(chunk, normalized_q, batch_size=bs, **kwargs)
                    except TypeError:
                        chunk_res = self._agent.predict_batch(chunk, normalized_q)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = round(elapsed_ms / max(1, len(chunk)), 2)
                for r in chunk_res:
                    r.setdefault("latency_ms", per_item_ms)
                results.extend(chunk_res)
            return results

        with self._lock:
            return [self.predict(s, normalized_q, **kwargs) for s in states]
