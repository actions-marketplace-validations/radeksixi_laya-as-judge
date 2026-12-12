"""Batch evaluation of datasets and CI/CD test suites with streaming JSONL & accurate accounting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sized, Union

import numpy as np

from .judges.base import BaseJudge
from .types import BatchEvaluationReport, EvaluationReport


@dataclass
class DetailedBatchEvaluationReport(BatchEvaluationReport):
    """BatchEvaluationReport reporting true wall-clock elapsed time separately from summed item latencies."""

    wall_clock_ms: float = 0.0
    sum_item_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        out = super().to_dict()
        out["wall_clock_ms"] = self.wall_clock_ms
        out["sum_item_latency_ms"] = self.sum_item_latency_ms
        return out


def _default_state_adapter(item: Any) -> Any:
    """Normalize common evaluation schema synonyms (e.g. Ragas, TruLens, LangSmith)."""
    if not isinstance(item, dict):
        return item
    d = dict(item)
    # Question / query synonym
    if "question" in d and "query" not in d:
        d["query"] = d.pop("question")
    # Contexts list synonym
    if "contexts" in d and "context" not in d:
        ctxs = d.pop("contexts")
        d["context"] = "\n".join(ctxs) if isinstance(ctxs, list) else str(ctxs)
    # Output / generation synonym for answer
    if "output" in d and "answer" not in d and "response" not in d:
        d["answer"] = d.pop("output")
    elif "generation" in d and "answer" not in d and "response" not in d:
        d["answer"] = d.pop("generation")
    return d


def iter_jsonl(file_path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Stream JSON objects line-by-line from a JSONL file without loading it into RAM."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}: {e}") from e


class BatchEvaluator:
    """High-throughput batch evaluator for datasets, test suites, and CI/CD runs."""

    def __init__(
        self,
        judge: Any,
        estimated_llm_cost_per_eval: float = 0.002,
        estimated_llm_latency_seconds: float = 0.8,
    ):
        self.judge = judge
        self.estimated_llm_cost_per_eval = float(estimated_llm_cost_per_eval)
        self.estimated_llm_latency_seconds = float(estimated_llm_latency_seconds)

    def _evaluate_chunk(
        self,
        chunk_items: List[Any],
        extractor: Callable[[Any], Any],
        step: int,
        predict_kwargs: Dict[str, Any],
    ) -> List[EvaluationReport]:
        states = [extractor(item) for item in chunk_items]
        if step == 1 and len(states) == 1:
            return [self.judge.evaluate(states[0], **predict_kwargs)]
        return self.judge.evaluate_batch(states, **predict_kwargs)

    def evaluate_stream(
        self,
        items: Iterable[Union[str, Dict[str, Any], List[Any]]],
        state_extractor: Optional[Callable[[Any], Union[str, Dict[str, Any]]]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        batch_size: int = 32,
        output_path: Optional[Union[str, Path]] = None,
        total_hint: Optional[int] = None,
        **predict_kwargs: Any,
    ) -> DetailedBatchEvaluationReport:
        """Evaluate any iterable of items in O(batch_size) input chunks with true wall-clock timing."""
        extractor = state_extractor or _default_state_adapter
        step = max(1, int(batch_size))

        if total_hint is None and isinstance(items, Sized):
            total_hint = len(items)

        reports: List[EvaluationReport] = []
        latencies: List[float] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0
        processed = 0

        out_handle = None
        out_target: Optional[Path] = Path(output_path).expanduser() if output_path else None

        t0 = time.perf_counter()
        chunk: List[Any] = []

        def _flush_chunk(buf: List[Any]) -> None:
            nonlocal total_input_tokens, total_output_tokens, total_cost_usd, processed, out_handle
            if not buf:
                return
            chunk_reports = self._evaluate_chunk(buf, extractor, step, predict_kwargs)
            if out_target is not None and out_handle is None:
                out_target.parent.mkdir(parents=True, exist_ok=True)
                out_handle = open(out_target, "w", encoding="utf-8")
            for report in chunk_reports:
                reports.append(report)
                latencies.append(float(report.latency_ms))
                total_input_tokens += int(report.input_tokens)
                total_output_tokens += int(report.output_tokens)
                total_cost_usd += float(report.cost_usd)
                processed += 1
                if out_handle is not None:
                    out_handle.write(json.dumps(report.to_dict(), ensure_ascii=False) + "\n")
                if progress_callback:
                    progress_callback(processed, total_hint if total_hint is not None else processed)

        try:
            for item in items:
                chunk.append(item)
                if len(chunk) >= step:
                    _flush_chunk(chunk)
                    chunk = []
            if chunk:
                _flush_chunk(chunk)
            if out_target is not None and out_handle is None:
                out_target.parent.mkdir(parents=True, exist_ok=True)
                out_target.write_text("", encoding="utf-8")
        finally:
            if out_handle is not None:
                out_handle.close()

        wall_clock_ms = (time.perf_counter() - t0) * 1000.0
        sum_item_lat_ms = float(sum(latencies))
        total_items = len(reports)
        avg_lat_ms = sum_item_lat_ms / max(1, total_items)
        p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

        time_saved_s = (total_items * self.estimated_llm_latency_seconds) - (wall_clock_ms / 1000.0)
        baseline_cost_usd = total_items * self.estimated_llm_cost_per_eval
        cost_saved_usd = max(0.0, baseline_cost_usd - total_cost_usd)

        return DetailedBatchEvaluationReport(
            reports=reports,
            total_latency_ms=round(wall_clock_ms, 2),
            average_latency_ms=round(avg_lat_ms, 2),
            p50_latency_ms=round(p50, 2),
            p95_latency_ms=round(p95, 2),
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_cost_usd=round(total_cost_usd, 6),
            estimated_llm_cost_saved_usd=round(cost_saved_usd, 6),
            estimated_time_saved_seconds=round(max(0.0, time_saved_s), 2),
            wall_clock_ms=round(wall_clock_ms, 2),
            sum_item_latency_ms=round(sum_item_lat_ms, 2),
        )

    def evaluate_items(
        self,
        items: List[Union[str, Dict[str, Any], List[Any]]],
        state_extractor: Optional[Callable[[Any], Union[str, Dict[str, Any]]]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        batch_size: int = 32,
        **predict_kwargs: Any,
    ) -> DetailedBatchEvaluationReport:
        """Evaluate a list of items and generate an aggregated BatchEvaluationReport."""
        return self.evaluate_stream(
            items,
            state_extractor=state_extractor,
            progress_callback=progress_callback,
            batch_size=batch_size,
            total_hint=len(items),
            **predict_kwargs,
        )

    def iter_evaluate_jsonl(
        self,
        file_path: Union[str, Path],
        state_extractor: Optional[Callable[[Dict[str, Any]], Any]] = None,
        batch_size: int = 32,
        **predict_kwargs: Any,
    ) -> Iterator[EvaluationReport]:
        """Yield EvaluationReports lazily from a JSONL file using O(batch_size) RAM."""
        extractor = state_extractor or _default_state_adapter
        step = max(1, int(batch_size))
        chunk: List[Dict[str, Any]] = []
        for record in iter_jsonl(file_path):
            chunk.append(record)
            if len(chunk) >= step:
                yield from self._evaluate_chunk(chunk, extractor, step, predict_kwargs)
                chunk = []
        if chunk:
            yield from self._evaluate_chunk(chunk, extractor, step, predict_kwargs)

    def evaluate_jsonl(
        self,
        file_path: Union[str, Path],
        state_extractor: Optional[Callable[[Dict[str, Any]], Any]] = None,
        output_path: Optional[Union[str, Path]] = None,
        batch_size: int = 32,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        **predict_kwargs: Any,
    ) -> DetailedBatchEvaluationReport:
        """Stream and evaluate a JSONL file line-by-line without loading the entire file into RAM.

        Args:
            file_path: Path to input JSONL file.
            state_extractor: Optional callable to extract/adapt state from JSON record.
            output_path: Optional path to stream evaluated results as JSONL.
            batch_size: Number of lines buffered per inference batch (default: 32).
            progress_callback: Optional callback receiving `(processed_count, processed_count)`.
        """
        return self.evaluate_stream(
            iter_jsonl(file_path),
            state_extractor=state_extractor,
            progress_callback=progress_callback,
            batch_size=batch_size,
            output_path=output_path,
            **predict_kwargs,
        )

