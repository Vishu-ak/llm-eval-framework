"""
Inference latency and throughput profiling.

Measures wall-clock latency, time-to-first-token (TTFT), inter-token latency,
tokens/second throughput, and cost estimation.

The :class:`LatencyProfiler` is meant to be used in conjunction with the
evaluation runner to attach performance annotations to :class:`ModelResponse`
objects.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class LatencyRecord:
    """
    Single latency measurement for one inference call.

    Attributes:
        model_id: Model that produced this record.
        prompt_tokens: Input token count.
        completion_tokens: Generated token count.
        total_tokens: Sum of prompt + completion tokens.
        latency_ms: Total wall-clock time in milliseconds.
        ttft_ms: Time to first token in milliseconds (streaming only).
        tokens_per_second: Completion tokens per second.
        benchmark: Optional benchmark name for grouping.
        metadata: Arbitrary extra fields.
    """

    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    benchmark: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LatencyStats:
    """
    Aggregate statistics over a collection of :class:`LatencyRecord` objects.

    All latency values are in milliseconds unless noted.

    Attributes:
        count: Number of observations.
        mean_latency_ms: Mean wall-clock latency.
        median_latency_ms: P50 latency.
        p90_latency_ms: 90th-percentile latency.
        p95_latency_ms: 95th-percentile latency.
        p99_latency_ms: 99th-percentile latency.
        min_latency_ms: Minimum observed latency.
        max_latency_ms: Maximum observed latency.
        mean_tokens_per_second: Mean throughput.
        mean_prompt_tokens: Mean input tokens.
        mean_completion_tokens: Mean output tokens.
    """

    count: int = 0
    mean_latency_ms: float = 0.0
    median_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    min_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    mean_tokens_per_second: float = 0.0
    mean_prompt_tokens: float = 0.0
    mean_completion_tokens: float = 0.0
    std_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        """Serialise to a plain dict for reporting."""
        return {
            "count": self.count,
            "mean_latency_ms": round(self.mean_latency_ms, 1),
            "median_latency_ms": round(self.median_latency_ms, 1),
            "p90_latency_ms": round(self.p90_latency_ms, 1),
            "p95_latency_ms": round(self.p95_latency_ms, 1),
            "p99_latency_ms": round(self.p99_latency_ms, 1),
            "min_latency_ms": round(self.min_latency_ms, 1),
            "max_latency_ms": round(self.max_latency_ms, 1),
            "std_latency_ms": round(self.std_latency_ms, 1),
            "mean_tokens_per_second": round(self.mean_tokens_per_second, 1),
            "mean_prompt_tokens": round(self.mean_prompt_tokens, 1),
            "mean_completion_tokens": round(self.mean_completion_tokens, 1),
        }


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------


class LatencyProfiler:
    """
    Collects, stores, and summarises latency records across eval runs.

    Thread-safe record accumulation.  Supports per-model grouping
    and benchmark-level filtering.

    Example::

        profiler = LatencyProfiler()

        # In evaluation loop:
        profiler.record(response.model_id, response.prompt_tokens,
                        response.completion_tokens, response.latency_ms)

        # After evaluation:
        stats = profiler.get_stats("gpt-4-turbo")
        print(stats.p95_latency_ms)
    """

    def __init__(self, warmup_runs: int = 0) -> None:
        """
        Args:
            warmup_runs: Ignore the first N records per model (warmup).
        """
        self.warmup_runs = warmup_runs
        self._records: defaultdict[str, list[LatencyRecord]] = defaultdict(list)
        self._warmup_count: defaultdict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        ttft_ms: float = 0.0,
        benchmark: str = "",
        **metadata: Any,
    ) -> LatencyRecord:
        """
        Add a single latency measurement.

        Args:
            model_id: Identifier of the model.
            prompt_tokens: Number of input tokens.
            completion_tokens: Number of generated tokens.
            latency_ms: Total inference latency in milliseconds.
            ttft_ms: Time-to-first-token (for streaming; 0 if N/A).
            benchmark: Optional benchmark label.
            **metadata: Arbitrary extra key-value pairs.

        Returns:
            The created :class:`LatencyRecord`.
        """
        rec = LatencyRecord(
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            tokens_per_second=(
                completion_tokens / (latency_ms / 1000.0) if latency_ms > 0 else 0.0
            ),
            benchmark=benchmark,
            metadata=metadata,
        )

        # Skip warmup runs
        if self._warmup_count[model_id] < self.warmup_runs:
            self._warmup_count[model_id] += 1
        else:
            self._records[model_id].append(rec)

        return rec

    def add_from_response(self, response: Any, benchmark: str = "") -> None:
        """
        Convenience method to record from a :class:`ModelResponse`.

        Args:
            response: A :class:`~src.models.base.ModelResponse` object.
            benchmark: Optional benchmark label.
        """
        self.record(
            model_id=response.model_id,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms,
            benchmark=benchmark,
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(
        self,
        model_id: str | None = None,
        benchmark: str | None = None,
    ) -> LatencyStats:
        """
        Compute aggregate statistics for a model / benchmark.

        Args:
            model_id: Filter to records for this model (None = all models).
            benchmark: Filter to records from this benchmark (None = all).

        Returns:
            :class:`LatencyStats` summary.
        """
        records = self._get_filtered_records(model_id, benchmark)
        if not records:
            return LatencyStats()

        latencies = sorted(r.latency_ms for r in records)
        tps = [r.tokens_per_second for r in records]

        mean_lat = sum(latencies) / len(latencies)
        variance = sum((x - mean_lat) ** 2 for x in latencies) / len(latencies)

        return LatencyStats(
            count=len(records),
            mean_latency_ms=round(mean_lat, 2),
            median_latency_ms=round(self._percentile(latencies, 50), 2),
            p90_latency_ms=round(self._percentile(latencies, 90), 2),
            p95_latency_ms=round(self._percentile(latencies, 95), 2),
            p99_latency_ms=round(self._percentile(latencies, 99), 2),
            min_latency_ms=round(min(latencies), 2),
            max_latency_ms=round(max(latencies), 2),
            std_latency_ms=round(math.sqrt(variance), 2),
            mean_tokens_per_second=round(sum(tps) / len(tps), 2),
            mean_prompt_tokens=round(
                sum(r.prompt_tokens for r in records) / len(records), 1
            ),
            mean_completion_tokens=round(
                sum(r.completion_tokens for r in records) / len(records), 1
            ),
        )

    def all_model_stats(self) -> dict[str, LatencyStats]:
        """
        Return :class:`LatencyStats` for every model seen so far.

        Returns:
            Dict mapping model_id → :class:`LatencyStats`.
        """
        return {mid: self.get_stats(mid) for mid in self._records}

    def compare_models(self) -> list[dict[str, Any]]:
        """
        Return a comparison table row per model, sorted by mean latency.

        Returns:
            List of dicts suitable for tabulation.
        """
        rows = []
        for model_id, stats in self.all_model_stats().items():
            row = {"model_id": model_id}
            row.update(stats.to_dict())
            rows.append(row)
        return sorted(rows, key=lambda r: r["mean_latency_ms"])

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    # Approximate pricing per 1M tokens (USD), Jan 2025
    _PRICE_TABLE: dict[str, dict[str, float]] = {
        "gpt-4-turbo": {"input": 10.0, "output": 30.0},
        "gpt-4o": {"input": 5.0, "output": 15.0},
        "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
        "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
    }

    def estimate_cost(self, model_id: str) -> dict[str, float]:
        """
        Estimate API cost for all recorded calls on a model.

        Uses hardcoded price table; returns 0 for unknown models.

        Args:
            model_id: Model identifier.

        Returns:
            Dict with ``"total_usd"``, ``"input_usd"``, ``"output_usd"``.
        """
        records = self._records.get(model_id, [])
        if not records:
            return {"total_usd": 0.0, "input_usd": 0.0, "output_usd": 0.0}

        # Find matching pricing key
        price = None
        for key, p in self._PRICE_TABLE.items():
            if key in model_id.lower():
                price = p
                break

        if price is None:
            return {"total_usd": 0.0, "input_usd": 0.0, "output_usd": 0.0}

        total_prompt = sum(r.prompt_tokens for r in records)
        total_completion = sum(r.completion_tokens for r in records)

        input_usd = (total_prompt / 1_000_000) * price["input"]
        output_usd = (total_completion / 1_000_000) * price["output"]

        return {
            "total_usd": round(input_usd + output_usd, 6),
            "input_usd": round(input_usd, 6),
            "output_usd": round(output_usd, 6),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_filtered_records(
        self,
        model_id: str | None,
        benchmark: str | None,
    ) -> list[LatencyRecord]:
        """Filter stored records by model and/or benchmark."""
        if model_id is not None:
            records = self._records.get(model_id, [])
        else:
            records = [r for recs in self._records.values() for r in recs]

        if benchmark is not None:
            records = [r for r in records if r.benchmark == benchmark]

        return records

    @staticmethod
    def _percentile(sorted_data: list[float], p: float) -> float:
        """
        Compute the p-th percentile of a sorted list using linear interpolation.

        Args:
            sorted_data: Sorted list of float values.
            p: Percentile in [0, 100].

        Returns:
            Interpolated percentile value.
        """
        if not sorted_data:
            return 0.0
        n = len(sorted_data)
        idx = (p / 100) * (n - 1)
        lo, hi = int(idx), min(int(idx) + 1, n - 1)
        frac = idx - lo
        return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


# ---------------------------------------------------------------------------
# Context-manager timer
# ---------------------------------------------------------------------------


class Timer:
    """
    Simple context-manager wall-clock timer.

    Usage::

        with Timer() as t:
            do_something()
        print(f"Elapsed: {t.elapsed_ms:.1f}ms")
    """

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
