"""
Async evaluation runner with configurable concurrency and retry logic.

The runner orchestrates the full evaluation pipeline:
1. Load benchmark samples.
2. Generate model responses (async, rate-limited).
3. Score responses using configured metrics.
4. Accumulate results and pass to the reporter.

Designed for extensibility — swap in any BaseModel or BaseBenchmark.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm.asyncio import tqdm as atqdm

from src.benchmarks.base import BaseBenchmark, BenchmarkResult, BenchmarkSample
from src.metrics.latency import LatencyProfiler
from src.models.base import BaseModel, ModelResponse
from src.utils.rate_limiter import TokenBucketRateLimiter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """
    Configuration for a single evaluation run.

    Attributes:
        concurrency: Maximum concurrent API calls.
        batch_size: Samples processed per batch iteration.
        max_retries: Per-sample retry attempts on generation failure.
        timeout: Per-sample generation timeout in seconds.
        cache_dir: Directory for caching model responses (None = no cache).
        requests_per_minute: Rate limit for API requests.
        tokens_per_minute: Rate limit for token consumption.
        show_progress: Show tqdm progress bar.
        dry_run: If True, skip actual model calls (for testing the pipeline).
    """

    concurrency: int = 5
    batch_size: int = 10
    max_retries: int = 3
    timeout: float = 60.0
    cache_dir: Path | None = None
    requests_per_minute: float = 60.0
    tokens_per_minute: float = 90_000.0
    show_progress: bool = True
    dry_run: bool = False


@dataclass
class EvalJob:
    """
    A single (model, benchmark) evaluation job.

    Attributes:
        model: Model instance to evaluate.
        benchmark: Benchmark to evaluate against.
        config: Run configuration.
        name: Optional human-readable job name.
    """

    model: BaseModel
    benchmark: BaseBenchmark
    config: RunConfig = field(default_factory=RunConfig)
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"{self.model.config.model_id}@{self.benchmark.name}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class EvaluationRunner:
    """
    Async evaluation runner with rate limiting, caching, and retry logic.

    Executes one or more :class:`EvalJob` objects concurrently and returns
    a list of :class:`BenchmarkResult` objects suitable for the reporter.

    Example::

        runner = EvaluationRunner()
        results = await runner.run([
            EvalJob(model=gpt4, benchmark=mmlu),
            EvalJob(model=llama3, benchmark=mmlu),
        ])
        reporter.generate(results, output_dir="results/")
    """

    def __init__(self) -> None:
        self._profiler = LatencyProfiler()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, jobs: list[EvalJob]) -> list[BenchmarkResult]:
        """
        Execute a list of evaluation jobs, potentially concurrently.

        Jobs for different models run concurrently; within a job, samples
        are processed in async batches with rate limiting.

        Args:
            jobs: List of :class:`EvalJob` objects to execute.

        Returns:
            List of :class:`BenchmarkResult`, one per job.
        """
        logger.info("Starting %d evaluation job(s).", len(jobs))
        start = time.perf_counter()

        results = await asyncio.gather(*(self._run_job(job) for job in jobs))

        elapsed = time.perf_counter() - start
        logger.info("All jobs completed in %.1fs.", elapsed)
        return list(results)

    async def run_single(self, job: EvalJob) -> BenchmarkResult:
        """
        Run a single evaluation job.

        Args:
            job: The :class:`EvalJob` to execute.

        Returns:
            :class:`BenchmarkResult` for this job.
        """
        return await self._run_job(job)

    @property
    def profiler(self) -> LatencyProfiler:
        """Access the latency profiler for post-run analysis."""
        return self._profiler

    # ------------------------------------------------------------------
    # Job execution
    # ------------------------------------------------------------------

    async def _run_job(self, job: EvalJob) -> BenchmarkResult:
        """
        Execute a single (model, benchmark) evaluation job.

        Args:
            job: The evaluation job.

        Returns:
            Aggregated :class:`BenchmarkResult`.
        """
        logger.info("[%s] Loading benchmark samples…", job.name)
        samples = job.benchmark.get_samples()
        logger.info("[%s] %d samples loaded.", job.name, len(samples))

        if job.config.dry_run:
            logger.warning("[%s] Dry run — skipping model calls.", job.name)
            return job.benchmark.aggregate([], model_id=job.model.config.model_id)

        # Build rate limiter
        limiter = TokenBucketRateLimiter(
            rate=job.config.requests_per_minute / 60.0,  # requests/sec
            capacity=job.config.requests_per_minute,
        )

        # Semaphore for max concurrency
        semaphore = asyncio.Semaphore(job.config.concurrency)

        per_sample_scores: list[dict[str, Any]] = []

        # Process in batches with progress bar
        iterator = range(0, len(samples), job.config.batch_size)
        if job.config.show_progress:
            iterator = atqdm(
                iterator,
                desc=job.name,
                total=len(samples) // job.config.batch_size + 1,
            )

        for batch_start in iterator:
            batch = samples[batch_start : batch_start + job.config.batch_size]
            batch_tasks = [
                self._eval_sample(
                    sample=s,
                    model=job.model,
                    benchmark=job.benchmark,
                    semaphore=semaphore,
                    limiter=limiter,
                    config=job.config,
                )
                for s in batch
            ]
            batch_results = await asyncio.gather(*batch_tasks)
            per_sample_scores.extend(batch_results)

        return job.benchmark.aggregate(
            per_sample_scores,
            model_id=job.model.config.model_id,
        )

    async def _eval_sample(
        self,
        sample: BenchmarkSample,
        model: BaseModel,
        benchmark: BaseBenchmark,
        semaphore: asyncio.Semaphore,
        limiter: TokenBucketRateLimiter,
        config: RunConfig,
    ) -> dict[str, Any]:
        """
        Evaluate a single sample: generate → score → record latency.

        Applies the rate limiter and semaphore before each API call.
        Retries up to ``config.max_retries`` times on transient failures.

        Args:
            sample: The benchmark sample to evaluate.
            model: The model to query.
            benchmark: The benchmark providing the scoring function.
            semaphore: Concurrency semaphore.
            limiter: Token bucket rate limiter.
            config: Run configuration.

        Returns:
            Per-sample score dict from ``benchmark.score()``.
        """
        last_exc: Exception | None = None

        for attempt in range(1, config.max_retries + 2):
            try:
                await limiter.acquire()
                async with semaphore:
                    response = await asyncio.wait_for(
                        model.generate(sample.prompt),
                        timeout=config.timeout,
                    )

                # Record latency
                self._profiler.add_from_response(response, benchmark=benchmark.name)

                # Score the response
                scores = benchmark.score(response.text, sample)
                scores["sample_id"] = sample.id
                scores["latency_ms"] = response.latency_ms
                scores["tokens"] = response.total_tokens

                # Cache response if configured
                if config.cache_dir is not None:
                    self._cache_response(config.cache_dir, sample.id, response)

                return scores

            except asyncio.TimeoutError:
                logger.warning(
                    "[attempt %d/%d] Timeout on sample %s",
                    attempt, config.max_retries + 1, sample.id,
                )
                last_exc = asyncio.TimeoutError(f"Timeout after {config.timeout}s")
            except Exception as exc:
                logger.warning(
                    "[attempt %d/%d] Error on sample %s: %s",
                    attempt, config.max_retries + 1, sample.id, exc,
                )
                last_exc = exc
                if attempt <= config.max_retries:
                    await asyncio.sleep(2 ** attempt)

        logger.error("Failed to evaluate sample %s after retries: %s", sample.id, last_exc)
        return {"sample_id": sample.id, "accuracy": 0.0, "error": str(last_exc)}

    # ------------------------------------------------------------------
    # Caching
    # ------------------------------------------------------------------

    @staticmethod
    def _cache_response(cache_dir: Path, sample_id: str, response: ModelResponse) -> None:
        """
        Persist a model response to disk as JSON for cache-hit replay.

        Args:
            cache_dir: Directory to write cache files.
            sample_id: Sample identifier used as filename.
            response: The model response to cache.
        """
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{sample_id}.json"
        data = {
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "latency_ms": response.latency_ms,
            "model_id": response.model_id,
        }
        cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def _load_cached(cache_dir: Path, sample_id: str) -> ModelResponse | None:
        """
        Load a cached response if it exists.

        Args:
            cache_dir: Cache directory.
            sample_id: Sample identifier.

        Returns:
            :class:`ModelResponse` if cache hit; None otherwise.
        """
        from src.models.base import ModelResponse  # local import to avoid circular

        cache_file = cache_dir / f"{sample_id}.json"
        if not cache_file.exists():
            return None
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return ModelResponse(**data)
        except Exception:
            return None
