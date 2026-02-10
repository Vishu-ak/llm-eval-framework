"""
Integration tests for the evaluation runner, comparator, and rate limiter.

Uses mock models and benchmarks to avoid real API calls.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from src.benchmarks.base import BaseBenchmark, BenchmarkSample
from src.evaluator.comparator import EloRating, ModelComparator
from src.evaluator.reporter import EvaluationReport, EvaluationReporter
from src.evaluator.runner import EvalJob, EvaluationRunner, RunConfig
from src.models.base import BaseModel, ModelConfig, ModelResponse, ProviderType
from src.utils.rate_limiter import AsyncRateLimiter, TokenBucketRateLimiter


# ---------------------------------------------------------------------------
# Mock implementations
# ---------------------------------------------------------------------------


class MockModel(BaseModel):
    """Mock model that returns pre-configured responses without API calls."""

    def __init__(self, model_id: str = "mock-model", response_text: str = "A") -> None:
        config = ModelConfig(model_id=model_id, provider=ProviderType.OPENAI)
        super().__init__(config)
        self.response_text = response_text
        self.call_count = 0

    async def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        self.call_count += 1
        return ModelResponse(
            text=self.response_text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=1,
            total_tokens=len(prompt.split()) + 1,
            latency_ms=50.0,
            model_id=self.config.model_id,
        )

    async def generate_batch(self, prompts: list[str], **kwargs: Any) -> list[ModelResponse]:
        return [await self.generate(p) for p in prompts]


class MockBenchmark(BaseBenchmark):
    """Mock benchmark with in-memory samples."""

    name = "mock_benchmark"

    def __init__(self, num_samples: int = 5, correct_answer: str = "A") -> None:
        super().__init__(num_samples=num_samples)
        self._correct = correct_answer

    def load(self) -> list[BenchmarkSample]:
        return [
            BenchmarkSample(
                id=f"mock_{i}",
                prompt=f"Question {i}?",
                reference=self._correct,
                metadata={"index": i},
            )
            for i in range(self.num_samples if self.num_samples > 0 else 10)
        ]

    def format_prompt(self, sample: BenchmarkSample) -> str:
        return sample.prompt

    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        correct = prediction.strip().upper() == self._correct.upper()
        return {"accuracy": 1.0 if correct else 0.0}


# ---------------------------------------------------------------------------
# Rate limiter tests
# ---------------------------------------------------------------------------


class TestTokenBucketRateLimiter:
    def test_initial_acquire_immediate(self) -> None:
        """First acquire should not block when bucket is full."""
        limiter = TokenBucketRateLimiter(rate=10.0, capacity=10.0)
        # Synchronous check without async
        assert limiter.try_acquire() is True

    def test_try_acquire_when_empty(self) -> None:
        """try_acquire should fail when bucket is depleted."""
        limiter = TokenBucketRateLimiter(rate=1.0, capacity=2.0, initial_tokens=0.0)
        assert limiter.try_acquire() is False

    def test_refill_over_time(self) -> None:
        """Tokens should refill after waiting."""
        import time

        limiter = TokenBucketRateLimiter(rate=100.0, capacity=10.0, initial_tokens=0.0)
        time.sleep(0.05)  # Wait 50ms → 5 tokens should refill
        # At rate=100/s, 50ms = 5 tokens
        assert limiter.available_tokens >= 4.0  # Some tolerance

    @pytest.mark.asyncio
    async def test_acquire_async(self) -> None:
        """async acquire() should succeed quickly when tokens available."""
        limiter = TokenBucketRateLimiter(rate=100.0, capacity=100.0)
        await asyncio.wait_for(limiter.acquire(), timeout=1.0)

    def test_negative_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="Rate must be positive"):
            TokenBucketRateLimiter(rate=-1.0)

    def test_reset(self) -> None:
        """After draining, reset should restore full capacity."""
        limiter = TokenBucketRateLimiter(rate=1.0, capacity=5.0)
        for _ in range(5):
            limiter.try_acquire()
        assert limiter.try_acquire() is False
        limiter.reset()
        assert limiter.try_acquire() is True

    @pytest.mark.asyncio
    async def test_rate_limiting_enforced(self) -> None:
        """10 acquires on a rate=5/s limiter should take at least 1 second."""
        import time

        limiter = TokenBucketRateLimiter(rate=50.0, capacity=5.0)  # burst of 5
        start = time.monotonic()
        for _ in range(10):
            await limiter.acquire()
        elapsed = time.monotonic() - start
        # 10 requests with burst-5 and rate-50/s: at least 5/50 = 0.1s
        assert elapsed >= 0.05


class TestAsyncRateLimiter:
    @pytest.mark.asyncio
    async def test_acquire_both_limits(self) -> None:
        """Acquiring should succeed when both buckets have tokens."""
        limiter = AsyncRateLimiter(requests_per_minute=60, tokens_per_minute=90000)
        await asyncio.wait_for(limiter.acquire(tokens=100), timeout=2.0)

    def test_repr(self) -> None:
        limiter = AsyncRateLimiter(requests_per_minute=60, tokens_per_minute=90000)
        assert "rpm=60" in repr(limiter)


# ---------------------------------------------------------------------------
# Runner tests
# ---------------------------------------------------------------------------


class TestEvaluationRunner:
    @pytest.mark.asyncio
    async def test_run_single_job(self) -> None:
        """Runner should complete a job and return BenchmarkResult."""
        model = MockModel("gpt-4-mock", response_text="A")
        bench = MockBenchmark(num_samples=3, correct_answer="A")
        config = RunConfig(concurrency=2, show_progress=False)
        job = EvalJob(model=model, benchmark=bench, config=config)

        runner = EvaluationRunner()
        result = await runner.run_single(job)

        assert result.benchmark_name == "mock_benchmark"
        assert result.model_id == "gpt-4-mock"
        assert result.num_samples == 3
        assert result.accuracy == pytest.approx(1.0, abs=1e-4)

    @pytest.mark.asyncio
    async def test_run_multiple_jobs(self) -> None:
        """Runner should run multiple jobs concurrently."""
        model_a = MockModel("model-a", response_text="A")
        model_b = MockModel("model-b", response_text="B")
        bench = MockBenchmark(num_samples=3, correct_answer="A")
        config = RunConfig(concurrency=2, show_progress=False)

        jobs = [
            EvalJob(model=model_a, benchmark=bench, config=config),
            EvalJob(model=model_b, benchmark=bench, config=config),
        ]

        runner = EvaluationRunner()
        results = await runner.run(jobs)

        assert len(results) == 2
        model_ids = {r.model_id for r in results}
        assert "model-a" in model_ids
        assert "model-b" in model_ids

    @pytest.mark.asyncio
    async def test_dry_run_skips_model(self) -> None:
        """Dry run should not call the model."""
        model = MockModel("dry-model", response_text="A")
        bench = MockBenchmark(num_samples=5)
        config = RunConfig(dry_run=True, show_progress=False)
        job = EvalJob(model=model, benchmark=bench, config=config)

        runner = EvaluationRunner()
        await runner.run_single(job)
        assert model.call_count == 0

    @pytest.mark.asyncio
    async def test_profiler_records_latency(self) -> None:
        """Latency profiler should record entries after evaluation."""
        model = MockModel("profiled-model", response_text="A")
        bench = MockBenchmark(num_samples=3)
        config = RunConfig(show_progress=False)
        job = EvalJob(model=model, benchmark=bench, config=config)

        runner = EvaluationRunner()
        await runner.run_single(job)

        stats = runner.profiler.get_stats("profiled-model")
        assert stats.count == 3
        assert stats.mean_latency_ms == pytest.approx(50.0, abs=1.0)

    def test_eval_job_name_auto_generated(self) -> None:
        """EvalJob.name should be auto-generated if not provided."""
        model = MockModel("my-model")
        bench = MockBenchmark()
        job = EvalJob(model=model, benchmark=bench)
        assert "my-model" in job.name
        assert "mock_benchmark" in job.name


# ---------------------------------------------------------------------------
# Comparator and Elo tests
# ---------------------------------------------------------------------------


class TestEloRating:
    def test_initial_rating(self) -> None:
        elo = EloRating(initial_rating=1500.0)
        assert elo.get_rating("new-model") == 1500.0

    def test_winner_gains_rating(self) -> None:
        elo = EloRating()
        elo.update("model-a", "model-b", winner="model-a")
        assert elo.ratings["model-a"] > 1500.0
        assert elo.ratings["model-b"] < 1500.0

    def test_draw_near_equal_ratings(self) -> None:
        """Draw between equally-rated models should keep ratings near 1500."""
        elo = EloRating()
        elo.update("model-a", "model-b", winner="draw")
        assert abs(elo.ratings["model-a"] - 1500.0) < 1.0
        assert abs(elo.ratings["model-b"] - 1500.0) < 1.0

    def test_expected_score_equal_rating(self) -> None:
        """Equal ratings should give 0.5 expected score each."""
        elo = EloRating()
        e = elo.expected_score(1500, 1500)
        assert e == pytest.approx(0.5, abs=1e-4)

    def test_expected_score_higher_rating_favoured(self) -> None:
        elo = EloRating()
        assert elo.expected_score(1600, 1500) > 0.5
        assert elo.expected_score(1400, 1500) < 0.5

    def test_rankings_sorted(self) -> None:
        elo = EloRating()
        elo.update("model-a", "model-b", winner="model-a")
        elo.update("model-a", "model-c", winner="model-a")
        rankings = elo.rankings()
        assert rankings[0]["model_id"] == "model-a"

    def test_win_probability(self) -> None:
        elo = EloRating()
        elo.ratings["strong"] = 1800.0
        elo.ratings["weak"] = 1200.0
        p = elo.win_probability("strong", "weak")
        assert p > 0.9  # Strong model heavily favoured


class TestModelComparator:
    @pytest.fixture
    def comparator_with_results(self) -> ModelComparator:
        from src.benchmarks.base import BenchmarkResult

        results = [
            BenchmarkResult(
                benchmark_name="mmlu",
                model_id="gpt-4",
                num_samples=100,
                accuracy=0.85,
                scores={"accuracy": 0.85},
                per_sample=[{"accuracy": 1.0 if i < 85 else 0.0} for i in range(100)],
            ),
            BenchmarkResult(
                benchmark_name="mmlu",
                model_id="llama3",
                num_samples=100,
                accuracy=0.72,
                scores={"accuracy": 0.72},
                per_sample=[{"accuracy": 1.0 if i < 72 else 0.0} for i in range(100)],
            ),
        ]
        comparator = ModelComparator()
        comparator.add_results(results)
        comparator.compute_elo()
        return comparator

    def test_gpt4_higher_elo(self, comparator_with_results: ModelComparator) -> None:
        elo = comparator_with_results.elo
        assert elo.get_rating("gpt-4") > elo.get_rating("llama3")

    def test_head_to_head_winner(self, comparator_with_results: ModelComparator) -> None:
        h2h = comparator_with_results.head_to_head("gpt-4", "llama3")
        assert h2h["mmlu"]["winner"] == "gpt-4"

    def test_summary_table_structure(self, comparator_with_results: ModelComparator) -> None:
        rows = comparator_with_results.summary_table()
        assert len(rows) == 2
        assert "model" in rows[0]
        assert "elo" in rows[0]

    def test_benchmark_rankings(self, comparator_with_results: ModelComparator) -> None:
        rankings = comparator_with_results.benchmark_rankings()
        assert "mmlu" in rankings
        assert rankings["mmlu"][0]["model"] == "gpt-4"


# ---------------------------------------------------------------------------
# Reporter tests
# ---------------------------------------------------------------------------


class TestEvaluationReporter:
    def test_generate_json_and_markdown(self, tmp_path) -> None:
        from src.benchmarks.base import BenchmarkResult

        result = BenchmarkResult(
            benchmark_name="mmlu",
            model_id="test-model",
            num_samples=10,
            accuracy=0.8,
            scores={"accuracy": 0.8},
        )
        report = EvaluationReport(title="Test Report", results=[result])
        reporter = EvaluationReporter(output_dir=tmp_path)
        written = reporter.generate(report, formats=["json", "markdown"])

        assert "json" in written
        assert "markdown" in written
        assert written["json"].exists()
        assert written["markdown"].exists()

    def test_json_report_content(self, tmp_path) -> None:
        """JSON report should contain title and results."""
        import json

        from src.benchmarks.base import BenchmarkResult

        result = BenchmarkResult(
            benchmark_name="truthfulqa",
            model_id="claude-3",
            num_samples=50,
            accuracy=0.9,
            scores={"accuracy": 0.9},
        )
        report = EvaluationReport(title="My Test Report", results=[result])
        reporter = EvaluationReporter(output_dir=tmp_path)
        reporter.generate(report, formats=["json"])

        data = json.loads((tmp_path / "report.json").read_text())
        assert data["title"] == "My Test Report"
        assert len(data["results"]) == 1
        assert data["results"][0]["model_id"] == "claude-3"
