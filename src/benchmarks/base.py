"""
Abstract base class for all benchmark implementations.

A benchmark is a dataset + scoring logic.  Subclasses must implement:
- :meth:`load` — fetch/prepare the dataset
- :meth:`format_prompt` — convert a sample to a string prompt
- :meth:`score` — compare model output to the ground truth
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSample:
    """
    A single evaluation sample.

    Attributes:
        id: Unique sample identifier (index or hash).
        prompt: The formatted prompt string to send to the model.
        reference: Ground-truth answer (may be a string or list of strings).
        context: Optional supporting context (e.g., passage for QA).
        metadata: Arbitrary per-sample metadata (subject, difficulty, source, etc.).
    """

    id: str
    prompt: str
    reference: str | list[str]
    context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """
    Aggregated results for one model on one benchmark.

    Attributes:
        benchmark_name: Name of the benchmark (e.g., "mmlu").
        model_id: Model that produced these results.
        num_samples: Total number of evaluated samples.
        num_correct: Samples scored as correct (for classification tasks).
        accuracy: Fraction of correct answers (0.0–1.0).
        scores: Mapping of metric name → scalar value (e.g., {"rouge_l": 0.42}).
        per_sample: List of per-sample score dicts for detailed reporting.
        metadata: Extra info (subset, shot count, timestamp, etc.).
    """

    benchmark_name: str
    model_id: str
    num_samples: int
    num_correct: int = 0
    accuracy: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    per_sample: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON reporting."""
        return {
            "benchmark": self.benchmark_name,
            "model_id": self.model_id,
            "num_samples": self.num_samples,
            "num_correct": self.num_correct,
            "accuracy": round(self.accuracy, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Abstract benchmark base
# ---------------------------------------------------------------------------


class BaseBenchmark(ABC):
    """
    Abstract interface for all benchmarks.

    Each benchmark encapsulates:
    1. Dataset loading (HuggingFace ``datasets`` or local files).
    2. Prompt formatting (system instructions + few-shot examples).
    3. Scoring logic (exact match, F1, pass@k, LLM-as-judge, etc.).

    Subclasses must implement :meth:`load`, :meth:`format_prompt`,
    and :meth:`score`.
    """

    name: str = "base"  # Override in subclasses

    def __init__(
        self,
        num_samples: int = -1,
        few_shot: int = 0,
        seed: int = 42,
    ) -> None:
        """
        Args:
            num_samples: Maximum samples to evaluate (-1 = full dataset).
            few_shot: Number of in-context examples to prepend.
            seed: Random seed for reproducible sampling.
        """
        self.num_samples = num_samples
        self.few_shot = few_shot
        self.seed = seed
        self._samples: list[BenchmarkSample] | None = None

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self) -> list[BenchmarkSample]:
        """
        Load and preprocess the dataset.

        Returns:
            List of :class:`BenchmarkSample` objects ready for evaluation.
        """
        ...

    @abstractmethod
    def format_prompt(self, sample: BenchmarkSample) -> str:
        """
        Convert a sample into a model-ready prompt string.

        Should include any task description, few-shot examples,
        and the sample's question / context.

        Args:
            sample: A :class:`BenchmarkSample` from :meth:`load`.

        Returns:
            Formatted prompt string.
        """
        ...

    @abstractmethod
    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        """
        Score a single model prediction against the ground truth.

        Args:
            prediction: Raw model output string.
            sample: The corresponding :class:`BenchmarkSample`.

        Returns:
            Dict mapping metric name → float score (e.g., {"accuracy": 1.0}).
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def get_samples(self) -> list[BenchmarkSample]:
        """
        Return samples, loading once and caching for repeated use.

        Returns:
            Cached list of :class:`BenchmarkSample`.
        """
        if self._samples is None:
            self._samples = self.load()
            if self.num_samples > 0:
                import random
                rng = random.Random(self.seed)
                self._samples = rng.sample(
                    self._samples,
                    min(self.num_samples, len(self._samples)),
                )
        return self._samples

    def aggregate(
        self,
        per_sample_scores: list[dict[str, float]],
        model_id: str = "unknown",
    ) -> BenchmarkResult:
        """
        Aggregate per-sample score dicts into a :class:`BenchmarkResult`.

        Computes mean for all numeric keys and counts ``accuracy == 1.0``
        samples as correct.

        Args:
            per_sample_scores: List of dicts, one per sample.
            model_id: ID of the model that produced these scores.

        Returns:
            Aggregated :class:`BenchmarkResult`.
        """
        if not per_sample_scores:
            return BenchmarkResult(
                benchmark_name=self.name,
                model_id=model_id,
                num_samples=0,
            )

        aggregate_scores: dict[str, float] = {}
        all_keys = set(k for d in per_sample_scores for k in d)

        for key in all_keys:
            vals = [d[key] for d in per_sample_scores if key in d and isinstance(d[key], (int, float))]
            if vals:
                aggregate_scores[key] = sum(vals) / len(vals)

        num_correct = sum(
            1 for d in per_sample_scores if d.get("accuracy", 0.0) == 1.0
        )

        return BenchmarkResult(
            benchmark_name=self.name,
            model_id=model_id,
            num_samples=len(per_sample_scores),
            num_correct=num_correct,
            accuracy=aggregate_scores.get("accuracy", 0.0),
            scores=aggregate_scores,
            per_sample=per_sample_scores,  # type: ignore[arg-type]
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"num_samples={self.num_samples}, "
            f"few_shot={self.few_shot})"
        )
