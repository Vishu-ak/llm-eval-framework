"""Standard and custom benchmark definitions for LLM evaluation."""

from src.benchmarks.base import BaseBenchmark, BenchmarkSample, BenchmarkResult
from src.benchmarks.mmlu import MMLUBenchmark
from src.benchmarks.truthfulqa import TruthfulQABenchmark
from src.benchmarks.humaneval import HumanEvalBenchmark
from src.benchmarks.custom_qa import CustomQABenchmark

BENCHMARK_REGISTRY: dict[str, type[BaseBenchmark]] = {
    "mmlu": MMLUBenchmark,
    "truthfulqa": TruthfulQABenchmark,
    "humaneval": HumanEvalBenchmark,
    "custom_qa": CustomQABenchmark,
}


def create_benchmark(name: str, **kwargs) -> BaseBenchmark:
    """
    Instantiate a benchmark by registered name.

    Args:
        name: Benchmark name key (e.g., "mmlu", "truthfulqa").
        **kwargs: Forwarded to the benchmark constructor.

    Returns:
        An instantiated :class:`BaseBenchmark` subclass.

    Raises:
        ValueError: If *name* is not in the registry.
    """
    if name not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unknown benchmark '{name}'. "
            f"Available: {list(BENCHMARK_REGISTRY.keys())}"
        )
    return BENCHMARK_REGISTRY[name](**kwargs)


__all__ = [
    "BaseBenchmark",
    "BenchmarkSample",
    "BenchmarkResult",
    "MMLUBenchmark",
    "TruthfulQABenchmark",
    "HumanEvalBenchmark",
    "CustomQABenchmark",
    "BENCHMARK_REGISTRY",
    "create_benchmark",
]

