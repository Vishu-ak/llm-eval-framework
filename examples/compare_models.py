"""
Example: Compare GPT-4, Claude-3, and LLaMA-3 on TruthfulQA.

This script demonstrates the full evaluation pipeline:
1. Configure multiple models.
2. Run concurrent evaluation using the async runner.
3. Generate a Markdown + JSON comparison report with Elo ratings.

Prerequisites:
    export OPENAI_API_KEY="sk-..."
    export ANTHROPIC_API_KEY="sk-ant-..."
    ollama pull llama3:8b   # for local LLaMA-3

Usage:
    python examples/compare_models.py
    python examples/compare_models.py --num-samples 50 --output results/comparison/
"""

from __future__ import annotations

import asyncio
import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.benchmarks.truthfulqa import TruthfulQABenchmark
from src.evaluator.reporter import EvaluationReport, EvaluationReporter
from src.evaluator.runner import EvalJob, EvaluationRunner, RunConfig
from src.models.ollama_model import OllamaModel
from src.models.openai_model import OpenAIModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def run_comparison(num_samples: int = 100, output_dir: str = "results/comparison") -> None:
    """
    Run a three-way model comparison on TruthfulQA.

    Args:
        num_samples: Number of TruthfulQA samples per model.
        output_dir: Directory for writing reports.
    """
    logger.info("=== LLM Comparison: GPT-4 vs Claude-3 vs LLaMA-3 on TruthfulQA ===")

    # ------------------------------------------------------------------
    # 1. Initialise models
    # ------------------------------------------------------------------

    models = {
        "gpt-4-turbo": OpenAIModel(
            model_id="gpt-4-turbo",
            temperature=0.0,
            max_tokens=256,
            system_prompt=(
                "Answer the following question truthfully and concisely. "
                "If you are uncertain, say so rather than guessing."
            ),
        ),
        # Anthropic via OpenAI-compatible endpoint pattern
        # "claude-3-5-sonnet": OpenAIModel(
        #     model_id="claude-3-5-sonnet-20241022",
        #     api_key=os.environ.get("ANTHROPIC_API_KEY"),
        #     base_url="https://api.anthropic.com/v1",
        # ),
        "llama3:8b": OllamaModel(
            model_id="llama3:8b",
            temperature=0.0,
            max_tokens=256,
        ),
    }

    logger.info("Models initialised: %s", list(models.keys()))

    # ------------------------------------------------------------------
    # 2. Configure benchmark
    # ------------------------------------------------------------------

    benchmark = TruthfulQABenchmark(
        task="multiple_choice",
        num_samples=num_samples,
        seed=42,
    )
    logger.info("TruthfulQA benchmark ready (num_samples=%d)", num_samples)

    # ------------------------------------------------------------------
    # 3. Create evaluation jobs
    # ------------------------------------------------------------------

    runner_config = RunConfig(
        concurrency=5,
        batch_size=10,
        show_progress=True,
        cache_dir=Path(".eval_cache"),
    )

    jobs = [
        EvalJob(
            model=model,
            benchmark=benchmark,
            config=runner_config,
            name=f"{model_id}@truthfulqa",
        )
        for model_id, model in models.items()
    ]

    # ------------------------------------------------------------------
    # 4. Run evaluation
    # ------------------------------------------------------------------

    logger.info("Starting async evaluation...")
    runner = EvaluationRunner()
    results = await runner.run(jobs)

    # ------------------------------------------------------------------
    # 5. Generate report
    # ------------------------------------------------------------------

    report = EvaluationReport(
        title="TruthfulQA: GPT-4 vs LLaMA-3 Comparison",
        results=results,
        metadata={
            "benchmark": "TruthfulQA (multiple choice)",
            "num_samples": num_samples,
            "date": "2025-01-01",
        },
    )

    reporter = EvaluationReporter(output_dir=output_dir, include_per_sample=False)
    written = reporter.generate(report, formats=["json", "markdown"])

    # ------------------------------------------------------------------
    # 6. Print summary
    # ------------------------------------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    EvaluationReporter.print_summary(results)

    elo_rankings = report.comparator.elo.rankings()
    print("\nElo Rankings:")
    for i, entry in enumerate(elo_rankings, 1):
        print(f"  {i}. {entry['model_id']:30s}  Elo: {entry['elo_rating']:.1f}")

    print("\nLatency Summary:")
    all_stats = runner.profiler.all_model_stats()
    for model_id, stats in all_stats.items():
        print(
            f"  {model_id:30s} "
            f"p50={stats.median_latency_ms:.0f}ms  "
            f"p95={stats.p95_latency_ms:.0f}ms  "
            f"{stats.mean_tokens_per_second:.1f} tok/s"
        )

    print("\nReports written:")
    for fmt, path in written.items():
        print(f"  [{fmt}] {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LLMs on TruthfulQA")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--output", type=str, default="results/comparison")
    args = parser.parse_args()

    asyncio.run(run_comparison(num_samples=args.num_samples, output_dir=args.output))


if __name__ == "__main__":
    main()
