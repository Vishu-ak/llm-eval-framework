"""
LLM Evaluation Framework CLI.

Commands:
    run       — Run an evaluation against one or more benchmarks.
    compare   — Compare two or more models and generate an Elo leaderboard.
    report    — Re-generate a report from a saved JSON results file.
    list      — List available benchmarks and models.
    metrics   — Compute text metrics for a prediction/reference pair.

Usage:
    llm-eval run --model gpt-4-turbo --benchmark mmlu --num-samples 100
    llm-eval compare --models gpt-4-turbo,claude-3-5-sonnet --benchmark mmlu
    llm-eval report --input results/report.json --format markdown
    llm-eval list benchmarks
    llm-eval metrics --prediction "Paris" --reference "Paris, France"
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.theme import Theme

# -------------------------------------------------------------------------
# App setup
# -------------------------------------------------------------------------

custom_theme = Theme(
    {
        "success": "bold green",
        "warning": "bold yellow",
        "error": "bold red",
        "info": "bold cyan",
        "dim": "dim white",
    }
)

app = typer.Typer(
    name="llm-eval",
    help="LLM Evaluation & Benchmarking Framework",
    rich_markup_mode="rich",
    pretty_exceptions_enable=True,
    pretty_exceptions_show_locals=False,
)
console = Console(theme=custom_theme)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# -------------------------------------------------------------------------
# Banner
# -------------------------------------------------------------------------

BANNER = """
[bold cyan]
  ██╗     ██╗     ███╗   ███╗    ███████╗██╗   ██╗ █████╗ ██╗
  ██║     ██║     ████╗ ████║    ██╔════╝██║   ██║██╔══██╗██║
  ██║     ██║     ██╔████╔██║    █████╗  ██║   ██║███████║██║
  ██║     ██║     ██║╚██╔╝██║    ██╔══╝  ╚██╗ ██╔╝██╔══██║██║
  ███████╗███████╗██║ ╚═╝ ██║    ███████╗ ╚████╔╝ ██║  ██║███████╗
  ╚══════╝╚══════╝╚═╝     ╚═╝    ╚══════╝  ╚═══╝  ╚═╝  ╚═╝╚══════╝
[/bold cyan]
[dim]LLM Evaluation & Benchmarking Framework v0.1.0[/dim]
"""


# -------------------------------------------------------------------------
# run command
# -------------------------------------------------------------------------


@app.command()
def run(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Model ID or provider:model (e.g., openai:gpt-4-turbo, ollama:llama3:8b)",
    ),
    benchmark: str = typer.Option(
        ...,
        "--benchmark",
        "-b",
        help="Benchmark name: mmlu, truthfulqa, humaneval, custom_qa",
    ),
    num_samples: int = typer.Option(
        100,
        "--num-samples",
        "-n",
        help="Number of samples to evaluate (-1 for full dataset)",
    ),
    few_shot: int = typer.Option(
        5,
        "--few-shot",
        help="Number of few-shot examples to prepend",
    ),
    concurrency: int = typer.Option(
        5,
        "--concurrency",
        "-c",
        help="Max concurrent API calls",
    ),
    output_dir: str = typer.Option(
        "results",
        "--output",
        "-o",
        help="Directory to write evaluation reports",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="OPENAI_API_KEY",
        help="API key (overrides env var)",
    ),
    config_file: Optional[str] = typer.Option(
        None,
        "--config",
        help="Path to eval_config.yaml",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate setup without making model calls",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
) -> None:
    """
    [bold]Run an evaluation[/bold] of a single model on a benchmark.

    Examples:

        [dim]# Evaluate GPT-4 on MMLU with 5-shot prompting[/dim]
        llm-eval run --model openai:gpt-4-turbo --benchmark mmlu --num-samples 100

        [dim]# Evaluate local Llama-3 on TruthfulQA[/dim]
        llm-eval run --model ollama:llama3:8b --benchmark truthfulqa

        [dim]# Dry run to validate config[/dim]
        llm-eval run --model openai:gpt-4-turbo --benchmark mmlu --dry-run
    """
    console.print(BANNER)

    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    # Parse provider:model_id
    provider, model_id = _parse_model_spec(model)

    console.print(
        Panel(
            f"[info]Model:[/info] {model_id} ({provider})\n"
            f"[info]Benchmark:[/info] {benchmark}\n"
            f"[info]Samples:[/info] {num_samples}\n"
            f"[info]Output:[/info] {output_dir}",
            title="[bold]Evaluation Run[/bold]",
            border_style="cyan",
        )
    )

    try:
        result = asyncio.run(
            _run_evaluation(
                provider=provider,
                model_id=model_id,
                benchmark_name=benchmark,
                num_samples=num_samples,
                few_shot=few_shot,
                concurrency=concurrency,
                output_dir=output_dir,
                api_key=api_key,
                dry_run=dry_run,
            )
        )
        _print_result_table([result])
        console.print(f"\n[success]Report saved to {output_dir}/[/success]")
    except Exception as exc:
        console.print(f"[error]Evaluation failed: {exc}[/error]")
        if verbose:
            raise
        raise typer.Exit(1)


# -------------------------------------------------------------------------
# compare command
# -------------------------------------------------------------------------


@app.command()
def compare(
    models: str = typer.Option(
        ...,
        "--models",
        help="Comma-separated model specs (e.g., openai:gpt-4-turbo,ollama:llama3:8b)",
    ),
    benchmark: str = typer.Option(
        ...,
        "--benchmark",
        "-b",
        help="Benchmark to use for comparison",
    ),
    num_samples: int = typer.Option(100, "--num-samples", "-n"),
    concurrency: int = typer.Option(5, "--concurrency", "-c"),
    output_dir: str = typer.Option("results", "--output", "-o"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """
    [bold]Compare multiple models[/bold] side-by-side with Elo ratings.

    Examples:

        [dim]# Compare GPT-4 vs Claude-3 vs Llama-3 on MMLU[/dim]
        llm-eval compare \\
            --models openai:gpt-4-turbo,anthropic:claude-3-5-sonnet,ollama:llama3:8b \\
            --benchmark mmlu --num-samples 100
    """
    console.print(BANNER)

    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    model_specs = [m.strip() for m in models.split(",")]
    console.print(
        Panel(
            f"[info]Models:[/info] {', '.join(model_specs)}\n"
            f"[info]Benchmark:[/info] {benchmark}\n"
            f"[info]Samples:[/info] {num_samples}",
            title="[bold]Model Comparison[/bold]",
            border_style="cyan",
        )
    )

    try:
        results = asyncio.run(
            _run_comparison(
                model_specs=model_specs,
                benchmark_name=benchmark,
                num_samples=num_samples,
                concurrency=concurrency,
                output_dir=output_dir,
            )
        )
        _print_comparison_table(results)
        console.print(f"\n[success]Report saved to {output_dir}/[/success]")
    except Exception as exc:
        console.print(f"[error]Comparison failed: {exc}[/error]")
        if verbose:
            raise
        raise typer.Exit(1)


# -------------------------------------------------------------------------
# report command
# -------------------------------------------------------------------------


@app.command()
def report(
    input_file: str = typer.Argument(..., help="Path to report.json"),
    format_: str = typer.Option(
        "markdown",
        "--format",
        "-f",
        help="Output format: markdown or json",
    ),
    output_dir: Optional[str] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory (default: same as input)",
    ),
) -> None:
    """
    [bold]Re-generate a report[/bold] from a saved JSON results file.

    Example:

        llm-eval report results/report.json --format markdown
    """
    path = Path(input_file)
    if not path.exists():
        console.print(f"[error]File not found: {path}[/error]")
        raise typer.Exit(1)

    out_dir = Path(output_dir) if output_dir else path.parent

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        console.print(
            Panel(
                f"[info]Input:[/info] {path}\n"
                f"[info]Format:[/info] {format_}\n"
                f"[info]Output:[/info] {out_dir}",
                title="Report Generation",
                border_style="cyan",
            )
        )

        # Re-hydrate results
        from src.benchmarks.base import BenchmarkResult
        from src.evaluator.reporter import EvaluationReport, EvaluationReporter

        raw_results = data.get("results", [])
        results = [
            BenchmarkResult(
                benchmark_name=r["benchmark"],
                model_id=r["model_id"],
                num_samples=r["num_samples"],
                num_correct=r.get("num_correct", 0),
                accuracy=r.get("accuracy", 0.0),
                scores=r.get("scores", {}),
                metadata=r.get("metadata", {}),
            )
            for r in raw_results
        ]

        ev_report = EvaluationReport(title=data.get("title", "Report"), results=results)
        reporter = EvaluationReporter(output_dir=out_dir)
        written = reporter.generate(ev_report, formats=[format_])

        for fmt, fpath in written.items():
            console.print(f"[success]{fmt.upper()} written to {fpath}[/success]")
    except Exception as exc:
        console.print(f"[error]Report generation failed: {exc}[/error]")
        raise typer.Exit(1)


# -------------------------------------------------------------------------
# list command
# -------------------------------------------------------------------------


@app.command(name="list")
def list_resources(
    resource: str = typer.Argument(
        "all",
        help="Resource to list: benchmarks, metrics, models, or all",
    ),
) -> None:
    """
    [bold]List[/bold] available benchmarks, metrics, and supported models.
    """
    if resource in ("all", "benchmarks"):
        table = Table(title="Available Benchmarks", header_style="bold cyan")
        table.add_column("Name", style="bold")
        table.add_column("Description")
        table.add_column("# Questions")
        table.add_column("Metric")

        benchmarks = [
            ("mmlu", "Massive Multitask Language Understanding", "14,042", "Accuracy"),
            ("truthfulqa", "Truthfulness evaluation", "817", "Accuracy / TruthfulScore"),
            ("humaneval", "Python code generation (pass@k)", "164", "pass@1"),
            ("custom_qa", "Custom JSONL dataset", "N/A", "F1 / Exact Match / ROUGE-L"),
        ]
        for row in benchmarks:
            table.add_row(*row)
        console.print(table)

    if resource in ("all", "metrics"):
        table = Table(title="Available Metrics", header_style="bold cyan")
        table.add_column("Metric", style="bold")
        table.add_column("Category")
        table.add_column("Description")

        metrics = [
            ("BLEU-1/2/3/4", "Text Quality", "N-gram precision (implemented from scratch)"),
            ("ROUGE-1/2/L", "Text Quality", "N-gram recall + LCS (from scratch)"),
            ("METEOR", "Text Quality", "Unigram F-measure with stemming"),
            ("BERTScore", "Semantic Similarity", "BERT-based embedding similarity"),
            ("Factuality Score", "Factuality", "NLI-based claim verification"),
            ("Toxicity", "Safety", "Multi-label toxic content detection"),
            ("Latency", "Performance", "p50/p90/p95/p99 + tokens/sec"),
        ]
        for row in metrics:
            table.add_row(*row)
        console.print(table)

    if resource in ("all", "models"):
        table = Table(title="Supported Model Providers", header_style="bold cyan")
        table.add_column("Provider", style="bold")
        table.add_column("Spec Format")
        table.add_column("Examples")

        providers = [
            ("OpenAI", "openai:<model>", "openai:gpt-4-turbo, openai:gpt-4o"),
            ("Anthropic", "anthropic:<model>", "anthropic:claude-3-5-sonnet-20241022"),
            ("Ollama", "ollama:<model>", "ollama:llama3:8b, ollama:mistral:7b"),
            ("HuggingFace", "huggingface:<org/model>", "huggingface:meta-llama/Meta-Llama-3-8B"),
        ]
        for row in providers:
            table.add_row(*row)
        console.print(table)


# -------------------------------------------------------------------------
# metrics command
# -------------------------------------------------------------------------


@app.command()
def metrics(
    prediction: str = typer.Option(..., "--prediction", "-p", help="Model prediction text"),
    reference: str = typer.Option(..., "--reference", "-r", help="Reference/ground truth text"),
    bertscore: bool = typer.Option(False, "--bertscore", help="Also compute BERTScore"),
) -> None:
    """
    [bold]Compute text quality metrics[/bold] for a prediction/reference pair.

    Example:

        llm-eval metrics \\
            --prediction "The Eiffel Tower is in Paris." \\
            --reference "The Eiffel Tower is located in Paris, France."
    """
    from src.metrics.text_metrics import TextMetrics

    tm = TextMetrics(use_bertscore=bertscore)
    scores = tm.compute(prediction, reference)

    table = Table(title="Text Quality Metrics", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Score", justify="right")

    for name, val in sorted(scores.to_dict().items()):
        if val > 0 or not name.startswith("bertscore"):
            table.add_row(name, f"{val:.4f}")

    console.print(table)


# -------------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------------


def _parse_model_spec(spec: str) -> tuple[str, str]:
    """
    Parse a provider:model_id spec string.

    Args:
        spec: Model spec like "openai:gpt-4-turbo" or just "gpt-4-turbo".

    Returns:
        (provider, model_id) tuple.
    """
    if ":" in spec:
        provider, model_id = spec.split(":", 1)
        return provider.lower(), model_id
    # Guess provider from model ID
    mid = spec.lower()
    if "gpt" in mid or "text-embedding" in mid:
        return "openai", spec
    if "claude" in mid:
        return "anthropic", spec
    if "llama" in mid or "mistral" in mid or "gemma" in mid:
        return "ollama", spec
    return "openai", spec


async def _run_evaluation(
    provider: str,
    model_id: str,
    benchmark_name: str,
    num_samples: int,
    few_shot: int,
    concurrency: int,
    output_dir: str,
    api_key: Optional[str],
    dry_run: bool,
) -> "BenchmarkResult":  # type: ignore[name-defined]
    """Internal async evaluation runner."""
    from src.benchmarks import create_benchmark
    from src.evaluator.reporter import EvaluationReport, EvaluationReporter
    from src.evaluator.runner import EvalJob, EvaluationRunner, RunConfig
    from src.models import create_model

    model = create_model(provider, model_id, api_key=api_key)
    benchmark = create_benchmark(benchmark_name, num_samples=num_samples, few_shot=few_shot)
    config = RunConfig(concurrency=concurrency, dry_run=dry_run)
    job = EvalJob(model=model, benchmark=benchmark, config=config)

    runner = EvaluationRunner()
    result = await runner.run_single(job)

    report = EvaluationReport(results=[result])
    reporter = EvaluationReporter(output_dir=output_dir)
    reporter.generate(report)

    return result


async def _run_comparison(
    model_specs: list[str],
    benchmark_name: str,
    num_samples: int,
    concurrency: int,
    output_dir: str,
) -> list["BenchmarkResult"]:  # type: ignore[name-defined]
    """Internal async comparison runner."""
    from src.benchmarks import create_benchmark
    from src.evaluator.reporter import EvaluationReport, EvaluationReporter
    from src.evaluator.runner import EvalJob, EvaluationRunner, RunConfig
    from src.models import create_model

    benchmark = create_benchmark(benchmark_name, num_samples=num_samples)
    config = RunConfig(concurrency=concurrency)
    jobs = [
        EvalJob(
            model=create_model(*_parse_model_spec(spec)),
            benchmark=benchmark,
            config=config,
        )
        for spec in model_specs
    ]

    runner = EvaluationRunner()
    results = await runner.run(jobs)

    report = EvaluationReport(results=results)
    reporter = EvaluationReporter(output_dir=output_dir)
    reporter.generate(report)

    return results


def _print_result_table(results: list[Any]) -> None:
    """Print a Rich table of results."""
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Model")
    table.add_column("Benchmark")
    table.add_column("Accuracy", justify="right")
    table.add_column("# Samples", justify="right")

    for r in results:
        table.add_row(r.model_id, r.benchmark_name, f"{r.accuracy*100:.1f}%", str(r.num_samples))

    console.print(table)


def _print_comparison_table(results: list[Any]) -> None:
    """Print Rich comparison table with Elo ratings."""
    from src.evaluator.comparator import ModelComparator

    comparator = ModelComparator()
    comparator.add_results(results)
    comparator.compute_elo()

    elo_rankings = comparator.elo.rankings()

    table = Table(title="Model Comparison", show_header=True, header_style="bold cyan")
    table.add_column("Rank", justify="center")
    table.add_column("Model", style="bold")
    table.add_column("Accuracy", justify="right")
    table.add_column("Elo", justify="right")

    elo_map = {e["model_id"]: e["elo_rating"] for e in elo_rankings}
    sorted_results = sorted(results, key=lambda r: elo_map.get(r.model_id, 0), reverse=True)

    for i, r in enumerate(sorted_results, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, "  ")
        table.add_row(
            f"{i} {medal}",
            r.model_id,
            f"{r.accuracy*100:.1f}%",
            f"{elo_map.get(r.model_id, 1500):.0f}",
        )

    console.print(table)


# -------------------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------------------

if __name__ == "__main__":
    app()
