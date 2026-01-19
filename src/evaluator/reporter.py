"""
Evaluation report generator.

Produces structured JSON and Markdown reports from evaluation results,
including per-benchmark breakdowns, model comparison tables, Elo rankings,
and latency summaries.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.benchmarks.base import BenchmarkResult
from src.evaluator.comparator import ModelComparator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report data structure
# ---------------------------------------------------------------------------


class EvaluationReport:
    """
    Structured evaluation report with JSON + Markdown serialisation.

    Attributes:
        title: Report title.
        timestamp: ISO-8601 creation time.
        results: Raw :class:`BenchmarkResult` list.
        comparator: :class:`ModelComparator` for Elo and comparison tables.
        metadata: Arbitrary extra context.
    """

    def __init__(
        self,
        title: str = "LLM Evaluation Report",
        results: list[BenchmarkResult] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.title = title
        self.timestamp = datetime.now(tz=timezone.utc).isoformat()
        self.results: list[BenchmarkResult] = results or []
        self.comparator = ModelComparator()
        if results:
            self.comparator.add_results(results)
            self.comparator.compute_elo()
        self.metadata = metadata or {}

    def add_results(self, results: list[BenchmarkResult]) -> None:
        """Append new benchmark results and update comparator."""
        self.results.extend(results)
        self.comparator.add_results(results)
        self.comparator.compute_elo()

    def to_dict(self) -> dict[str, Any]:
        """Serialise the full report to a plain dict."""
        return {
            "title": self.title,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "summary_table": self.comparator.summary_table(),
            "elo_rankings": self.comparator.elo.rankings(),
            "benchmark_rankings": self.comparator.benchmark_rankings(),
            "results": [r.to_dict() for r in self.results],
        }


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------


class EvaluationReporter:
    """
    Generates JSON and Markdown evaluation reports.

    Handles file I/O, directory creation, and formatting.

    Example::

        reporter = EvaluationReporter(output_dir="results/run_001")
        reporter.generate(report)
        # Writes results/run_001/report.json and results/run_001/report.md
    """

    def __init__(
        self,
        output_dir: str | Path = "results",
        include_per_sample: bool = False,
    ) -> None:
        """
        Args:
            output_dir: Directory for writing report files.
            include_per_sample: Include per-sample scores in JSON output.
        """
        self.output_dir = Path(output_dir)
        self.include_per_sample = include_per_sample

    def generate(
        self,
        report: EvaluationReport,
        formats: list[str] | None = None,
    ) -> dict[str, Path]:
        """
        Write report files in the requested formats.

        Args:
            report: Populated :class:`EvaluationReport`.
            formats: List of format strings ("json", "markdown"). Default: both.

        Returns:
            Dict mapping format name → written file path.
        """
        formats = formats or ["json", "markdown"]
        self.output_dir.mkdir(parents=True, exist_ok=True)

        written: dict[str, Path] = {}

        if "json" in formats:
            path = self._write_json(report)
            written["json"] = path
            logger.info("JSON report written to %s", path)

        if "markdown" in formats:
            path = self._write_markdown(report)
            written["markdown"] = path
            logger.info("Markdown report written to %s", path)

        return written

    # ------------------------------------------------------------------
    # JSON output
    # ------------------------------------------------------------------

    def _write_json(self, report: EvaluationReport) -> Path:
        """Write the full report as JSON."""
        data = report.to_dict()

        if not self.include_per_sample:
            for result in data["results"]:
                result.pop("per_sample", None)

        path = self.output_dir / "report.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ------------------------------------------------------------------
    # Markdown output
    # ------------------------------------------------------------------

    def _write_markdown(self, report: EvaluationReport) -> Path:
        """Render the report as a human-readable Markdown document."""
        lines: list[str] = []
        lines.extend(self._render_header(report))
        lines.extend(self._render_summary_table(report))
        lines.extend(self._render_elo_section(report))
        lines.extend(self._render_benchmark_sections(report))
        lines.extend(self._render_footer(report))

        path = self.output_dir / "report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def _render_header(self, report: EvaluationReport) -> list[str]:
        """Render report title and metadata block."""
        ts = report.timestamp[:19].replace("T", " ")
        lines = [
            f"# {report.title}",
            "",
            f"> Generated: {ts} UTC",
            "",
        ]
        if report.metadata:
            lines.append("## Metadata")
            lines.append("")
            for k, v in report.metadata.items():
                lines.append(f"- **{k}**: {v}")
            lines.append("")
        return lines

    def _render_summary_table(self, report: EvaluationReport) -> list[str]:
        """Render the cross-benchmark summary table."""
        rows = report.comparator.summary_table()
        if not rows:
            return []

        lines = ["## Summary — All Benchmarks", ""]

        if not rows:
            return lines

        # Determine columns dynamically
        headers = list(rows[0].keys())
        # Build Markdown table
        header_row = "| " + " | ".join(str(h).upper() for h in headers) + " |"
        sep_row = "| " + " | ".join("---" for _ in headers) + " |"
        lines.append(header_row)
        lines.append(sep_row)

        for row in rows:
            cells = []
            for h in headers:
                val = row.get(h, "—")
                if isinstance(val, float):
                    cells.append(f"{val:.1f}")
                else:
                    cells.append(str(val))
            lines.append("| " + " | ".join(cells) + " |")

        lines.append("")
        return lines

    def _render_elo_section(self, report: EvaluationReport) -> list[str]:
        """Render the Elo rating leaderboard."""
        rankings = report.comparator.elo.rankings()
        if not rankings:
            return []

        lines = ["## Elo Leaderboard", "", "| Rank | Model | Elo Rating |", "| --- | --- | --- |"]

        for i, entry in enumerate(rankings, 1):
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, "  ")
            lines.append(f"| {i} {medal} | {entry['model_id']} | {entry['elo_rating']:.1f} |")

        lines.append("")
        lines.append(
            "_Elo ratings computed from pairwise comparisons on accuracy scores. "
            "Initial rating: 1500, K-factor: 32._"
        )
        lines.append("")
        return lines

    def _render_benchmark_sections(self, report: EvaluationReport) -> list[str]:
        """Render one section per benchmark with model rankings and score tables."""
        lines = ["## Benchmark Results", ""]

        benchmark_rankings = report.comparator.benchmark_rankings()

        for bench_name, ranked in benchmark_rankings.items():
            lines.append(f"### {bench_name.upper().replace('_', ' ')}")
            lines.append("")
            lines.append("| Rank | Model | Accuracy (%) | # Samples |")
            lines.append("| --- | --- | --- | --- |")

            for entry in ranked:
                medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(entry["rank"], "  ")
                lines.append(
                    f"| {entry['rank']} {medal} "
                    f"| {entry['model']} "
                    f"| {entry['accuracy']:.1f} "
                    f"| {entry['num_samples']} |"
                )

            lines.append("")

            # Show additional metrics for the first result found
            for result in report.results:
                if result.benchmark_name == bench_name:
                    extra_scores = {
                        k: v
                        for k, v in result.scores.items()
                        if k != "accuracy" and isinstance(v, float)
                    }
                    if extra_scores:
                        lines.append(
                            f"_Additional metrics for {result.model_id}: "
                            + ", ".join(f"{k}={v:.4f}" for k, v in extra_scores.items())
                            + "_"
                        )
                        lines.append("")
                    break

        return lines

    def _render_footer(self, report: EvaluationReport) -> list[str]:
        """Render the report footer."""
        return [
            "---",
            "",
            "_Report generated by [LLM Evaluation Framework](https://github.com/vishnukumarak2002/llm-eval-framework)_",
            "",
        ]

    # ------------------------------------------------------------------
    # Convenience: print to console
    # ------------------------------------------------------------------

    @staticmethod
    def print_summary(results: list[BenchmarkResult]) -> None:
        """
        Print a quick summary table to stdout using Rich.

        Args:
            results: List of :class:`BenchmarkResult`.
        """
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title="Evaluation Results", show_header=True, header_style="bold cyan")
            table.add_column("Model", style="bold")
            table.add_column("Benchmark")
            table.add_column("Accuracy", justify="right")
            table.add_column("# Samples", justify="right")

            for r in sorted(results, key=lambda x: x.accuracy, reverse=True):
                table.add_row(
                    r.model_id,
                    r.benchmark_name,
                    f"{r.accuracy * 100:.1f}%",
                    str(r.num_samples),
                )

            console.print(table)
        except ImportError:
            for r in results:
                print(
                    f"{r.model_id} | {r.benchmark_name} | "
                    f"acc={r.accuracy:.3f} | n={r.num_samples}"
                )
