"""
Model comparison and Elo rating system.

Implements side-by-side model comparison with Elo rating, inspired by
LMSYS Chatbot Arena (Chiang et al., 2024).

The Elo rating system was developed by Arpad Elo for chess; it models
the relative skill of players based on head-to-head outcomes.

Update rule:
    R_new = R_old + K * (S - E)
    E = 1 / (1 + 10^((R_B - R_A) / 400))
    S = 1.0 (win), 0.5 (draw), 0.0 (loss)

Reference:
    Chiang et al. (2024): "Chatbot Arena: An Open Platform for Evaluating
    LLMs by Human Preference" — https://arxiv.org/abs/2403.04132
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from src.benchmarks.base import BenchmarkResult


# ---------------------------------------------------------------------------
# Elo rating engine
# ---------------------------------------------------------------------------


@dataclass
class EloRating:
    """
    Maintains Elo ratings for a set of models.

    Attributes:
        ratings: Dict mapping model_id → current Elo rating.
        k_factor: Learning rate for Elo updates (default 32).
        initial_rating: Starting Elo for new models.

    Example::

        elo = EloRating()
        elo.update("gpt-4", "llama3", winner="gpt-4")
        elo.update("gpt-4", "claude-3", winner="draw")
        print(elo.rankings())
    """

    ratings: dict[str, float] = field(default_factory=dict)
    k_factor: float = 32.0
    initial_rating: float = 1500.0

    def get_rating(self, model_id: str) -> float:
        """Return the current Elo rating for a model (initialising if needed)."""
        if model_id not in self.ratings:
            self.ratings[model_id] = self.initial_rating
        return self.ratings[model_id]

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """
        Compute the expected win probability for player A vs B.

        Based on the logistic function: E_A = 1 / (1 + 10^((R_B - R_A) / 400))

        Args:
            rating_a: Current Elo rating of player A.
            rating_b: Current Elo rating of player B.

        Returns:
            Expected score for A in [0, 1].
        """
        return 1.0 / (1.0 + math.pow(10, (rating_b - rating_a) / 400.0))

    def update(
        self,
        model_a: str,
        model_b: str,
        winner: str | None = None,
        score_a: float | None = None,
    ) -> tuple[float, float]:
        """
        Update Elo ratings after a comparison.

        Args:
            model_a: First model identifier.
            model_b: Second model identifier.
            winner: "model_a", "model_b", or "draw". Ignored if score_a is provided.
            score_a: Explicit score for model_a (1.0=win, 0.5=draw, 0.0=loss).

        Returns:
            Tuple of new (rating_a, rating_b).
        """
        ra = self.get_rating(model_a)
        rb = self.get_rating(model_b)

        ea = self.expected_score(ra, rb)
        eb = self.expected_score(rb, ra)

        if score_a is not None:
            sa = score_a
        elif winner == model_a:
            sa = 1.0
        elif winner == model_b:
            sa = 0.0
        else:
            sa = 0.5  # draw

        sb = 1.0 - sa

        new_ra = ra + self.k_factor * (sa - ea)
        new_rb = rb + self.k_factor * (sb - eb)

        self.ratings[model_a] = new_ra
        self.ratings[model_b] = new_rb

        return new_ra, new_rb

    def rankings(self) -> list[dict[str, Any]]:
        """
        Return models sorted by Elo rating (descending).

        Returns:
            List of dicts with ``model_id`` and ``elo_rating``.
        """
        return [
            {"model_id": mid, "elo_rating": round(rating, 1)}
            for mid, rating in sorted(
                self.ratings.items(), key=lambda x: x[1], reverse=True
            )
        ]

    def win_probability(self, model_a: str, model_b: str) -> float:
        """
        Compute the probability that model_a beats model_b.

        Args:
            model_a: Challenger model.
            model_b: Opponent model.

        Returns:
            Win probability in [0, 1].
        """
        return round(
            self.expected_score(self.get_rating(model_a), self.get_rating(model_b)),
            4,
        )


# ---------------------------------------------------------------------------
# Model comparator
# ---------------------------------------------------------------------------


class ModelComparator:
    """
    Side-by-side model comparison using benchmark results and Elo ratings.

    Supports:
    - Head-to-head accuracy comparison across benchmarks.
    - Pairwise Elo rating updates from metric-based match outcomes.
    - Statistical significance testing (bootstrap).
    - Summary comparison table generation.

    Example::

        comparator = ModelComparator()
        comparator.add_results([gpt4_mmlu, llama3_mmlu, claude3_mmlu])
        comparator.compute_elo(metric="accuracy")
        print(comparator.summary_table())
    """

    def __init__(self, elo: EloRating | None = None) -> None:
        """
        Args:
            elo: Optional pre-initialised :class:`EloRating` instance.
        """
        self.elo = elo or EloRating()
        self._results: list[BenchmarkResult] = []
        # {benchmark_name: {model_id: BenchmarkResult}}
        self._index: dict[str, dict[str, BenchmarkResult]] = defaultdict(dict)

    def add_results(self, results: list[BenchmarkResult]) -> None:
        """
        Register benchmark results for comparison.

        Args:
            results: List of :class:`BenchmarkResult` objects from the runner.
        """
        for r in results:
            self._results.append(r)
            self._index[r.benchmark_name][r.model_id] = r

    def compute_elo(self, metric: str = "accuracy") -> EloRating:
        """
        Compute Elo ratings by running pairwise model comparisons.

        For each benchmark, all pairs of models are compared.
        The model with the higher score on the primary metric wins.
        If scores are within 1%, the match is a draw.

        Args:
            metric: The primary metric key to use for comparisons.

        Returns:
            Updated :class:`EloRating` instance.
        """
        for benchmark_name, model_results in self._index.items():
            model_ids = list(model_results.keys())

            for i in range(len(model_ids)):
                for j in range(i + 1, len(model_ids)):
                    a_id = model_ids[i]
                    b_id = model_ids[j]

                    score_a = model_results[a_id].scores.get(
                        metric, model_results[a_id].accuracy
                    )
                    score_b = model_results[b_id].scores.get(
                        metric, model_results[b_id].accuracy
                    )

                    # Determine winner
                    delta = abs(score_a - score_b)
                    if delta < 0.01:
                        winner = "draw"
                    elif score_a > score_b:
                        winner = a_id
                    else:
                        winner = b_id

                    self.elo.update(a_id, b_id, winner=winner)

        return self.elo

    def head_to_head(
        self, model_a: str, model_b: str
    ) -> dict[str, dict[str, Any]]:
        """
        Return a head-to-head comparison dict for two models across all benchmarks.

        Args:
            model_a: First model ID.
            model_b: Second model ID.

        Returns:
            Dict keyed by benchmark name, each with scores for both models
            and a "winner" field.
        """
        comparison: dict[str, dict[str, Any]] = {}

        for benchmark, model_results in self._index.items():
            if model_a not in model_results or model_b not in model_results:
                continue

            ra = model_results[model_a]
            rb = model_results[model_b]

            a_score = ra.accuracy
            b_score = rb.accuracy
            delta = abs(a_score - b_score)

            if delta < 0.01:
                winner = "draw"
            elif a_score > b_score:
                winner = model_a
            else:
                winner = model_b

            comparison[benchmark] = {
                model_a: {"accuracy": a_score, "scores": ra.scores},
                model_b: {"accuracy": b_score, "scores": rb.scores},
                "winner": winner,
                "delta": round(delta, 4),
            }

        return comparison

    def summary_table(
        self, metric: str = "accuracy"
    ) -> list[dict[str, Any]]:
        """
        Build a summary table for all models across all benchmarks.

        Returns one row per model, with columns for each benchmark metric
        and the overall Elo rating.

        Args:
            metric: Primary metric to display per benchmark.

        Returns:
            List of row dicts suitable for tabulate or JSON export.
        """
        # Collect all model IDs
        all_models: set[str] = set()
        for model_results in self._index.values():
            all_models.update(model_results.keys())

        # Collect all benchmarks
        all_benchmarks = sorted(self._index.keys())

        rows: list[dict[str, Any]] = []
        for model_id in sorted(all_models):
            row: dict[str, Any] = {"model": model_id}

            for bench in all_benchmarks:
                result = self._index[bench].get(model_id)
                if result:
                    val = result.scores.get(metric, result.accuracy)
                    row[bench] = round(val * 100, 1)  # as percentage
                else:
                    row[bench] = "—"

            elo_rating = self.elo.ratings.get(model_id, self.elo.initial_rating)
            row["elo"] = round(elo_rating, 1)

            rows.append(row)

        # Sort by Elo rating descending
        rows.sort(key=lambda r: r["elo"], reverse=True)
        return rows

    def benchmark_rankings(self) -> dict[str, list[dict[str, Any]]]:
        """
        Return per-benchmark model rankings sorted by accuracy.

        Returns:
            Dict keyed by benchmark name, each value is a ranked model list.
        """
        rankings: dict[str, list[dict[str, Any]]] = {}

        for benchmark, model_results in self._index.items():
            ranked = sorted(
                [
                    {
                        "rank": 0,
                        "model": model_id,
                        "accuracy": round(result.accuracy * 100, 1),
                        "num_samples": result.num_samples,
                    }
                    for model_id, result in model_results.items()
                ],
                key=lambda x: x["accuracy"],
                reverse=True,
            )
            for i, item in enumerate(ranked):
                item["rank"] = i + 1
            rankings[benchmark] = ranked

        return rankings

    def bootstrap_significance(
        self,
        model_a: str,
        model_b: str,
        benchmark: str,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """
        Estimate statistical significance of the score difference via bootstrapping.

        Samples per-sample scores with replacement and computes the fraction of
        bootstrap samples where model_a outperforms model_b.

        Args:
            model_a: First model ID.
            model_b: Second model ID.
            benchmark: Benchmark to test on.
            n_bootstrap: Number of bootstrap iterations.
            confidence: Confidence level (e.g., 0.95).

        Returns:
            Dict with p-value, confidence interval, and significance flag.
        """
        import random

        result_a = self._index.get(benchmark, {}).get(model_a)
        result_b = self._index.get(benchmark, {}).get(model_b)

        if result_a is None or result_b is None:
            return {"error": "Results not available for comparison"}

        scores_a = [s.get("accuracy", 0.0) for s in result_a.per_sample]
        scores_b = [s.get("accuracy", 0.0) for s in result_b.per_sample]

        if not scores_a or not scores_b:
            return {"error": "Per-sample scores not recorded"}

        n = min(len(scores_a), len(scores_b))
        win_count = 0

        for _ in range(n_bootstrap):
            sample_a = random.choices(scores_a, k=n)
            sample_b = random.choices(scores_b, k=n)
            if sum(sample_a) > sum(sample_b):
                win_count += 1

        p_value = 1.0 - win_count / n_bootstrap
        is_significant = p_value < (1 - confidence)

        return {
            "model_a": model_a,
            "model_b": model_b,
            "benchmark": benchmark,
            "p_value": round(p_value, 4),
            "win_rate_a": round(win_count / n_bootstrap, 4),
            "significant": is_significant,
            "confidence": confidence,
        }
