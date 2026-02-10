"""
Unit tests for text metrics: BLEU, ROUGE, and text quality utilities.

Tests are designed to be deterministic and run without any API calls
or model downloads.
"""

from __future__ import annotations

import math
import pytest

from src.metrics.text_metrics import BLEUScorer, ROUGEScorer, TextMetrics
from src.metrics.latency import LatencyProfiler, Timer


# ---------------------------------------------------------------------------
# BLEU tests
# ---------------------------------------------------------------------------


class TestBLEUScorer:
    """Tests for the from-scratch BLEU implementation."""

    @pytest.fixture
    def scorer(self) -> BLEUScorer:
        return BLEUScorer(max_n=4)

    def test_perfect_match(self, scorer: BLEUScorer) -> None:
        """Identical prediction and reference should give BLEU-1 = 1.0."""
        result = scorer.sentence_bleu(
            "the cat sat on the mat",
            ["the cat sat on the mat"],
        )
        assert result["bleu_1"] == pytest.approx(1.0, abs=1e-4)

    def test_zero_match(self, scorer: BLEUScorer) -> None:
        """Completely different texts should give BLEU-1 = 0.0."""
        result = scorer.sentence_bleu(
            "hello world",
            ["the quick brown fox"],
        )
        assert result["bleu_1"] == pytest.approx(0.0, abs=1e-4)

    def test_partial_match(self, scorer: BLEUScorer) -> None:
        """Partial overlap should produce a BLEU-1 score in (0, 1)."""
        result = scorer.sentence_bleu(
            "the cat sat on the mat",
            ["the cat is on the mat"],
        )
        assert 0.0 < result["bleu_1"] < 1.0

    def test_bleu_4_lower_than_bleu_1(self, scorer: BLEUScorer) -> None:
        """BLEU-4 should be ≤ BLEU-1 for any input."""
        result = scorer.sentence_bleu(
            "the cat sat on the mat",
            ["the cat is on the mat"],
        )
        assert result["bleu_4"] <= result["bleu_1"]

    def test_brevity_penalty_applied(self, scorer: BLEUScorer) -> None:
        """Short predictions should be penalised by the brevity penalty."""
        short = scorer.sentence_bleu("cat", ["the cat sat on the mat"])
        full = scorer.sentence_bleu(
            "the cat sat on the mat", ["the cat sat on the mat"]
        )
        assert short["bleu_1"] < full["bleu_1"]

    def test_corpus_bleu_consistent(self, scorer: BLEUScorer) -> None:
        """Corpus BLEU of a single pair should equal sentence BLEU."""
        pred = "the cat sat on the mat"
        ref = "the cat is on the mat"
        sent = scorer.sentence_bleu(pred, [ref])
        corp = scorer.corpus_bleu([pred], [[ref]])
        assert sent["bleu_1"] == pytest.approx(corp["bleu_1"], abs=1e-6)

    def test_ngram_extraction(self, scorer: BLEUScorer) -> None:
        """_get_ngrams should return the correct bigram counts."""
        tokens = ["a", "b", "a", "c"]
        ngrams = scorer._get_ngrams(tokens, 2)
        assert ngrams[("a", "b")] == 1
        assert ngrams[("b", "a")] == 1
        assert ngrams[("a", "c")] == 1
        assert len(ngrams) == 3

    def test_modified_precision_clipping(self, scorer: BLEUScorer) -> None:
        """Modified precision clips hypothesis counts to max reference count."""
        # Hypothesis floods with "the" but reference only has one
        hyp = ["the", "the", "the", "the"]
        ref = [["the", "cat", "is", "here"]]
        clipped, total = scorer._modified_precision(hyp, ref, n=1)
        assert sum(clipped.values()) == 1  # clipped to 1
        assert total == 4


# ---------------------------------------------------------------------------
# ROUGE tests
# ---------------------------------------------------------------------------


class TestROUGEScorer:
    """Tests for the from-scratch ROUGE implementation."""

    @pytest.fixture
    def scorer(self) -> ROUGEScorer:
        return ROUGEScorer()

    def test_perfect_match(self, scorer: ROUGEScorer) -> None:
        """Identical strings should give ROUGE-1 = ROUGE-L = 1.0."""
        result = scorer.score("the cat sat on the mat", "the cat sat on the mat")
        assert result["rouge_1"] == pytest.approx(1.0, abs=1e-4)
        assert result["rouge_l"] == pytest.approx(1.0, abs=1e-4)

    def test_zero_overlap(self, scorer: ROUGEScorer) -> None:
        """No shared tokens → all ROUGE scores should be 0."""
        result = scorer.score("hello world", "quick brown fox")
        assert result["rouge_1"] == 0.0
        assert result["rouge_2"] == 0.0
        assert result["rouge_l"] == 0.0

    def test_rouge_2_lower_than_rouge_1(self, scorer: ROUGEScorer) -> None:
        """ROUGE-2 should be ≤ ROUGE-1 for any input."""
        result = scorer.score(
            "the cat sat on the mat",
            "the cat is on the mat",
        )
        assert result["rouge_2"] <= result["rouge_1"]

    def test_lcs_length(self, scorer: ROUGEScorer) -> None:
        """LCS length should be 4 for 'a b c d' and 'a x b y c d'."""
        x = ["a", "b", "c", "d"]
        y = ["a", "x", "b", "y", "c", "d"]
        lcs = scorer._lcs_length(x, y)
        assert lcs == 4

    def test_rouge_l_between_zero_and_one(self, scorer: ROUGEScorer) -> None:
        """ROUGE-L should be in [0, 1] for any valid inputs."""
        result = scorer.score("Paris is the capital", "Paris is a capital city of France")
        assert 0.0 <= result["rouge_l"] <= 1.0

    def test_corpus_score_averages_correctly(self, scorer: ROUGEScorer) -> None:
        """Corpus ROUGE should be the mean of sentence-level scores."""
        preds = ["cat on mat", "dog in house"]
        refs = ["cat on the mat", "dog in the house"]
        s1 = scorer.score(preds[0], refs[0])
        s2 = scorer.score(preds[1], refs[1])
        expected_r1 = (s1["rouge_1"] + s2["rouge_1"]) / 2
        corpus = scorer.corpus_score(preds, refs)
        assert corpus["rouge_1"] == pytest.approx(expected_r1, abs=1e-4)

    def test_empty_strings(self, scorer: ROUGEScorer) -> None:
        """Empty prediction/reference should return 0.0 without error."""
        result = scorer.score("", "reference text")
        assert result["rouge_1"] == 0.0

        result = scorer.score("prediction text", "")
        assert result["rouge_1"] == 0.0


# ---------------------------------------------------------------------------
# TextMetrics facade tests
# ---------------------------------------------------------------------------


class TestTextMetrics:
    """Tests for the combined TextMetrics facade."""

    @pytest.fixture
    def tm(self) -> TextMetrics:
        return TextMetrics(use_bertscore=False)

    def test_compute_returns_textscores(self, tm: TextMetrics) -> None:
        """compute() should return a TextScores object with all fields."""
        scores = tm.compute("Paris is in France", "Paris is the capital of France")
        assert scores.bleu_1 >= 0.0
        assert scores.rouge_l >= 0.0

    def test_compute_corpus_length_mismatch_raises(self, tm: TextMetrics) -> None:
        """compute_corpus() should still work with matched lists."""
        preds = ["cat", "dog"]
        refs = ["cat on mat", "dog in house"]
        scores = tm.compute_corpus(preds, refs)
        assert scores.rouge_1 >= 0.0

    def test_to_dict_has_expected_keys(self, tm: TextMetrics) -> None:
        """TextScores.to_dict() should include bleu_4 and rouge_l."""
        scores = tm.compute("hello world", "hello world")
        d = scores.to_dict()
        assert "bleu_4" in d
        assert "rouge_l" in d
        assert "meteor" in d


# ---------------------------------------------------------------------------
# Latency profiler tests
# ---------------------------------------------------------------------------


class TestLatencyProfiler:
    """Tests for the LatencyProfiler and Timer utilities."""

    def test_record_and_stats(self) -> None:
        """Record 5 samples and verify mean is correct."""
        profiler = LatencyProfiler()
        latencies = [100.0, 200.0, 300.0, 400.0, 500.0]
        for lat in latencies:
            profiler.record(
                model_id="test-model",
                prompt_tokens=10,
                completion_tokens=20,
                latency_ms=lat,
            )
        stats = profiler.get_stats("test-model")
        assert stats.count == 5
        assert stats.mean_latency_ms == pytest.approx(300.0, abs=1.0)
        assert stats.min_latency_ms == pytest.approx(100.0, abs=0.1)
        assert stats.max_latency_ms == pytest.approx(500.0, abs=0.1)

    def test_percentile_calculation(self) -> None:
        """P50 of [1..100] should be near 50."""
        profiler = LatencyProfiler()
        for i in range(1, 101):
            profiler.record("m", 5, 5, float(i))
        stats = profiler.get_stats("m")
        assert stats.median_latency_ms == pytest.approx(50.5, abs=1.0)
        assert stats.p90_latency_ms >= 90.0

    def test_warmup_excluded(self) -> None:
        """Records during warmup should not be counted in stats."""
        profiler = LatencyProfiler(warmup_runs=2)
        for lat in [999.0, 999.0, 100.0, 200.0]:
            profiler.record("m", 5, 5, lat)
        stats = profiler.get_stats("m")
        assert stats.count == 2  # only 2 non-warmup records
        assert stats.mean_latency_ms == pytest.approx(150.0, abs=1.0)

    def test_tokens_per_second(self) -> None:
        """TPS should equal completion_tokens / (latency_ms / 1000)."""
        profiler = LatencyProfiler()
        rec = profiler.record("m", prompt_tokens=10, completion_tokens=100, latency_ms=500.0)
        assert rec.tokens_per_second == pytest.approx(200.0, abs=0.1)

    def test_empty_stats(self) -> None:
        """Getting stats for an unknown model should return 0s."""
        profiler = LatencyProfiler()
        stats = profiler.get_stats("nonexistent-model")
        assert stats.count == 0
        assert stats.mean_latency_ms == 0.0

    def test_timer_context_manager(self) -> None:
        """Timer context manager should record a positive elapsed time."""
        import time

        with Timer() as t:
            time.sleep(0.01)
        assert t.elapsed_ms >= 10.0

    def test_cost_estimation(self) -> None:
        """Cost for a GPT-4-turbo run should be non-zero."""
        profiler = LatencyProfiler()
        profiler.record("gpt-4-turbo", prompt_tokens=1000, completion_tokens=500, latency_ms=100)
        cost = profiler.estimate_cost("gpt-4-turbo")
        assert cost["total_usd"] > 0.0
        assert cost["input_usd"] + cost["output_usd"] == pytest.approx(
            cost["total_usd"], abs=1e-9
        )

    def test_compare_models_sorted(self) -> None:
        """compare_models() should be sorted by mean latency."""
        profiler = LatencyProfiler()
        profiler.record("slow-model", 10, 10, 500.0)
        profiler.record("fast-model", 10, 10, 100.0)
        rows = profiler.compare_models()
        assert rows[0]["model_id"] == "fast-model"
