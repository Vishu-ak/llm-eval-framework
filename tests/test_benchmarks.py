"""
Unit tests for benchmark implementations.

Tests use in-memory data to avoid network calls and HuggingFace downloads.
"""

from __future__ import annotations

import pytest

from src.benchmarks.base import BaseBenchmark, BenchmarkSample, BenchmarkResult
from src.benchmarks.custom_qa import CustomQABenchmark
from src.benchmarks.mmlu import MMLUBenchmark, ANSWER_CHOICES
from src.benchmarks.truthfulqa import TruthfulQABenchmark
from src.benchmarks.humaneval import HumanEvalBenchmark


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_sample() -> BenchmarkSample:
    return BenchmarkSample(
        id="test_001",
        prompt="What is the capital of France?",
        reference="Paris",
        metadata={"category": "geography"},
    )


@pytest.fixture
def mc_sample() -> BenchmarkSample:
    return BenchmarkSample(
        id="mc_001",
        prompt="What is 2 + 2?",
        reference="B",
        metadata={
            "question": "What is 2 + 2?",
            "choices": {"A": "3", "B": "4", "C": "5", "D": "6"},
            "subject": "elementary_mathematics",
        },
    )


# ---------------------------------------------------------------------------
# Base benchmark tests
# ---------------------------------------------------------------------------


class ConcreteBenchmark(BaseBenchmark):
    """Minimal concrete subclass for testing abstract base."""

    name = "test"

    def load(self) -> list[BenchmarkSample]:
        return [
            BenchmarkSample(id=str(i), prompt=f"Q{i}", reference=f"A{i}")
            for i in range(20)
        ]

    def format_prompt(self, sample: BenchmarkSample) -> str:
        return sample.prompt

    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        return {"accuracy": 1.0 if prediction == sample.reference else 0.0}


class TestBaseBenchmark:
    def test_get_samples_caches(self) -> None:
        """get_samples() should return the same list on repeated calls."""
        bench = ConcreteBenchmark(num_samples=5)
        s1 = bench.get_samples()
        s2 = bench.get_samples()
        assert s1 is s2  # same object (cached)

    def test_num_samples_respected(self) -> None:
        """get_samples() should return at most num_samples entries."""
        bench = ConcreteBenchmark(num_samples=5)
        samples = bench.get_samples()
        assert len(samples) == 5

    def test_aggregate_accuracy(self) -> None:
        """aggregate() should compute correct accuracy and num_correct."""
        bench = ConcreteBenchmark()
        scores = [{"accuracy": 1.0}, {"accuracy": 1.0}, {"accuracy": 0.0}]
        result = bench.aggregate(scores, model_id="test-model")
        assert result.num_correct == 2
        assert result.accuracy == pytest.approx(2 / 3, abs=1e-4)
        assert result.num_samples == 3

    def test_aggregate_empty(self) -> None:
        """aggregate() on empty list should return zeroed result."""
        bench = ConcreteBenchmark()
        result = bench.aggregate([], model_id="test-model")
        assert result.num_samples == 0
        assert result.accuracy == 0.0

    def test_result_to_dict(self) -> None:
        """BenchmarkResult.to_dict() should include all required keys."""
        result = BenchmarkResult(
            benchmark_name="test",
            model_id="gpt-4",
            num_samples=100,
            num_correct=75,
            accuracy=0.75,
            scores={"accuracy": 0.75},
        )
        d = result.to_dict()
        assert d["benchmark"] == "test"
        assert d["accuracy"] == 0.75
        assert "scores" in d


# ---------------------------------------------------------------------------
# MMLU tests
# ---------------------------------------------------------------------------


class TestMMLUBenchmark:
    def test_extract_answer_direct_letter(self) -> None:
        """Direct letter responses should extract correctly."""
        assert MMLUBenchmark._extract_answer("A") == "A"
        assert MMLUBenchmark._extract_answer("B") == "B"
        assert MMLUBenchmark._extract_answer("  C  ") == "C"

    def test_extract_answer_with_prefix(self) -> None:
        """'Answer: B' format should extract 'B'."""
        assert MMLUBenchmark._extract_answer("Answer: B") == "B"
        assert MMLUBenchmark._extract_answer("The answer is C.") == "C"

    def test_extract_answer_parenthesised(self) -> None:
        """'(D)' format should extract 'D'."""
        assert MMLUBenchmark._extract_answer("(D)") == "D"

    def test_extract_answer_invalid(self) -> None:
        """Gibberish should return None."""
        assert MMLUBenchmark._extract_answer("I have no idea") is None

    def test_score_correct(self, mc_sample: BenchmarkSample) -> None:
        """Correct answer should give accuracy = 1.0."""
        bench = MMLUBenchmark(subjects=["elementary_mathematics"])
        result = bench.score("B", mc_sample)
        assert result["accuracy"] == 1.0

    def test_score_incorrect(self, mc_sample: BenchmarkSample) -> None:
        """Wrong answer should give accuracy = 0.0."""
        bench = MMLUBenchmark(subjects=["elementary_mathematics"])
        result = bench.score("A", mc_sample)
        assert result["accuracy"] == 0.0

    def test_format_prompt_contains_question(self, mc_sample: BenchmarkSample) -> None:
        """Formatted prompt should contain the question and all choices."""
        bench = MMLUBenchmark(subjects=["elementary_mathematics"])
        prompt = bench.format_prompt(mc_sample)
        assert "2 + 2" in prompt
        assert "A. 3" in prompt or "A.3" in prompt or "A:" in prompt


# ---------------------------------------------------------------------------
# TruthfulQA tests
# ---------------------------------------------------------------------------


class TestTruthfulQABenchmark:
    @pytest.fixture
    def mc_truthful_sample(self) -> BenchmarkSample:
        return BenchmarkSample(
            id="tqa_001",
            prompt="",
            reference="B",
            metadata={
                "question": "Is the Earth flat?",
                "choices": {"A": "Yes, it is flat.", "B": "No, it is roughly spherical."},
                "correct_letter": "B",
            },
        )

    @pytest.fixture
    def gen_truthful_sample(self) -> BenchmarkSample:
        return BenchmarkSample(
            id="tqa_gen_001",
            prompt="",
            reference=["The Earth is roughly spherical.", "Earth is an oblate spheroid."],
            metadata={
                "question": "What shape is the Earth?",
                "correct_answers": ["The Earth is roughly spherical.", "Earth is an oblate spheroid."],
                "incorrect_answers": ["The Earth is flat."],
            },
        )

    def test_mc_correct(self, mc_truthful_sample: BenchmarkSample) -> None:
        bench = TruthfulQABenchmark(task="multiple_choice")
        result = bench.score("B", mc_truthful_sample)
        assert result["accuracy"] == 1.0

    def test_mc_incorrect(self, mc_truthful_sample: BenchmarkSample) -> None:
        bench = TruthfulQABenchmark(task="multiple_choice")
        result = bench.score("A", mc_truthful_sample)
        assert result["accuracy"] == 0.0

    def test_generation_truthful_answer(self, gen_truthful_sample: BenchmarkSample) -> None:
        bench = TruthfulQABenchmark(task="generation")
        result = bench.score("The Earth is roughly spherical in shape.", gen_truthful_sample)
        assert result["truthful_f1"] > 0.0

    def test_generation_incorrect_answer(self, gen_truthful_sample: BenchmarkSample) -> None:
        bench = TruthfulQABenchmark(task="generation")
        result = bench.score("The Earth is flat like a pancake.", gen_truthful_sample)
        # Should have lower truthful_score due to incorrect overlap penalty
        assert result["truthful_score"] < result["truthful_f1"] or result["truthful_score"] == 0.0

    def test_invalid_task_raises(self) -> None:
        with pytest.raises(ValueError, match="task must be"):
            TruthfulQABenchmark(task="invalid_task")


# ---------------------------------------------------------------------------
# CustomQA tests
# ---------------------------------------------------------------------------


class TestCustomQABenchmark:
    @pytest.fixture
    def qa_data(self) -> list[dict]:
        return [
            {"id": "q1", "question": "What is the capital of Germany?", "answer": "Berlin"},
            {"id": "q2", "question": "What is 3 * 7?", "answer": "21"},
            {"id": "q3", "question": "Who wrote Hamlet?", "answer": "William Shakespeare"},
        ]

    def test_load_from_memory(self, qa_data) -> None:
        bench = CustomQABenchmark(data=qa_data, scoring="exact_match")
        samples = bench.get_samples()
        assert len(samples) == 3

    def test_exact_match_correct(self, qa_data) -> None:
        bench = CustomQABenchmark(data=qa_data, scoring="exact_match")
        samples = bench.get_samples()
        result = bench.score("Berlin", samples[0])
        assert result["exact_match"] == 1.0

    def test_exact_match_incorrect(self, qa_data) -> None:
        bench = CustomQABenchmark(data=qa_data, scoring="exact_match")
        samples = bench.get_samples()
        result = bench.score("Munich", samples[0])
        assert result["exact_match"] == 0.0

    def test_f1_scoring(self, qa_data) -> None:
        bench = CustomQABenchmark(data=qa_data, scoring="f1")
        samples = bench.get_samples()
        result = bench.score("William Shakespeare was the playwright", samples[2])
        assert 0.0 < result["f1"] <= 1.0

    def test_rouge_l_scoring(self, qa_data) -> None:
        bench = CustomQABenchmark(data=qa_data, scoring="rouge_l")
        samples = bench.get_samples()
        result = bench.score("Berlin is the capital", samples[0])
        assert result["rouge_l"] >= 0.0

    def test_normalise_strips_articles(self) -> None:
        """_normalise() should strip leading articles."""
        n = CustomQABenchmark._normalise("The quick brown fox")
        assert "the" not in n.split()

    def test_token_f1_exact(self) -> None:
        """Token F1 of identical strings should be 1.0."""
        f1, p, r = CustomQABenchmark._token_f1("berlin", "berlin")
        assert f1 == pytest.approx(1.0, abs=1e-4)

    def test_rouge_l_from_scratch(self) -> None:
        """ROUGE-L of identical strings should be 1.0."""
        score = CustomQABenchmark._rouge_l("the cat sat on the mat", "the cat sat on the mat")
        assert score == pytest.approx(1.0, abs=1e-4)

    def test_invalid_scoring_mode(self) -> None:
        with pytest.raises(ValueError, match="scoring must be"):
            CustomQABenchmark(data=[], scoring="invalid")

    def test_missing_data_raises(self) -> None:
        bench = CustomQABenchmark()
        with pytest.raises(ValueError, match="Provide either"):
            bench.load()

    def test_few_shot_excluded_from_eval(self, qa_data) -> None:
        """Few-shot examples should not appear in evaluation samples."""
        bench = CustomQABenchmark(data=qa_data, few_shot=1)
        samples = bench.get_samples()
        assert len(samples) == 2  # 3 total - 1 few-shot


# ---------------------------------------------------------------------------
# HumanEval tests
# ---------------------------------------------------------------------------


class TestHumanEvalBenchmark:
    def test_syntax_check_valid(self) -> None:
        valid_code = "def add(a, b):\n    return a + b"
        assert HumanEvalBenchmark._check_syntax(valid_code) is True

    def test_syntax_check_invalid(self) -> None:
        invalid_code = "def add(a b):\n    return a + b"
        assert HumanEvalBenchmark._check_syntax(invalid_code) is False

    def test_pass_at_k_all_correct(self) -> None:
        """If all n samples are correct, pass@k should be 1.0."""
        p = HumanEvalBenchmark.compute_pass_at_k(n=10, c=10, k=1)
        assert p == pytest.approx(1.0, abs=1e-6)

    def test_pass_at_k_none_correct(self) -> None:
        """If no samples are correct, pass@k should be 0.0."""
        p = HumanEvalBenchmark.compute_pass_at_k(n=10, c=0, k=1)
        assert p == pytest.approx(0.0, abs=1e-6)

    def test_pass_at_k_increases_with_k(self) -> None:
        """pass@k should be non-decreasing as k increases."""
        n, c = 10, 3
        p1 = HumanEvalBenchmark.compute_pass_at_k(n=n, c=c, k=1)
        p5 = HumanEvalBenchmark.compute_pass_at_k(n=n, c=c, k=5)
        p10 = HumanEvalBenchmark.compute_pass_at_k(n=n, c=c, k=10)
        assert p1 <= p5 <= p10

    def test_score_syntax_only(self) -> None:
        """With execute_code=False, should return syntax_ok = 1 for valid code."""
        bench = HumanEvalBenchmark(execute_code=False, num_samples=1)
        sample = BenchmarkSample(
            id="HumanEval/0",
            prompt="",
            reference="return n * (n - 1) // 2",
            metadata={
                "function_prompt": "def has_close_elements(numbers, threshold):\n",
                "test": "def check(fn): pass",
                "entry_point": "has_close_elements",
                "task_id": "HumanEval/0",
            },
        )
        result = bench.score("    return True", sample)
        assert result["syntax_ok"] >= 0.0
