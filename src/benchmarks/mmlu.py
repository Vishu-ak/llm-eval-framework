"""
MMLU (Massive Multitask Language Understanding) benchmark.

Paper: "Measuring Massive Multitask Language Understanding" (Hendrycks et al., 2021)
Dataset: https://huggingface.co/datasets/cais/mmlu

Evaluates model knowledge across 57 academic subjects spanning STEM, humanities,
social sciences, and more. Uses multiple-choice format with answer extraction.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.benchmarks.base import BaseBenchmark, BenchmarkSample

logger = logging.getLogger(__name__)

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history",
    "human_aging", "human_sexuality", "international_law",
    "jurisprudence", "logical_fallacies", "machine_learning",
    "management", "marketing", "medical_genetics", "miscellaneous",
    "moral_disputes", "moral_scenarios", "nutrition", "philosophy",
    "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations",
    "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]

ANSWER_CHOICES = ["A", "B", "C", "D"]

SYSTEM_PROMPT = (
    "The following are multiple choice questions (with answers) about {subject}. "
    "Answer only with the letter corresponding to the correct answer (A, B, C, or D)."
)

FEW_SHOT_TEMPLATE = (
    "Question: {question}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n"
    "Answer: {answer}\n\n"
)

QUESTION_TEMPLATE = (
    "Question: {question}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n"
    "Answer:"
)


class MMLUBenchmark(BaseBenchmark):
    """
    MMLU benchmark: 57-subject multiple choice knowledge evaluation.

    Supports configurable subject filtering and n-shot prompting.

    Attributes:
        subjects: List of subject names to include.
        split: Dataset split ("test", "validation", "dev").
        dataset_name: HuggingFace dataset identifier.

    Example::

        bench = MMLUBenchmark(subjects=["high_school_mathematics"], few_shot=5)
        samples = bench.get_samples()
        # Run model and score
        scores = bench.score("B", samples[0])
    """

    name = "mmlu"

    def __init__(
        self,
        subjects: list[str] | None = None,
        split: str = "test",
        num_samples: int = -1,
        few_shot: int = 5,
        seed: int = 42,
        dataset_name: str = "cais/mmlu",
    ) -> None:
        """
        Args:
            subjects: Subset of MMLU subjects to include (None = all 57).
            split: Dataset split to evaluate on.
            num_samples: Samples to draw per subject (-1 = all).
            few_shot: Number of dev-set demonstrations per subject.
            seed: Random seed for reproducible sampling.
            dataset_name: HuggingFace dataset identifier.
        """
        super().__init__(num_samples=num_samples, few_shot=few_shot, seed=seed)
        self.subjects = subjects or MMLU_SUBJECTS
        self.split = split
        self.dataset_name = dataset_name
        self._few_shot_examples: dict[str, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def load(self) -> list[BenchmarkSample]:
        """
        Stream MMLU from HuggingFace datasets.

        Returns:
            Flat list of :class:`BenchmarkSample` across all configured subjects.
        """
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError(
                "Install the 'datasets' package: pip install datasets"
            ) from e

        samples: list[BenchmarkSample] = []

        for subject in self.subjects:
            logger.info("Loading MMLU subject: %s", subject)
            try:
                dataset = load_dataset(
                    self.dataset_name,
                    subject,
                    split=self.split,
                    trust_remote_code=True,
                )
            except Exception as exc:
                logger.warning("Failed to load MMLU subject %s: %s", subject, exc)
                continue

            # Load few-shot examples from dev split
            if self.few_shot > 0:
                try:
                    dev_data = load_dataset(
                        self.dataset_name,
                        subject,
                        split="dev",
                        trust_remote_code=True,
                    )
                    self._few_shot_examples[subject] = [
                        {
                            "question": r["question"],
                            "A": r["choices"][0],
                            "B": r["choices"][1],
                            "C": r["choices"][2],
                            "D": r["choices"][3],
                            "answer": ANSWER_CHOICES[r["answer"]],
                        }
                        for r in dev_data.select(range(min(self.few_shot, len(dev_data))))
                    ]
                except Exception:
                    self._few_shot_examples[subject] = []

            for idx, row in enumerate(dataset):
                sample = BenchmarkSample(
                    id=f"mmlu_{subject}_{idx}",
                    prompt="",  # filled lazily in format_prompt
                    reference=ANSWER_CHOICES[row["answer"]],
                    metadata={
                        "subject": subject,
                        "question": row["question"],
                        "choices": {
                            "A": row["choices"][0],
                            "B": row["choices"][1],
                            "C": row["choices"][2],
                            "D": row["choices"][3],
                        },
                    },
                )
                sample.prompt = self.format_prompt(sample)
                samples.append(sample)

        logger.info("Loaded %d MMLU samples across %d subjects.", len(samples), len(self.subjects))
        return samples

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def format_prompt(self, sample: BenchmarkSample) -> str:
        """
        Build the full n-shot prompt for a sample.

        Prepends a system instruction and n dev-set demonstrations before
        the target question.

        Args:
            sample: MMLU sample with question + choices in metadata.

        Returns:
            Formatted prompt string.
        """
        subject = sample.metadata.get("subject", "")
        choices = sample.metadata.get("choices", {})
        question = sample.metadata.get("question", "")

        parts: list[str] = [SYSTEM_PROMPT.format(subject=subject.replace("_", " ")), ""]

        # Few-shot demonstrations
        for ex in self._few_shot_examples.get(subject, []):
            parts.append(
                FEW_SHOT_TEMPLATE.format(
                    question=ex["question"],
                    A=ex["A"],
                    B=ex["B"],
                    C=ex["C"],
                    D=ex["D"],
                    answer=ex["answer"],
                )
            )

        # Target question
        parts.append(
            QUESTION_TEMPLATE.format(
                question=question,
                A=choices.get("A", ""),
                B=choices.get("B", ""),
                C=choices.get("C", ""),
                D=choices.get("D", ""),
            )
        )

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        """
        Score a model prediction on an MMLU sample.

        Extracts the first valid answer letter (A/B/C/D) from the model output.

        Args:
            prediction: Raw model output string.
            sample: The evaluated sample.

        Returns:
            Dict with ``"accuracy"`` key (1.0 if correct, 0.0 otherwise).
        """
        extracted = self._extract_answer(prediction)
        is_correct = extracted == sample.reference
        return {
            "accuracy": 1.0 if is_correct else 0.0,
            "predicted": extracted or "?",
            "reference": sample.reference if isinstance(sample.reference, str) else "",
        }

    @staticmethod
    def _extract_answer(text: str) -> str | None:
        """
        Extract a multiple-choice answer letter from model output.

        Handles various formats: "A", "Answer: B", "(C)", "The answer is D."

        Args:
            text: Raw model output.

        Returns:
            Extracted letter or None if no valid letter found.
        """
        text = text.strip()

        # Direct single-letter answer
        if text.upper() in ANSWER_CHOICES:
            return text.upper()

        # Look for "Answer: X" or "The answer is X" pattern
        patterns = [
            r"answer[:\s]+([ABCD])",
            r"\b([ABCD])\b[.\s]*$",
            r"^\s*\(?([ABCD])\)?",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                candidate = match.group(1).upper()
                if candidate in ANSWER_CHOICES:
                    return candidate

        return None
