"""
Custom domain-specific QA benchmark.

Allows practitioners to define and run evaluations on proprietary datasets
in a standardised JSONL format. Supports exact match, F1, ROUGE-L, and
LLM-as-judge scoring modes.

Input format (JSONL, one JSON object per line):
    {"id": "q1", "question": "...", "answer": "...", "context": "..."}

The ``context`` field is optional and used for retrieval-augmented settings.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.benchmarks.base import BaseBenchmark, BenchmarkSample

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Answer the following question concisely and accurately."

CONTEXT_TEMPLATE = (
    "{system}\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

NO_CONTEXT_TEMPLATE = (
    "{system}\n\n"
    "Question: {question}\n"
    "Answer:"
)


class CustomQABenchmark(BaseBenchmark):
    """
    Flexible benchmark for custom QA datasets in JSONL format.

    Supports four scoring modes:
    - ``exact_match``: Case-insensitive string equality.
    - ``f1``: Token-level precision/recall F1 (standard SQuAD metric).
    - ``rouge_l``: ROUGE-L substring match score.
    - ``contains``: Reference answer is contained in prediction.

    Attributes:
        data_path: Path to the JSONL dataset file.
        scoring: Scoring mode.
        use_context: Whether to include the ``context`` field in prompts.

    Example::

        bench = CustomQABenchmark(
            data_path="data/my_domain_qa.jsonl",
            scoring="f1",
            num_samples=50,
        )
    """

    name = "custom_qa"

    VALID_SCORING_MODES = ("exact_match", "f1", "rouge_l", "contains")

    def __init__(
        self,
        data_path: str | Path | None = None,
        data: list[dict[str, Any]] | None = None,
        scoring: str = "f1",
        num_samples: int = -1,
        few_shot: int = 0,
        seed: int = 42,
        use_context: bool = True,
        system_prompt: str | None = None,
    ) -> None:
        """
        Args:
            data_path: Path to JSONL file. Either this or ``data`` must be provided.
            data: In-memory list of QA dicts (alternative to file loading).
            scoring: Scoring mode. One of "exact_match", "f1", "rouge_l", "contains".
            num_samples: Max samples to evaluate (-1 = all).
            few_shot: Number of few-shot examples from the dataset.
            seed: Random seed.
            use_context: Whether to include context in prompts when available.
            system_prompt: Override the default system instruction.
        """
        super().__init__(num_samples=num_samples, few_shot=few_shot, seed=seed)

        if scoring not in self.VALID_SCORING_MODES:
            raise ValueError(
                f"scoring must be one of {self.VALID_SCORING_MODES}, got '{scoring}'"
            )

        self.data_path = Path(data_path) if data_path else None
        self._inline_data = data
        self.scoring_mode = scoring
        self.use_context = use_context
        self._system_prompt = system_prompt or SYSTEM_PROMPT
        self._few_shot_pool: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def load(self) -> list[BenchmarkSample]:
        """
        Load QA pairs from a JSONL file or inline data list.

        Expected JSONL schema::

            {"id": "str", "question": "str", "answer": "str", "context": "str|null"}

        Returns:
            List of :class:`BenchmarkSample`.

        Raises:
            ValueError: If neither ``data_path`` nor inline data is provided.
            FileNotFoundError: If the JSONL file does not exist.
        """
        if self._inline_data is not None:
            raw_data = self._inline_data
        elif self.data_path is not None:
            if not self.data_path.exists():
                raise FileNotFoundError(f"Dataset not found: {self.data_path}")
            raw_data = self._load_jsonl(self.data_path)
        else:
            raise ValueError("Provide either 'data_path' or 'data' to CustomQABenchmark.")

        # Reserve few-shot examples from the beginning
        if self.few_shot > 0:
            self._few_shot_pool = raw_data[: self.few_shot]
            raw_data = raw_data[self.few_shot:]

        samples: list[BenchmarkSample] = []
        for idx, row in enumerate(raw_data):
            sample = BenchmarkSample(
                id=str(row.get("id", idx)),
                prompt="",
                reference=row.get("answer", ""),
                context=row.get("context"),
                metadata={
                    "question": row.get("question", ""),
                    "source": row.get("source", ""),
                    "category": row.get("category", ""),
                },
            )
            sample.prompt = self.format_prompt(sample)
            samples.append(sample)

        logger.info(
            "Loaded %d custom QA samples (scoring=%s).", len(samples), self.scoring_mode
        )
        return samples

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        """Read a JSONL file and return a list of parsed dicts."""
        records = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def format_prompt(self, sample: BenchmarkSample) -> str:
        """
        Construct the QA prompt with optional context and few-shot examples.

        Args:
            sample: A custom QA sample.

        Returns:
            Formatted prompt string.
        """
        question = sample.metadata.get("question", "")
        parts: list[str] = []

        # Few-shot demonstrations
        for ex in self._few_shot_pool:
            ex_question = ex.get("question", "")
            ex_answer = ex.get("answer", "")
            ex_context = ex.get("context", "")

            if self.use_context and ex_context:
                parts.append(
                    CONTEXT_TEMPLATE.format(
                        system=self._system_prompt,
                        context=ex_context,
                        question=ex_question,
                    )
                )
            else:
                parts.append(
                    NO_CONTEXT_TEMPLATE.format(
                        system=self._system_prompt,
                        question=ex_question,
                    )
                )
            parts.append(f"{ex_answer}\n\n")

        # Target question
        if self.use_context and sample.context:
            parts.append(
                CONTEXT_TEMPLATE.format(
                    system=self._system_prompt,
                    context=sample.context,
                    question=question,
                )
            )
        else:
            parts.append(
                NO_CONTEXT_TEMPLATE.format(
                    system=self._system_prompt,
                    question=question,
                )
            )

        return "".join(parts)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        """
        Score a prediction against the reference answer.

        Dispatches to the configured scoring mode.

        Args:
            prediction: Raw model output.
            sample: The evaluated sample.

        Returns:
            Dict of metric name → float score.
        """
        reference = sample.reference if isinstance(sample.reference, str) else sample.reference[0]
        pred_norm = self._normalise(prediction)
        ref_norm = self._normalise(reference)

        if self.scoring_mode == "exact_match":
            score = 1.0 if pred_norm == ref_norm else 0.0
            return {"accuracy": score, "exact_match": score}

        if self.scoring_mode == "f1":
            f1, precision, recall = self._token_f1(pred_norm, ref_norm)
            return {"accuracy": f1, "f1": f1, "precision": precision, "recall": recall}

        if self.scoring_mode == "rouge_l":
            rl = self._rouge_l(pred_norm, ref_norm)
            return {"accuracy": rl, "rouge_l": rl}

        if self.scoring_mode == "contains":
            score = 1.0 if ref_norm in pred_norm else 0.0
            return {"accuracy": score, "contains": score}

        return {"accuracy": 0.0}

    # ------------------------------------------------------------------
    # Metric implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(text: str) -> str:
        """
        Normalise text for scoring: lowercase, strip punctuation, collapse whitespace.

        Follows the SQuAD normalisation convention.

        Args:
            text: Input string.

        Returns:
            Normalised string.
        """
        text = text.lower()
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return " ".join(text.split())

    @staticmethod
    def _token_f1(pred: str, ref: str) -> tuple[float, float, float]:
        """
        Compute token-level F1, precision, and recall (SQuAD-style).

        Args:
            pred: Normalised prediction string.
            ref: Normalised reference string.

        Returns:
            Tuple of (f1, precision, recall).
        """
        pred_tokens = pred.split()
        ref_tokens = ref.split()

        common = set(pred_tokens) & set(ref_tokens)
        num_common = sum(min(pred_tokens.count(t), ref_tokens.count(t)) for t in common)

        if not pred_tokens or not ref_tokens:
            return (1.0, 1.0, 1.0) if pred_tokens == ref_tokens else (0.0, 0.0, 0.0)

        precision = num_common / len(pred_tokens)
        recall = num_common / len(ref_tokens)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return round(f1, 4), round(precision, 4), round(recall, 4)

    @staticmethod
    def _rouge_l(pred: str, ref: str) -> float:
        """
        Compute ROUGE-L using the Longest Common Subsequence (LCS).

        This is a pure Python implementation — no external libraries required.

        Args:
            pred: Normalised prediction string.
            ref: Normalised reference string.

        Returns:
            ROUGE-L F1 score.
        """
        pred_tokens = pred.split()
        ref_tokens = ref.split()

        if not pred_tokens or not ref_tokens:
            return 0.0

        # LCS via dynamic programming
        m, n = len(ref_tokens), len(pred_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref_tokens[i - 1] == pred_tokens[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        lcs_len = dp[m][n]
        precision = lcs_len / n
        recall = lcs_len / m
        if precision + recall == 0:
            return 0.0
        return round(2 * precision * recall / (precision + recall), 4)
