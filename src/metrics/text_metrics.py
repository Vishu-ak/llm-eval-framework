"""
Text quality metrics: BLEU, ROUGE, METEOR, and BERTScore.

BLEU and ROUGE are implemented from scratch to demonstrate algorithmic
understanding, while BERTScore optionally delegates to the ``bert_score``
library for GPU-accelerated semantic similarity.

References:
    - Papineni et al. (2002): "BLEU: a Method for Automatic Evaluation of MT"
    - Lin (2004): "ROUGE: A Package for Automatic Evaluation of Summaries"
    - Zhang et al. (2020): "BERTScore: Evaluating Text Generation with BERT"
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TextScores:
    """Container for all computed text quality scores."""

    bleu_1: float = 0.0
    bleu_2: float = 0.0
    bleu_3: float = 0.0
    bleu_4: float = 0.0
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    rouge_l: float = 0.0
    meteor: float = 0.0
    bertscore_f1: float = 0.0
    bertscore_precision: float = 0.0
    bertscore_recall: float = 0.0
    extras: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, float]:
        """Serialise all scores to a flat dict."""
        d = {
            "bleu_1": self.bleu_1,
            "bleu_2": self.bleu_2,
            "bleu_3": self.bleu_3,
            "bleu_4": self.bleu_4,
            "rouge_1": self.rouge_1,
            "rouge_2": self.rouge_2,
            "rouge_l": self.rouge_l,
            "meteor": self.meteor,
        }
        if self.bertscore_f1 > 0:
            d.update(
                {
                    "bertscore_f1": self.bertscore_f1,
                    "bertscore_precision": self.bertscore_precision,
                    "bertscore_recall": self.bertscore_recall,
                }
            )
        d.update(self.extras)
        return d


# ---------------------------------------------------------------------------
# BLEU scorer — from scratch
# ---------------------------------------------------------------------------


class BLEUScorer:
    """
    BLEU (Bilingual Evaluation Understudy) scorer, implemented from scratch.

    Computes corpus-level BLEU-1 through BLEU-4 using:
    1. Modified n-gram precision with clipping.
    2. Brevity penalty to discourage short outputs.

    The implementation follows Papineni et al. (2002) exactly.

    Example::

        scorer = BLEUScorer(max_n=4)
        scores = scorer.corpus_bleu(
            predictions=["the cat sat on the mat"],
            references=[["the cat is on the mat"]],
        )
    """

    def __init__(self, max_n: int = 4) -> None:
        """
        Args:
            max_n: Maximum n-gram order (compute BLEU-1 through BLEU-n).
        """
        self.max_n = max_n

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def corpus_bleu(
        self,
        predictions: list[str],
        references: list[list[str]],
    ) -> dict[str, float]:
        """
        Compute corpus-level BLEU scores.

        Args:
            predictions: List of generated texts (one per sample).
            references: List of reference texts per sample.
                        Each element is a list of one or more reference strings.

        Returns:
            Dict mapping "bleu_1" … "bleu_{max_n}" to float scores.
        """
        # Accumulate counts across all sentence pairs
        clipped_counts: list[Counter[tuple[str, ...]]] = [
            Counter() for _ in range(self.max_n)
        ]
        total_counts: list[int] = [0] * self.max_n
        hyp_len = 0
        ref_len = 0

        for hyp, refs in zip(predictions, references):
            hyp_tokens = self._tokenize(hyp)
            ref_token_lists = [self._tokenize(r) for r in refs]

            hyp_len += len(hyp_tokens)
            ref_len += self._closest_ref_len(hyp_tokens, ref_token_lists)

            for n in range(1, self.max_n + 1):
                clipped, total = self._modified_precision(hyp_tokens, ref_token_lists, n)
                clipped_counts[n - 1] += clipped
                total_counts[n - 1] += total

        # Compute BLEU-n for each n
        scores: dict[str, float] = {}
        log_bleu_accum = 0.0
        for n in range(1, self.max_n + 1):
            total = total_counts[n - 1]
            clipped_sum = sum(clipped_counts[n - 1].values())
            precision = clipped_sum / total if total > 0 else 0.0

            if precision == 0:
                scores[f"bleu_{n}"] = 0.0
                # If any n-gram precision is 0, higher BLEU scores are also 0
                for m in range(n + 1, self.max_n + 1):
                    scores[f"bleu_{m}"] = 0.0
                break

            log_bleu_accum += (1.0 / n) * math.log(precision)
            bp = self._brevity_penalty(hyp_len, ref_len)
            scores[f"bleu_{n}"] = round(bp * math.exp(log_bleu_accum), 4)

        return scores

    def sentence_bleu(self, prediction: str, references: list[str]) -> dict[str, float]:
        """
        Compute sentence-level BLEU.

        Note: Sentence-level BLEU is noisy; prefer corpus-level when possible.

        Args:
            prediction: Generated text.
            references: One or more reference strings.

        Returns:
            Dict of "bleu_1" … "bleu_{max_n}".
        """
        return self.corpus_bleu([prediction], [references])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase and split on whitespace / punctuation."""
        text = text.lower()
        tokens = re.findall(r"\b\w+\b", text)
        return tokens

    @staticmethod
    def _get_ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
        """Return a Counter of all n-grams in *tokens*."""
        return Counter(
            tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
        )

    def _modified_precision(
        self,
        hyp: list[str],
        refs: list[list[str]],
        n: int,
    ) -> tuple[Counter[tuple[str, ...]], int]:
        """
        Compute modified n-gram precision with clipping.

        For each n-gram in the hypothesis, the maximum count is clipped
        to the maximum count of that n-gram across all references.

        Args:
            hyp: Hypothesis token list.
            refs: List of reference token lists.
            n: N-gram order.

        Returns:
            (clipped_counts, total_hyp_ngrams)
        """
        hyp_ngrams = self._get_ngrams(hyp, n)
        if not hyp_ngrams:
            return Counter(), 0

        max_ref_counts: Counter[tuple[str, ...]] = Counter()
        for ref in refs:
            ref_ngrams = self._get_ngrams(ref, n)
            for ngram, count in ref_ngrams.items():
                max_ref_counts[ngram] = max(max_ref_counts[ngram], count)

        clipped = Counter(
            {ngram: min(count, max_ref_counts[ngram]) for ngram, count in hyp_ngrams.items()}
        )
        total = sum(hyp_ngrams.values())
        return clipped, total

    @staticmethod
    def _closest_ref_len(hyp: list[str], refs: list[list[str]]) -> int:
        """Return the reference length closest in length to the hypothesis."""
        hyp_len = len(hyp)
        return min(
            (len(ref) for ref in refs),
            key=lambda ref_len: (abs(ref_len - hyp_len), ref_len),
        )

    @staticmethod
    def _brevity_penalty(hyp_len: int, ref_len: int) -> float:
        """Compute the brevity penalty: exp(min(0, 1 - ref_len/hyp_len))."""
        if hyp_len == 0:
            return 0.0
        if hyp_len >= ref_len:
            return 1.0
        return math.exp(1 - ref_len / hyp_len)


# ---------------------------------------------------------------------------
# ROUGE scorer — from scratch
# ---------------------------------------------------------------------------


class ROUGEScorer:
    """
    ROUGE (Recall-Oriented Understudy for Gisting Evaluation) from scratch.

    Implements ROUGE-1, ROUGE-2, and ROUGE-L.

    ROUGE-1/2 use n-gram overlap (precision, recall, F1).
    ROUGE-L uses the Longest Common Subsequence (LCS) over tokens.

    Example::

        scorer = ROUGEScorer()
        scores = scorer.score(
            prediction="The cat sat on the mat",
            reference="The cat is on the mat",
        )
        print(scores["rouge_l"])  # ~0.83
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, prediction: str, reference: str) -> dict[str, float]:
        """
        Compute ROUGE-1, ROUGE-2, and ROUGE-L for a single pair.

        Args:
            prediction: Generated text.
            reference: Reference text.

        Returns:
            Dict with keys "rouge_1", "rouge_2", "rouge_l"
            (each is the F1 value), plus "_p" / "_r" variants.
        """
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)

        r1 = self._ngram_score(pred_tokens, ref_tokens, n=1)
        r2 = self._ngram_score(pred_tokens, ref_tokens, n=2)
        rl = self._lcs_score(pred_tokens, ref_tokens)

        return {
            "rouge_1": r1["f1"],
            "rouge_1_p": r1["precision"],
            "rouge_1_r": r1["recall"],
            "rouge_2": r2["f1"],
            "rouge_2_p": r2["precision"],
            "rouge_2_r": r2["recall"],
            "rouge_l": rl["f1"],
            "rouge_l_p": rl["precision"],
            "rouge_l_r": rl["recall"],
        }

    def corpus_score(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict[str, float]:
        """
        Compute macro-averaged ROUGE scores over a corpus.

        Args:
            predictions: List of generated texts.
            references: Corresponding reference texts.

        Returns:
            Dict of averaged ROUGE scores.
        """
        all_scores: list[dict[str, float]] = [
            self.score(p, r) for p, r in zip(predictions, references)
        ]
        keys = all_scores[0].keys() if all_scores else []
        return {k: round(sum(s[k] for s in all_scores) / len(all_scores), 4) for k in keys}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    @staticmethod
    def _get_ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
        return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))

    def _ngram_score(
        self, pred: list[str], ref: list[str], n: int
    ) -> dict[str, float]:
        """Compute n-gram overlap precision, recall, and F1."""
        pred_ngrams = self._get_ngrams(pred, n)
        ref_ngrams = self._get_ngrams(ref, n)

        if not pred_ngrams or not ref_ngrams:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        overlap = sum((pred_ngrams & ref_ngrams).values())
        precision = overlap / sum(pred_ngrams.values())
        recall = overlap / sum(ref_ngrams.values())
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    def _lcs_score(
        self, pred: list[str], ref: list[str]
    ) -> dict[str, float]:
        """Compute LCS-based ROUGE-L precision, recall, and F1."""
        lcs_len = self._lcs_length(pred, ref)

        if not pred or not ref:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        precision = lcs_len / len(pred)
        recall = lcs_len / len(ref)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    @staticmethod
    def _lcs_length(x: list[str], y: list[str]) -> int:
        """
        Compute the Longest Common Subsequence length via dynamic programming.

        Time complexity: O(m * n); Space: O(min(m, n)) with rolling array.

        Args:
            x: First token list.
            y: Second token list.

        Returns:
            Length of the LCS.
        """
        m, n = len(x), len(y)
        if m < n:
            x, y = y, x
            m, n = n, m

        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if x[i - 1] == y[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(curr[j - 1], prev[j])
            prev = curr
        return prev[n]


# ---------------------------------------------------------------------------
# Combined TextMetrics facade
# ---------------------------------------------------------------------------


class TextMetrics:
    """
    Facade that computes all text quality metrics in a single call.

    Combines BLEU, ROUGE, METEOR (via NLTK), and optionally BERTScore.

    Example::

        tm = TextMetrics(use_bertscore=True)
        scores = tm.compute(
            prediction="A cat sat on a mat.",
            reference="The cat sat on the mat.",
        )
        print(scores.to_dict())
    """

    def __init__(
        self,
        use_bertscore: bool = False,
        bertscore_model: str = "microsoft/deberta-xlarge-mnli",
        bertscore_lang: str = "en",
        max_bleu_n: int = 4,
    ) -> None:
        """
        Args:
            use_bertscore: Whether to compute BERTScore (requires ``bert_score``).
            bertscore_model: Model used by BERTScore for embedding.
            bertscore_lang: Language identifier for BERTScore.
            max_bleu_n: Maximum BLEU n-gram order.
        """
        self._bleu = BLEUScorer(max_n=max_bleu_n)
        self._rouge = ROUGEScorer()
        self.use_bertscore = use_bertscore
        self.bertscore_model = bertscore_model
        self.bertscore_lang = bertscore_lang
        self._nltk_ready = False

    def _ensure_nltk(self) -> None:
        """Download NLTK wordnet data needed for METEOR, once."""
        if not self._nltk_ready:
            try:
                import nltk

                for pkg in ("wordnet", "punkt", "averaged_perceptron_tagger", "omw-1.4"):
                    try:
                        nltk.download(pkg, quiet=True)
                    except Exception:
                        pass
                self._nltk_ready = True
            except ImportError:
                pass

    def compute(
        self,
        prediction: str,
        reference: str | list[str],
    ) -> TextScores:
        """
        Compute all text quality metrics for a single prediction/reference pair.

        Args:
            prediction: Generated text.
            reference: One or more reference strings.

        Returns:
            :class:`TextScores` with all computed values.
        """
        refs = [reference] if isinstance(reference, str) else reference
        primary_ref = refs[0]

        bleu = self._bleu.sentence_bleu(prediction, refs)
        rouge = self._rouge.score(prediction, primary_ref)
        meteor = self._compute_meteor(prediction, primary_ref)
        bs_f1, bs_p, bs_r = 0.0, 0.0, 0.0

        if self.use_bertscore:
            bs_f1, bs_p, bs_r = self._compute_bertscore([prediction], [primary_ref])

        return TextScores(
            bleu_1=bleu.get("bleu_1", 0.0),
            bleu_2=bleu.get("bleu_2", 0.0),
            bleu_3=bleu.get("bleu_3", 0.0),
            bleu_4=bleu.get("bleu_4", 0.0),
            rouge_1=rouge.get("rouge_1", 0.0),
            rouge_2=rouge.get("rouge_2", 0.0),
            rouge_l=rouge.get("rouge_l", 0.0),
            meteor=meteor,
            bertscore_f1=bs_f1,
            bertscore_precision=bs_p,
            bertscore_recall=bs_r,
        )

    def compute_corpus(
        self,
        predictions: list[str],
        references: list[str | list[str]],
    ) -> TextScores:
        """
        Compute corpus-level text quality scores.

        Args:
            predictions: List of generated texts.
            references: List of references (each may be str or list[str]).

        Returns:
            Macro-averaged :class:`TextScores`.
        """
        per_sample = [self.compute(p, r) for p, r in zip(predictions, references)]
        if not per_sample:
            return TextScores()

        def mean(attr: str) -> float:
            vals = [getattr(s, attr) for s in per_sample]
            return round(sum(vals) / len(vals), 4)

        return TextScores(
            bleu_1=mean("bleu_1"),
            bleu_2=mean("bleu_2"),
            bleu_3=mean("bleu_3"),
            bleu_4=mean("bleu_4"),
            rouge_1=mean("rouge_1"),
            rouge_2=mean("rouge_2"),
            rouge_l=mean("rouge_l"),
            meteor=mean("meteor"),
            bertscore_f1=mean("bertscore_f1"),
            bertscore_precision=mean("bertscore_precision"),
            bertscore_recall=mean("bertscore_recall"),
        )

    def _compute_meteor(self, pred: str, ref: str) -> float:
        """Compute METEOR via NLTK (best-effort; returns 0.0 if unavailable)."""
        self._ensure_nltk()
        try:
            from nltk.translate.meteor_score import meteor_score
            from nltk.tokenize import word_tokenize

            return round(
                float(
                    meteor_score(
                        [word_tokenize(ref)],
                        word_tokenize(pred),
                    )
                ),
                4,
            )
        except Exception:
            return 0.0

    def _compute_bertscore(
        self, preds: list[str], refs: list[str]
    ) -> tuple[float, float, float]:
        """Compute BERTScore F1, precision, recall (delegates to bert_score lib)."""
        try:
            from bert_score import score as bs_score

            P, R, F = bs_score(
                preds,
                refs,
                model_type=self.bertscore_model,
                lang=self.bertscore_lang,
                verbose=False,
            )
            f1 = float(F.mean().item())
            p = float(P.mean().item())
            r = float(R.mean().item())
            return round(f1, 4), round(p, 4), round(r, 4)
        except ImportError:
            logger.warning("bert_score not installed. Skipping BERTScore.")
            return 0.0, 0.0, 0.0
        except Exception as exc:
            logger.warning("BERTScore computation failed: %s", exc)
            return 0.0, 0.0, 0.0
