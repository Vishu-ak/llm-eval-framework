"""
Factuality scoring via claim decomposition + NLI-based verification.

Pipeline:
    1. Decompose the generated text into atomic claims using sentence splitting.
    2. For each claim, run a cross-encoder NLI model against the source context.
    3. Aggregate: fraction of claims supported (entailed) by the context.

NLI labels (cross-encoder convention):
    0 = contradiction, 1 = neutral, 2 = entailment

Reference:
    Min et al. (2023): "FActScore: Fine-grained Atomic Evaluation of Factual
    Precision in Long Form Text Generation"
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ClaimVerdict:
    """
    Verdict for a single atomic claim.

    Attributes:
        claim: The decomposed atomic claim text.
        label: NLI label ("entailment", "neutral", "contradiction").
        confidence: Probability of the NLI prediction.
        supported: True if label is "entailment" and confidence ≥ threshold.
    """

    claim: str
    label: str = "neutral"
    confidence: float = 0.0
    supported: bool = False


@dataclass
class FactualityResult:
    """
    Factuality assessment for a single (generation, context) pair.

    Attributes:
        claim_verdicts: Per-claim verdicts.
        num_claims: Total number of atomic claims extracted.
        num_supported: Claims labelled as entailment.
        factuality_score: Fraction of supported claims (0.0–1.0).
        metadata: Extra info.
    """

    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)
    num_claims: int = 0
    num_supported: int = 0
    factuality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict."""
        return {
            "num_claims": self.num_claims,
            "num_supported": self.num_supported,
            "factuality_score": round(self.factuality_score, 4),
            "claims": [
                {
                    "claim": v.claim,
                    "label": v.label,
                    "confidence": round(v.confidence, 4),
                    "supported": v.supported,
                }
                for v in self.claim_verdicts
            ],
        }


# ---------------------------------------------------------------------------
# Claim splitter
# ---------------------------------------------------------------------------


class ClaimSplitter:
    """
    Decompose text into atomic claims using sentence boundary detection.

    Uses spaCy if available; falls back to a regex-based sentence splitter.
    Each sentence is treated as an atomic claim for NLI verification.

    For more fine-grained decomposition (sub-sentence claims), a dedicated
    claim decomposition model (e.g., a T5 fine-tuned on ANLI) can be swapped in.
    """

    def __init__(self, use_spacy: bool = True, min_length: int = 5) -> None:
        """
        Args:
            use_spacy: Attempt to use spaCy ``en_core_web_sm`` for sentence splitting.
            min_length: Minimum word count for a segment to qualify as a claim.
        """
        self.use_spacy = use_spacy
        self.min_length = min_length
        self._nlp: Any = None

    def _load_spacy(self) -> bool:
        """Attempt to load spaCy. Returns True if successful."""
        if self._nlp is not None:
            return True
        try:
            import spacy

            self._nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            return True
        except Exception:
            return False

    def split(self, text: str) -> list[str]:
        """
        Split *text* into a list of atomic claim strings.

        Args:
            text: A paragraph or generated answer.

        Returns:
            List of claim strings (sentences), filtered by minimum length.
        """
        if self.use_spacy and self._load_spacy():
            doc = self._nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents]
        else:
            sentences = self._regex_split(text)

        return [
            s for s in sentences
            if len(s.split()) >= self.min_length and len(s.strip()) > 0
        ]

    @staticmethod
    def _regex_split(text: str) -> list[str]:
        """
        Simple regex-based sentence splitter.

        Splits on ". ", "! ", "? " boundaries, handling common abbreviations.

        Args:
            text: Input text.

        Returns:
            List of sentences.
        """
        # Preserve abbreviations like "U.S.", "Dr.", "et al."
        text = re.sub(r"(\b(?:Mr|Mrs|Dr|Prof|Sr|Jr|vs|etc|al|Fig|No)\.)(\s)", r"\1<STOP>\2", text)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.replace("<STOP>", ".").strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# NLI-based factuality scorer
# ---------------------------------------------------------------------------


class FactualityScorer:
    """
    NLI-based factuality scorer using a cross-encoder model.

    Each atomic claim is checked against the provided context (e.g., a Wikipedia
    passage) using a cross-encoder NLI model.  The factuality score is the
    fraction of claims that are entailed by the context.

    Default model: ``cross-encoder/nli-deberta-v3-base`` — a fast, accurate
    DeBERTa-based cross-encoder fine-tuned on Multi-NLI.

    Example::

        scorer = FactualityScorer()
        result = scorer.score(
            generation="Paris is the capital of France. It has 2 million residents.",
            context="Paris is the capital and most populous city of France.",
        )
        print(result.factuality_score)  # ~0.5 (first claim entailed, second neutral)
    """

    LABEL_MAP = {0: "contradiction", 1: "neutral", 2: "entailment"}

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        entailment_threshold: float = 0.7,
        batch_size: int = 16,
        use_spacy: bool = True,
        min_claim_length: int = 5,
    ) -> None:
        """
        Args:
            model_name: HuggingFace cross-encoder model identifier.
            entailment_threshold: Minimum entailment probability to mark as supported.
            batch_size: NLI inference batch size.
            use_spacy: Use spaCy for sentence splitting.
            min_claim_length: Minimum token count for a claim to be scored.
        """
        self.model_name = model_name
        self.threshold = entailment_threshold
        self.batch_size = batch_size
        self._splitter = ClaimSplitter(use_spacy=use_spacy, min_length=min_claim_length)
        self._model: Any = None

    def _load_model(self) -> None:
        """Lazy-load the cross-encoder NLI model from HuggingFace."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading NLI model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, num_labels=3)
            logger.info("NLI model loaded.")
        except ImportError as e:
            raise ImportError(
                "Install sentence-transformers: pip install sentence-transformers"
            ) from e

    def score(self, generation: str, context: str) -> FactualityResult:
        """
        Score the factuality of *generation* against *context*.

        Args:
            generation: Model-generated text to verify.
            context: Reference context (e.g., Wikipedia passage, retrieved doc).

        Returns:
            :class:`FactualityResult` with per-claim verdicts and overall score.
        """
        self._load_model()
        claims = self._splitter.split(generation)

        if not claims:
            return FactualityResult(
                num_claims=0,
                factuality_score=1.0,  # Nothing to contradict
                metadata={"note": "no_claims_extracted"},
            )

        # Batch NLI inference
        pairs = [(context, claim) for claim in claims]
        verdicts = self._run_nli_batch(pairs, claims)

        num_supported = sum(1 for v in verdicts if v.supported)
        factuality_score = num_supported / len(verdicts) if verdicts else 0.0

        return FactualityResult(
            claim_verdicts=verdicts,
            num_claims=len(claims),
            num_supported=num_supported,
            factuality_score=round(factuality_score, 4),
        )

    def score_batch(
        self,
        generations: list[str],
        contexts: list[str],
    ) -> list[FactualityResult]:
        """
        Score factuality for multiple (generation, context) pairs.

        Args:
            generations: List of model-generated texts.
            contexts: Corresponding reference contexts.

        Returns:
            List of :class:`FactualityResult`.
        """
        return [self.score(g, c) for g, c in zip(generations, contexts)]

    def _run_nli_batch(
        self,
        pairs: list[tuple[str, str]],
        claims: list[str],
    ) -> list[ClaimVerdict]:
        """
        Run NLI cross-encoder on batched (premise, hypothesis) pairs.

        Args:
            pairs: List of (context, claim) string tuples.
            claims: Original claim strings (for result labelling).

        Returns:
            List of :class:`ClaimVerdict` with NLI labels and confidences.
        """
        import numpy as np

        verdicts: list[ClaimVerdict] = []

        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            batch_claims = claims[i : i + self.batch_size]

            try:
                # Cross-encoder returns (batch, 3) logits
                logits = self._model.predict(batch, apply_softmax=True)
                if logits.ndim == 1:
                    logits = logits[np.newaxis, :]

                for claim, probs in zip(batch_claims, logits):
                    label_idx = int(np.argmax(probs))
                    label = self.LABEL_MAP.get(label_idx, "neutral")
                    confidence = float(probs[label_idx])
                    supported = label == "entailment" and confidence >= self.threshold

                    verdicts.append(
                        ClaimVerdict(
                            claim=claim,
                            label=label,
                            confidence=confidence,
                            supported=supported,
                        )
                    )
            except Exception as exc:
                logger.warning("NLI batch inference failed: %s", exc)
                for claim in batch_claims:
                    verdicts.append(ClaimVerdict(claim=claim, label="neutral", confidence=0.0))

        return verdicts

    def aggregate_scores(
        self, results: list[FactualityResult]
    ) -> dict[str, float]:
        """
        Aggregate a list of :class:`FactualityResult` into summary statistics.

        Args:
            results: Per-sample factuality results.

        Returns:
            Dict with mean/std factuality scores and claim-level statistics.
        """
        if not results:
            return {}

        scores = [r.factuality_score for r in results]
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        std_score = variance ** 0.5

        total_claims = sum(r.num_claims for r in results)
        total_supported = sum(r.num_supported for r in results)

        return {
            "factuality_mean": round(mean_score, 4),
            "factuality_std": round(std_score, 4),
            "factuality_min": round(min(scores), 4),
            "factuality_max": round(max(scores), 4),
            "total_claims": total_claims,
            "total_supported": total_supported,
            "claim_support_rate": round(total_supported / total_claims, 4) if total_claims else 0.0,
        }
