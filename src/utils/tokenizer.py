"""
Token counting utilities for multiple model families.

Provides a unified interface for counting tokens across OpenAI, Anthropic,
HuggingFace, and Ollama models.  Accurate token counts are critical for:
- Staying within context limits.
- Estimating API costs.
- Rate limiting by tokens/minute.

Token counting methods:
- OpenAI: tiktoken (cl100k_base for GPT-4, p50k_base for GPT-3)
- Anthropic: anthropic tokenizer via SDK
- HuggingFace: model-specific tokenizer (AutoTokenizer)
- Fallback: word-split approximation (1 token ≈ 0.75 words)
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model family detection
# ---------------------------------------------------------------------------

_TIKTOKEN_MODELS: dict[str, str] = {
    # GPT-4 family
    "gpt-4": "cl100k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-4o": "o200k_base",
    "gpt-3.5-turbo": "cl100k_base",
    "gpt-3.5": "cl100k_base",
    "text-embedding-ada-002": "cl100k_base",
    "text-embedding-3": "cl100k_base",
    # Legacy
    "text-davinci-003": "p50k_base",
    "code-davinci-002": "p50k_base",
}


def _get_tiktoken_encoding(model_id: str) -> str | None:
    """
    Return the tiktoken encoding name for a given model ID.

    Args:
        model_id: Model identifier string.

    Returns:
        Tiktoken encoding name or None if not a tiktoken model.
    """
    model_lower = model_id.lower()
    for pattern, encoding in _TIKTOKEN_MODELS.items():
        if pattern in model_lower:
            return encoding
    # Try tiktoken's own lookup
    return None


# ---------------------------------------------------------------------------
# TokenCounter class
# ---------------------------------------------------------------------------


class TokenCounter:
    """
    Unified token counter that supports multiple model families.

    Caches tokenizer instances to avoid repeated loading overhead.
    Thread-safe for concurrent use.

    Example::

        counter = TokenCounter("gpt-4-turbo")
        n = counter.count("Hello, world!")  # → 4

        counter2 = TokenCounter("meta-llama/Meta-Llama-3-8B")
        n2 = counter2.count("Hello, world!")
    """

    def __init__(self, model_id: str) -> None:
        """
        Args:
            model_id: The model identifier to select the appropriate tokenizer.
        """
        self.model_id = model_id
        self._tokenizer: Any = None
        self._backend: str = self._detect_backend(model_id)

    @staticmethod
    def _detect_backend(model_id: str) -> str:
        """
        Detect the tokenization backend for a model.

        Args:
            model_id: Model identifier.

        Returns:
            Backend name: "tiktoken", "anthropic", "huggingface", or "approx".
        """
        mid = model_id.lower()
        if any(x in mid for x in ("gpt-", "text-embedding", "davinci", "babbage")):
            return "tiktoken"
        if "claude" in mid:
            return "anthropic"
        if "/" in mid or any(
            x in mid for x in ("llama", "mistral", "gemma", "falcon", "phi")
        ):
            return "huggingface"
        return "approx"

    def _load(self) -> None:
        """Lazy-load the tokenizer for the detected backend."""
        if self._tokenizer is not None:
            return

        if self._backend == "tiktoken":
            self._tokenizer = _load_tiktoken(self.model_id)
        elif self._backend == "anthropic":
            self._tokenizer = _load_anthropic_tokenizer()
        elif self._backend == "huggingface":
            self._tokenizer = _load_hf_tokenizer(self.model_id)
        # "approx" → no tokenizer needed

    def count(self, text: str) -> int:
        """
        Count the number of tokens in *text*.

        Args:
            text: Input string.

        Returns:
            Estimated or exact token count.
        """
        self._load()

        if self._backend == "tiktoken" and self._tokenizer is not None:
            return len(self._tokenizer.encode(text))

        if self._backend == "anthropic" and self._tokenizer is not None:
            try:
                return self._tokenizer.count_tokens(text)
            except Exception:
                pass

        if self._backend == "huggingface" and self._tokenizer is not None:
            try:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass

        # Fallback: word-split approximation (≈ 0.75 words per token)
        return approximate_token_count(text)

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        """
        Count tokens for an OpenAI-style messages list.

        Includes per-message overhead tokens (role + separator).
        Based on OpenAI's token counting guide for chat completions.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.

        Returns:
            Estimated total token count.
        """
        # 3 tokens per message for role + framing
        total = 3  # reply priming
        for msg in messages:
            total += 3  # per-message overhead
            total += self.count(msg.get("role", ""))
            total += self.count(msg.get("content", ""))
        return total

    def truncate(self, text: str, max_tokens: int, from_end: bool = False) -> str:
        """
        Truncate *text* to at most *max_tokens* tokens.

        Args:
            text: Input text.
            max_tokens: Maximum allowed token count.
            from_end: If True, keep the end of the text (useful for context).

        Returns:
            Truncated text string.
        """
        self._load()

        if self._backend == "tiktoken" and self._tokenizer is not None:
            tokens = self._tokenizer.encode(text)
            if len(tokens) <= max_tokens:
                return text
            if from_end:
                tokens = tokens[-max_tokens:]
            else:
                tokens = tokens[:max_tokens]
            return self._tokenizer.decode(tokens)

        # Fallback: word-level truncation
        words = text.split()
        # ≈ 1.33 words per token
        max_words = int(max_tokens * 1.33)
        if from_end:
            return " ".join(words[-max_words:])
        return " ".join(words[:max_words])


# ---------------------------------------------------------------------------
# Backend loaders (cached)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _load_tiktoken(model_id: str) -> Any:
    """Load and cache a tiktoken encoding."""
    try:
        import tiktoken

        encoding_name = _get_tiktoken_encoding(model_id)
        if encoding_name:
            return tiktoken.get_encoding(encoding_name)
        try:
            return tiktoken.encoding_for_model(model_id)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        logger.debug("tiktoken not installed; falling back to approximation.")
        return None


@lru_cache(maxsize=1)
def _load_anthropic_tokenizer() -> Any:
    """Load and cache the Anthropic tokenizer (requires anthropic SDK)."""
    try:
        import anthropic

        return anthropic.Anthropic()
    except ImportError:
        logger.debug("anthropic package not installed.")
        return None


@lru_cache(maxsize=8)
def _load_hf_tokenizer(model_id: str) -> Any:
    """Load and cache a HuggingFace AutoTokenizer."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception as e:
        logger.debug("Failed to load HF tokenizer for %s: %s", model_id, e)
        return None


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------


def approximate_token_count(text: str) -> int:
    """
    Approximate token count without any tokenizer.

    Uses the common heuristic: 1 token ≈ 4 characters or 0.75 words.
    Handles code (higher token density) and plain text differently.

    Args:
        text: Input string.

    Returns:
        Estimated token count.
    """
    # Count whitespace-separated words
    word_count = len(text.split())
    # Count punctuation and special characters (each is often a separate token)
    punct_count = len(re.findall(r"[^\w\s]", text))
    # Estimate: words + extra for punctuation
    return int(word_count + punct_count * 0.5)


def count_tokens(text: str, model_id: str = "gpt-4-turbo") -> int:
    """
    Module-level convenience function to count tokens.

    Args:
        text: Input string.
        model_id: Model to use for tokenization.

    Returns:
        Token count.
    """
    return TokenCounter(model_id).count(text)
