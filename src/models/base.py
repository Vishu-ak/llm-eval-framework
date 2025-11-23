"""
Abstract base class for all LLM model adapters.

Every provider (OpenAI, Anthropic, Ollama, HuggingFace) must subclass
``BaseModel`` and implement the ``generate`` / ``generate_batch`` coroutines.
The base class handles common concerns: timing, token counting hooks, and
structured response wrapping.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel as PydanticBase, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ProviderType(str, Enum):
    """Supported model provider backends."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class ModelConfig(PydanticBase):
    """
    Pydantic config for a model instance.

    Attributes:
        model_id: Provider-specific model identifier.
        provider: Backend provider enum value.
        temperature: Sampling temperature (0.0 = greedy/deterministic).
        max_tokens: Maximum number of tokens to generate.
        timeout: Per-request timeout in seconds.
        max_retries: Maximum number of retry attempts on transient errors.
        system_prompt: Optional system/instruction prompt prepended to every call.
        extra: Additional provider-specific parameters.
    """

    model_id: str
    provider: ProviderType = ProviderType.OPENAI
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    timeout: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    system_prompt: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ModelResponse:
    """
    Structured response returned by any model adapter.

    Attributes:
        text: The generated text content.
        prompt_tokens: Number of tokens in the input prompt.
        completion_tokens: Number of tokens in the generated output.
        total_tokens: Total tokens consumed (prompt + completion).
        latency_ms: Wall-clock latency for the API call in milliseconds.
        model_id: Identifier of the model that produced this response.
        finish_reason: Reason the model stopped generating ("stop", "length", etc.).
        raw: Raw provider response object, for debugging.
        metadata: Arbitrary key-value pairs for additional context.
    """

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model_id: str = ""
    finish_reason: str = "stop"
    raw: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        """Completion tokens generated per second."""
        if self.latency_ms <= 0:
            return 0.0
        return self.completion_tokens / (self.latency_ms / 1000.0)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class BaseModel(ABC):
    """
    Abstract interface that all LLM provider adapters must implement.

    Subclasses are expected to:
    - Accept a ``ModelConfig`` (or its kwargs) in ``__init__``.
    - Implement :meth:`generate` and :meth:`generate_batch` as ``async`` methods.
    - Optionally override :meth:`count_tokens` for accurate token accounting.

    The provided ``_timed_generate`` helper wraps raw provider calls with
    automatic latency measurement and ``ModelResponse`` construction.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Abstract methods — providers must implement these
    # ------------------------------------------------------------------

    @abstractmethod
    async def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        """
        Generate a single response for *prompt*.

        Args:
            prompt: The user-facing input string.
            **kwargs: Optional per-call overrides (temperature, max_tokens, etc.).

        Returns:
            A :class:`ModelResponse` with filled token counts and latency.
        """
        ...

    @abstractmethod
    async def generate_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[ModelResponse]:
        """
        Generate responses for a list of prompts.

        Implementations may parallelise calls up to the configured concurrency.

        Args:
            prompts: List of input strings.
            **kwargs: Optional per-call overrides applied to every prompt.

        Returns:
            List of :class:`ModelResponse` objects, one per prompt (same order).
        """
        ...

    # ------------------------------------------------------------------
    # Optional override
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for *text*.

        Defaults to a naive whitespace-split approximation. Subclasses
        should override with provider-specific tokenisers.

        Args:
            text: Input string to count tokens for.

        Returns:
            Estimated number of tokens.
        """
        return len(text.split())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _start_timer() -> float:
        """Return current high-resolution time."""
        return time.perf_counter()

    @staticmethod
    def _elapsed_ms(start: float) -> float:
        """Compute elapsed milliseconds since *start*."""
        return (time.perf_counter() - start) * 1000.0

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model_id={self.config.model_id!r}, "
            f"provider={self.config.provider.value!r})"
        )
