"""
OpenAI (and Anthropic / any OpenAI-compatible) model adapter.

Uses the official ``openai`` Python SDK with full async support.
Retry logic is handled by ``tenacity`` with exponential back-off.
Token counting uses ``tiktoken`` for accurate prompt/completion accounting.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import tiktoken
from openai import AsyncOpenAI, APITimeoutError, RateLimitError, APIStatusError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
import logging

from src.models.base import BaseModel, ModelConfig, ModelResponse, ProviderType

logger = logging.getLogger(__name__)

# Exceptions that are worth retrying on
_RETRYABLE = (APITimeoutError, RateLimitError)


def _build_retry_decorator(max_attempts: int, backoff_max: float = 60.0):
    """Return a tenacity retry decorator configured for OpenAI errors."""
    return retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=2, min=2, max=backoff_max),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


class OpenAIModel(BaseModel):
    """
    Adapter for OpenAI chat-completion models (and compatible APIs such as
    Anthropic's OpenAI-compatible endpoint).

    Attributes:
        config: Resolved :class:`ModelConfig` for this instance.
        client: Async OpenAI SDK client.
        _enc: tiktoken encoding used for token estimation.

    Example::

        model = OpenAIModel(
            model_id="gpt-4-turbo",
            temperature=0.0,
            max_tokens=512,
        )
        response = await model.generate("What is the capital of France?")
        print(response.text)
    """

    def __init__(
        self,
        model_id: str = "gpt-4-turbo",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 3,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialise the OpenAI adapter.

        Args:
            model_id: OpenAI model identifier (e.g., "gpt-4-turbo").
            api_key: API key; falls back to ``OPENAI_API_KEY`` env var.
            base_url: Override the OpenAI base URL (e.g., for Azure or proxies).
            temperature: Sampling temperature.
            max_tokens: Maximum completion tokens.
            timeout: Per-request HTTP timeout (seconds).
            max_retries: Number of retry attempts on transient errors.
            system_prompt: System-level instruction prepended to every request.
            **kwargs: Additional fields merged into ModelConfig.extra.
        """
        config = ModelConfig(
            model_id=model_id,
            provider=ProviderType.OPENAI,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            system_prompt=system_prompt,
            extra=kwargs,
        )
        super().__init__(config)

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,  # We handle retries ourselves via tenacity
        )

        # tiktoken for accurate token counts
        try:
            self._enc = tiktoken.encoding_for_model(model_id)
        except KeyError:
            self._enc = tiktoken.get_encoding("cl100k_base")

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken (exact for GPT-4 / GPT-3.5 families).

        Args:
            text: Input string.

        Returns:
            Number of tokens in *text*.
        """
        return len(self._enc.encode(text))

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    async def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        """
        Call the OpenAI chat-completion API for a single prompt.

        The method builds a messages list with an optional system turn,
        measures wall-clock latency, and wraps the result in :class:`ModelResponse`.

        Args:
            prompt: User-facing input string.
            **kwargs: Per-call overrides (temperature, max_tokens, etc.).

        Returns:
            :class:`ModelResponse` with text, token counts, and latency.

        Raises:
            openai.APIStatusError: On non-retryable API errors.
        """
        messages = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        call_kwargs: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
        }
        call_kwargs.update(
            {k: v for k, v in kwargs.items() if k not in ("temperature", "max_tokens")}
        )

        retry_dec = _build_retry_decorator(self.config.max_retries)
        wrapped_call = retry_dec(self._raw_generate)
        return await wrapped_call(messages=messages, call_kwargs=call_kwargs)

    async def _raw_generate(
        self,
        messages: list[dict[str, str]],
        call_kwargs: dict[str, Any],
    ) -> ModelResponse:
        """Internal: raw API call, wrapped by retry decorator in :meth:`generate`."""
        t0 = self._start_timer()
        try:
            response = await self.client.chat.completions.create(**call_kwargs)
        except APIStatusError as exc:
            logger.error("OpenAI API error %s: %s", exc.status_code, exc.message)
            raise
        latency_ms = self._elapsed_ms(t0)

        choice = response.choices[0]
        usage = response.usage

        return ModelResponse(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            latency_ms=latency_ms,
            model_id=response.model,
            finish_reason=choice.finish_reason or "stop",
            raw=response,
        )

    async def generate_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[ModelResponse]:
        """
        Generate responses for multiple prompts concurrently.

        Uses ``asyncio.gather`` with all prompts concurrently (caller is
        expected to throttle via the rate limiter in the evaluation runner).

        Args:
            prompts: List of user-facing input strings.
            **kwargs: Per-call overrides forwarded to :meth:`generate`.

        Returns:
            List of :class:`ModelResponse`, one per prompt (preserves order).
        """
        tasks = [self.generate(p, **kwargs) for p in prompts]
        return list(await asyncio.gather(*tasks))
