"""
Ollama local model adapter.

Communicates with a running Ollama daemon via its REST API using ``aiohttp``.
Supports streaming (consumed but flattened) and non-streaming completions.
All requests are async-native.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import aiohttp
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.models.base import BaseModel, ModelConfig, ModelResponse, ProviderType

logger = logging.getLogger(__name__)


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (aiohttp.ClientConnectionError, asyncio.TimeoutError))


class OllamaModel(BaseModel):
    """
    Adapter for models served through Ollama (llama3, mistral, gemma, etc.).

    Ollama exposes a simple REST API at ``/api/generate`` and ``/api/chat``.
    This adapter uses the ``/api/chat`` endpoint for chat-style models and
    ``/api/generate`` for base/instruct models that expect a raw prompt.

    Attributes:
        base_url: HTTP base URL of the Ollama daemon (default ``http://localhost:11434``).
        config: Model configuration.

    Example::

        model = OllamaModel(model_id="llama3:8b")
        response = await model.generate("Explain backpropagation briefly.")
        print(response.text)
    """

    def __init__(
        self,
        model_id: str = "llama3:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 2,
        system_prompt: str | None = None,
        use_chat_endpoint: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialise the Ollama adapter.

        Args:
            model_id: Ollama model tag (e.g., "llama3:8b", "mistral:7b").
            base_url: URL of the running Ollama service.
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate (``num_predict`` in Ollama).
            timeout: Per-request timeout (seconds).
            max_retries: Retry attempts on connection failures.
            system_prompt: System prompt; prepended as a system message.
            use_chat_endpoint: If True, use ``/api/chat``; else ``/api/generate``.
            **kwargs: Extra options forwarded to Ollama ``options`` block.
        """
        config = ModelConfig(
            model_id=model_id,
            provider=ProviderType.OLLAMA,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            system_prompt=system_prompt,
            extra=kwargs,
        )
        super().__init__(config)
        self.base_url = base_url.rstrip("/")
        self._use_chat = use_chat_endpoint

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_chat_payload(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Build JSON payload for the /api/chat endpoint."""
        messages: list[dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "temperature": kwargs.get("temperature", self.config.temperature),
            "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
        }
        options.update(self.config.extra)

        return {
            "model": self.config.model_id,
            "messages": messages,
            "stream": False,
            "options": options,
        }

    def _build_generate_payload(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Build JSON payload for the /api/generate endpoint."""
        full_prompt = prompt
        if self.config.system_prompt:
            full_prompt = f"{self.config.system_prompt}\n\n{prompt}"

        options: dict[str, Any] = {
            "temperature": kwargs.get("temperature", self.config.temperature),
            "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
        }
        options.update(self.config.extra)

        return {
            "model": self.config.model_id,
            "prompt": full_prompt,
            "stream": False,
            "options": options,
        }

    async def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Fire a POST request to the Ollama daemon.

        Args:
            endpoint: API endpoint path (e.g., "/api/chat").
            payload: JSON-serialisable request body.

        Returns:
            Parsed JSON response dict.

        Raises:
            aiohttp.ClientError: On HTTP / connection errors.
        """
        url = f"{self.base_url}{endpoint}"
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()
                text = await resp.text()
                # Ollama may return newline-delimited JSON even with stream=False
                # Take the last non-empty line
                lines = [ln for ln in text.strip().splitlines() if ln]
                return json.loads(lines[-1])  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    async def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        """
        Generate a response from the local Ollama daemon.

        Args:
            prompt: User-facing input.
            **kwargs: Per-call overrides.

        Returns:
            :class:`ModelResponse` with text, token counts, and latency.
        """

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential(multiplier=2, min=1, max=30),
            reraise=True,
        )
        async def _call() -> dict[str, Any]:
            if self._use_chat:
                return await self._post("/api/chat", self._build_chat_payload(prompt, **kwargs))
            return await self._post("/api/generate", self._build_generate_payload(prompt, **kwargs))

        t0 = self._start_timer()
        raw = await _call()
        latency_ms = self._elapsed_ms(t0)

        if self._use_chat:
            text = raw.get("message", {}).get("content", "")
        else:
            text = raw.get("response", "")

        prompt_tokens = raw.get("prompt_eval_count", 0) or 0
        completion_tokens = raw.get("eval_count", 0) or 0

        return ModelResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            finish_reason="stop" if raw.get("done") else "length",
            raw=raw,
        )

    async def generate_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[ModelResponse]:
        """
        Generate responses for multiple prompts.

        Ollama is typically single-threaded locally; this still fires
        concurrent requests but a semaphore from the runner manages load.

        Args:
            prompts: List of input strings.
            **kwargs: Forwarded to :meth:`generate`.

        Returns:
            List of :class:`ModelResponse` (same order as input).
        """
        tasks = [self.generate(p, **kwargs) for p in prompts]
        return list(await asyncio.gather(*tasks))

    async def list_models(self) -> list[str]:
        """
        Return the list of model tags available in this Ollama instance.

        Returns:
            List of model tag strings (e.g., ["llama3:8b", "mistral:7b"]).
        """
        url = f"{self.base_url}/api/tags"
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as resp:
                resp.raise_for_status()
                data = await resp.json()
        return [m["name"] for m in data.get("models", [])]
