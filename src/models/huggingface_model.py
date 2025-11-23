"""
HuggingFace Transformers local model adapter.

Loads models from the HuggingFace Hub (or a local checkpoint) using the
``transformers`` library.  Supports 4-bit / 8-bit quantisation via
``bitsandbytes`` for running large models on consumer hardware.

Unlike the API-based adapters, ``generate`` runs synchronously in a thread-pool
executor to avoid blocking the async event loop during inference.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from src.models.base import BaseModel, ModelConfig, ModelResponse, ProviderType

logger = logging.getLogger(__name__)


class HuggingFaceModel(BaseModel):
    """
    Adapter for HuggingFace ``transformers`` causal language models.

    Lazy-loads the model and tokenizer on first call (or eagerly if
    ``eager_load=True``) to avoid importing heavy dependencies at import time.

    Attributes:
        config: Model configuration.
        _pipeline: Lazily-initialised ``transformers.pipeline`` instance.

    Supported quantisation flags (require ``bitsandbytes``):
        - ``load_in_4bit=True`` — 4-bit NF4 quantisation via bitsandbytes.
        - ``load_in_8bit=True`` — LLM.int8() quantisation.

    Example::

        model = HuggingFaceModel(
            model_id="meta-llama/Meta-Llama-3-8B-Instruct",
            load_in_4bit=True,
            device="cuda",
        )
        response = await model.generate("Write a haiku about transformers.")
        print(response.text)
    """

    def __init__(
        self,
        model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        device: str = "auto",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        torch_dtype: str = "bfloat16",
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        timeout: float = 300.0,
        system_prompt: str | None = None,
        eager_load: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialise the HuggingFace adapter.

        Args:
            model_id: HuggingFace model ID or local checkpoint path.
            device: Device string: "auto", "cpu", "cuda", "cuda:0", "mps".
            load_in_8bit: Enable LLM.int8() 8-bit quantisation.
            load_in_4bit: Enable NF4 4-bit quantisation (overrides 8-bit).
            torch_dtype: Torch dtype as string ("bfloat16", "float16", "float32").
            temperature: Sampling temperature (0.0 = greedy).
            max_new_tokens: Maximum tokens to generate per call.
            timeout: Soft timeout; raises after this many seconds.
            system_prompt: System instruction prepended to every prompt.
            eager_load: Load model immediately in ``__init__`` rather than lazily.
            **kwargs: Additional kwargs forwarded to ``transformers.pipeline``.
        """
        config = ModelConfig(
            model_id=model_id,
            provider=ProviderType.HUGGINGFACE,
            temperature=temperature,
            max_tokens=max_new_tokens,
            timeout=timeout,
            system_prompt=system_prompt,
            extra={
                "device": device,
                "load_in_8bit": load_in_8bit,
                "load_in_4bit": load_in_4bit,
                "torch_dtype": torch_dtype,
                **kwargs,
            },
        )
        super().__init__(config)
        self._pipeline: Any = None
        self._tokenizer: Any = None

        if eager_load:
            self._load_model()

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the model and tokenizer from HuggingFace Hub.

        Called automatically on first inference if ``eager_load=False``.
        This is intentionally synchronous — called from a thread-pool executor.
        """
        try:
            import torch
            from transformers import pipeline, AutoTokenizer, BitsAndBytesConfig
        except ImportError as e:
            raise ImportError(
                "Install transformers and torch: pip install transformers torch"
            ) from e

        logger.info("Loading HuggingFace model: %s", self.config.model_id)
        extra = self.config.extra

        # Resolve torch dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(extra.get("torch_dtype", "bfloat16"), torch.bfloat16)

        # Build quantisation config
        quant_config = None
        if extra.get("load_in_4bit"):
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif extra.get("load_in_8bit"):
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config

        device_arg = extra.get("device", "auto")
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)

        self._pipeline = pipeline(
            "text-generation",
            model=self.config.model_id,
            tokenizer=self._tokenizer,
            device_map=device_arg if device_arg == "auto" else None,
            device=None if device_arg == "auto" else device_arg,
            model_kwargs=model_kwargs,
            trust_remote_code=True,
        )
        logger.info("Model loaded successfully.")

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using the model's own tokenizer.

        Falls back to whitespace split if tokenizer is not yet loaded.

        Args:
            text: Input string.

        Returns:
            Number of tokens.
        """
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text))
        return len(text.split())

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _build_messages(self, prompt: str) -> str:
        """
        Apply the model's chat template (if available) or return raw prompt.

        Many instruct models require a specific turn format.  The tokenizer's
        ``apply_chat_template`` method handles this automatically.

        Args:
            prompt: Raw user input.

        Returns:
            Formatted prompt string ready for inference.
        """
        if self._tokenizer is None:
            return prompt

        messages = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Fallback if the model doesn't support chat templates
            return prompt

    def _sync_generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        """
        Synchronous inference — runs in a thread-pool executor.

        Args:
            prompt: Raw user prompt string.
            **kwargs: Per-call overrides.

        Returns:
            :class:`ModelResponse`.
        """
        if self._pipeline is None:
            self._load_model()

        formatted = self._build_messages(prompt)
        temperature = kwargs.get("temperature", self.config.temperature)
        max_new_tokens = kwargs.get("max_tokens", self.config.max_tokens)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "return_full_text": False,
        }
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        t0 = time.perf_counter()
        outputs = self._pipeline(formatted, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        generated_text: str = outputs[0]["generated_text"] if outputs else ""

        prompt_tokens = self.count_tokens(formatted)
        completion_tokens = self.count_tokens(generated_text)

        return ModelResponse(
            text=generated_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            finish_reason="stop",
        )

    # ------------------------------------------------------------------
    # Async interface
    # ------------------------------------------------------------------

    async def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        """
        Async wrapper: runs blocking inference in a thread-pool executor.

        Args:
            prompt: User-facing input string.
            **kwargs: Per-call overrides.

        Returns:
            :class:`ModelResponse`.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_generate, prompt)

    async def generate_batch(
        self,
        prompts: list[str],
        **kwargs: Any,
    ) -> list[ModelResponse]:
        """
        Generate responses for multiple prompts.

        Since local inference is CPU/GPU-bound, prompts are processed
        sequentially to avoid OOM errors on consumer hardware.

        Args:
            prompts: List of input strings.
            **kwargs: Forwarded to :meth:`generate`.

        Returns:
            List of :class:`ModelResponse`.
        """
        results = []
        for p in prompts:
            results.append(await self.generate(p, **kwargs))
        return results
