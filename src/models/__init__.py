"""Model provider adapters for LLM evaluation."""

from src.models.base import BaseModel, ModelResponse, ModelConfig, ProviderType
from src.models.openai_model import OpenAIModel
from src.models.ollama_model import OllamaModel
from src.models.huggingface_model import HuggingFaceModel


def create_model(provider: str, model_id: str, **kwargs) -> BaseModel:
    """
    Factory function to instantiate a model by provider name.

    Args:
        provider: One of "openai", "anthropic", "ollama", "huggingface".
        model_id: Model identifier (e.g., "gpt-4-turbo", "llama3:8b").
        **kwargs: Additional keyword arguments forwarded to the model constructor.

    Returns:
        An instantiated BaseModel subclass.

    Raises:
        ValueError: If the provider is not recognised.
    """
    registry: dict[str, type[BaseModel]] = {
        "openai": OpenAIModel,
        "anthropic": OpenAIModel,   # reuses OpenAI-compatible client via base_url swap
        "ollama": OllamaModel,
        "huggingface": HuggingFaceModel,
    }
    if provider not in registry:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Supported providers: {list(registry.keys())}"
        )
    return registry[provider](model_id=model_id, **kwargs)


__all__ = [
    "BaseModel",
    "ModelResponse",
    "ModelConfig",
    "ProviderType",
    "OpenAIModel",
    "OllamaModel",
    "HuggingFaceModel",
    "create_model",
]
