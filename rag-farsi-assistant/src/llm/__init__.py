"""LLM provider subpackage: swap Ollama <-> OpenAI-compatible with one line."""
from .base import LLMProvider, ProviderError
from .factory import create_provider
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider

__all__ = ["LLMProvider", "ProviderError", "create_provider", "OllamaProvider", "OpenAIProvider"]
