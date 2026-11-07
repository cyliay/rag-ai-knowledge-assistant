import os
from dataclasses import dataclass
from typing import Protocol


class LLMServiceError(Exception):
    pass


class LLMConfigurationError(LLMServiceError):
    pass


class LLMRateLimitError(LLMServiceError):
    pass


class LLMTimeoutError(LLMServiceError):
    pass


class LLMProviderError(LLMServiceError):
    pass


class LLMInvalidOutputError(LLMProviderError):
    pass


@dataclass(frozen=True)
class LLMAnswer:
    answer: str
    provider: str
    model: str


class LLMService(Protocol):
    def ask(self, question: str) -> LLMAnswer: ...

    def ask_with_system_prompt(
        self,
        system_prompt: str,
        question: str,
    ) -> LLMAnswer: ...

    def close(self) -> None: ...


def create_llm_service() -> LLMService:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider != "groq":
        raise LLMConfigurationError("Configured LLM provider is unavailable.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not api_key.strip():
        raise LLMConfigurationError("LLM provider is not configured.")

    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
    if not model:
        raise LLMConfigurationError("LLM model is not configured.")

    from app.services.groq_provider import GroqLLMService

    return GroqLLMService(api_key=api_key, model=model)
