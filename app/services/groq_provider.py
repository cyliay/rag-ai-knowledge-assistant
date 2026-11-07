import logging
from typing import Any

from groq import (
    APIError,
    APITimeoutError,
    Groq,
    RateLimitError,
)

from app.services.llm import (
    LLMAnswer,
    LLMInvalidOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30.0
MAX_COMPLETION_TOKENS = 1024


def _provider_error_code(error: Exception) -> str | None:
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code[:100]

    body = getattr(error, "body", None)
    if isinstance(body, dict):
        provider_error = body.get("error")
        if isinstance(provider_error, dict):
            body_code = provider_error.get("code")
            if isinstance(body_code, str) and body_code:
                return body_code[:100]
    return None


def _provider_status(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _log_provider_failure(error: Exception) -> None:
    logger.error(
        "Groq API request failed: exception_type=%s status_code=%s provider_error_code=%s",
        type(error).__name__,
        _provider_status(error),
        _provider_error_code(error),
    )


class GroqLLMService:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = Groq(
            api_key=api_key,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )
        self._model = model

    def ask(self, question: str) -> LLMAnswer:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": question}],
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
        except RateLimitError as exc:
            _log_provider_failure(exc)
            raise LLMRateLimitError from exc
        except APITimeoutError as exc:
            _log_provider_failure(exc)
            raise LLMTimeoutError from exc
        except APIError as exc:
            _log_provider_failure(exc)
            raise LLMProviderError from exc

        if not response.choices or not response.choices[0].message.content:
            logger.error("Groq returned invalid model output: reason=empty_content")
            raise LLMInvalidOutputError

        return LLMAnswer(
            answer=response.choices[0].message.content,
            provider="groq",
            model=self._model,
        )

    def ask_with_system_prompt(
        self,
        system_prompt: str,
        question: str,
    ) -> LLMAnswer:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
        except RateLimitError as exc:
            _log_provider_failure(exc)
            raise LLMRateLimitError from exc
        except APITimeoutError as exc:
            _log_provider_failure(exc)
            raise LLMTimeoutError from exc
        except APIError as exc:
            _log_provider_failure(exc)
            raise LLMProviderError from exc

        if not response.choices or not response.choices[0].message.content:
            logger.error("Groq returned invalid model output: reason=empty_content")
            raise LLMInvalidOutputError

        return LLMAnswer(
            answer=response.choices[0].message.content,
            provider="groq",
            model=self._model,
        )

    def close(self) -> None:
        self._client.close()
