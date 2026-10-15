from groq import (
    APIError,
    APITimeoutError,
    Groq,
    RateLimitError,
)

from app.services.llm import (
    LLMAnswer,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)

REQUEST_TIMEOUT_SECONDS = 30.0
MAX_COMPLETION_TOKENS = 1024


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
            raise LLMRateLimitError from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError from exc
        except APIError as exc:
            raise LLMProviderError from exc

        if not response.choices or not response.choices[0].message.content:
            raise LLMProviderError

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
            raise LLMRateLimitError from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError from exc
        except APIError as exc:
            raise LLMProviderError from exc

        if not response.choices or not response.choices[0].message.content:
            raise LLMProviderError

        return LLMAnswer(
            answer=response.choices[0].message.content,
            provider="groq",
            model=self._model,
        )

    def close(self) -> None:
        self._client.close()
