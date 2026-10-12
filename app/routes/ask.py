from fastapi import APIRouter, HTTPException, Request

from app.schemas import AskRequest, AskResponse
from app.services.llm import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMService,
)

router = APIRouter(tags=["assistant"])


@router.post("/ask", response_model=AskResponse)
def ask_question(question: AskRequest, request: Request) -> AskResponse:
    service: LLMService | None = getattr(request.app.state, "llm_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="LLM service is not configured.",
        )

    try:
        result = service.ask(question.question)
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="LLM provider is rate limited. Please try again later.",
        ) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="LLM provider request timed out.",
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=503,
            detail="LLM service is not configured.",
        ) from exc
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="LLM provider request failed.",
        ) from exc

    return AskResponse(
        answer=result.answer,
        provider=result.provider,
        model=result.model,
    )
