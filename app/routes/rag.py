from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import RagResponse, SearchRequest
from app.services.indexing import (
    EmbeddingServiceClient,
    EmbeddingServiceError,
    EmbeddingServiceTimeout,
    EmbeddingServiceUnavailable,
)
from app.services.llm import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMService,
    LLMTimeoutError,
)
from app.services.rag import generate_rag_answer

router = APIRouter(tags=["RAG"])


@router.post("/ask/rag", response_model=RagResponse)
def ask_with_retrieval(
    payload: SearchRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> RagResponse:
    embedding_client: EmbeddingServiceClient | None = getattr(
        request.app.state,
        "embedding_client",
        None,
    )
    if embedding_client is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding service is not configured.",
        )

    llm_service: LLMService | None = getattr(request.app.state, "llm_service", None)
    try:
        return generate_rag_answer(
            db,
            payload.question,
            embedding_client,
            llm_service,
            document_id=payload.document_id,
            top_k=payload.top_k,
        )
    except EmbeddingServiceTimeout as exc:
        raise HTTPException(
            status_code=504,
            detail="Embedding service request timed out.",
        ) from exc
    except EmbeddingServiceUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Embedding service is unavailable.",
        ) from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(
            status_code=502,
            detail="Embedding service returned an invalid response.",
        ) from exc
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
