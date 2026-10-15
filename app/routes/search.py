from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import SearchRequest, SearchResponse
from app.services.indexing import (
    EmbeddingServiceClient,
    EmbeddingServiceError,
    EmbeddingServiceTimeout,
    EmbeddingServiceUnavailable,
)
from app.services.retrieval import search_chunks

router = APIRouter(tags=["semantic search"])


@router.post("/search", response_model=SearchResponse)
def semantic_search(
    payload: SearchRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> SearchResponse:
    client: EmbeddingServiceClient | None = getattr(
        request.app.state,
        "embedding_client",
        None,
    )
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding service is not configured.",
        )

    try:
        results = search_chunks(
            db,
            payload.question,
            client,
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

    return SearchResponse(results=results)
