from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.indexing import (
    DocumentNotFoundError,
    EmbeddingServiceClient,
    EmbeddingServiceError,
    EmbeddingServiceTimeout,
    EmbeddingServiceUnavailable,
    IndexingInputError,
    index_document,
)

router = APIRouter(prefix="/documents", tags=["document indexing"])


@router.post("/{document_id}/index")
def index_existing_document(
    document_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, int | str]:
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
        indexed_chunks, model = index_document(db, document_id, client)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found.") from exc
    except IndexingInputError as exc:
        raise HTTPException(
            status_code=422,
            detail="Document text exceeds embedding service limits.",
        ) from exc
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

    return {
        "document_id": document_id,
        "indexed_chunks": indexed_chunks,
        "embedding_model": model,
    }
