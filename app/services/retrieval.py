import math
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.services.indexing import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    EmbeddingServiceClient,
    EmbeddingServiceError,
)


def _question_embedding(
    question: str,
    client: EmbeddingServiceClient,
) -> list[float]:
    response = client.embed([question])
    if (
        response.get("model") != EMBEDDING_MODEL
        or type(response.get("dimensions")) is not int
        or response["dimensions"] != EMBEDDING_DIMENSIONS
    ):
        raise EmbeddingServiceError

    embeddings = response.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != 1:
        raise EmbeddingServiceError

    vector = embeddings[0]
    if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
        raise EmbeddingServiceError
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in vector
    ):
        raise EmbeddingServiceError
    return [float(value) for value in vector]


def search_chunks(
    db: Session,
    question: str,
    client: EmbeddingServiceClient,
    *,
    document_id: int | None,
    top_k: int,
    document_ids: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    query_embedding = _question_embedding(question, client)
    cosine_distance = DocumentChunk.embedding.cosine_distance(query_embedding)
    statement = (
        select(
            DocumentChunk.text,
            DocumentChunk.document_id,
            Document.title.label("document_title"),
            DocumentChunk.page_number,
            DocumentChunk.chunk_index,
            (1.0 - cosine_distance).label("cosine_similarity"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.embedding_model == EMBEDDING_MODEL)
        .order_by(cosine_distance.asc(), DocumentChunk.id.asc())
        .limit(top_k)
    )
    if document_id is not None:
        statement = statement.where(DocumentChunk.document_id == document_id)
    if document_ids is not None:
        statement = statement.where(DocumentChunk.document_id.in_(document_ids))

    rows = db.execute(statement).all()
    return [
        {
            "text": row[0],
            "document_id": row[1],
            "document_title": row[2],
            "page_number": row[3],
            "chunk_index": row[4],
            "cosine_similarity": float(row[5]),
        }
        for row in rows
    ]
