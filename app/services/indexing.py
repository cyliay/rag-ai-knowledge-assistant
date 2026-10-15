import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, DocumentPage

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
MAX_CHUNK_PAGES = 32
MAX_SERVICE_CHARACTERS = 64_000
MAX_EMBED_BATCH_SIZE = 32
MAX_EMBED_TEXT_LENGTH = 8_000


class EmbeddingServiceError(Exception):
    pass


class EmbeddingServiceUnavailable(EmbeddingServiceError):
    pass


class EmbeddingServiceTimeout(EmbeddingServiceError):
    pass


class IndexingInputError(ValueError):
    pass


class DocumentNotFoundError(LookupError):
    pass


class EmbeddingServiceClient:
    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(30.0, connect=5.0),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def chunk(self, pages: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/chunk", {"pages": pages})

    def embed(self, texts: list[str]) -> dict[str, Any]:
        return self._post("/embed", {"texts": texts})

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise EmbeddingServiceTimeout from exc
        except httpx.RequestError as exc:
            raise EmbeddingServiceUnavailable from exc

        if response.status_code == 503:
            raise EmbeddingServiceUnavailable
        if response.status_code == 504:
            raise EmbeddingServiceTimeout
        if not response.is_success:
            raise EmbeddingServiceError

        try:
            result = response.json()
        except ValueError as exc:
            raise EmbeddingServiceError from exc
        if not isinstance(result, dict):
            raise EmbeddingServiceError
        return result


def _page_batches(
    pages: Sequence[dict[str, Any]],
) -> Iterable[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    batch_characters = 0

    for page in pages:
        text_length = len(page["text"])
        if text_length > MAX_SERVICE_CHARACTERS:
            raise IndexingInputError
        if batch and (
            len(batch) == MAX_CHUNK_PAGES
            or batch_characters + text_length > MAX_SERVICE_CHARACTERS
        ):
            yield batch
            batch = []
            batch_characters = 0
        batch.append(page)
        batch_characters += text_length

    if batch:
        yield batch


def _text_batches(texts: Sequence[str]) -> Iterable[list[str]]:
    batch: list[str] = []
    batch_characters = 0

    for text in texts:
        text_length = len(text)
        if not text.strip() or text_length > MAX_EMBED_TEXT_LENGTH:
            raise IndexingInputError
        if batch and (
            len(batch) == MAX_EMBED_BATCH_SIZE
            or batch_characters + text_length > MAX_SERVICE_CHARACTERS
        ):
            yield batch
            batch = []
            batch_characters = 0
        batch.append(text)
        batch_characters += text_length

    if batch:
        yield batch


def _validated_chunks(
    pages: Sequence[dict[str, Any]],
    document_id: int,
    client: EmbeddingServiceClient,
) -> list[dict[str, Any]]:
    page_texts = {page["page_number"]: page["text"] for page in pages}
    chunks: list[dict[str, Any]] = []

    for page_batch in _page_batches(pages):
        response = client.chunk(page_batch)
        if response.get("model") != EMBEDDING_MODEL:
            raise EmbeddingServiceError
        response_chunks = response.get("chunks")
        if not isinstance(response_chunks, list):
            raise EmbeddingServiceError

        batch_page_numbers = {page["page_number"] for page in page_batch}
        for chunk in response_chunks:
            if not isinstance(chunk, dict):
                raise EmbeddingServiceError
            chunk_document_id = chunk.get("document_id")
            page_number = chunk.get("page_number")
            chunk_index = chunk.get("chunk_index")
            text = chunk.get("text")
            token_count = chunk.get("token_count")
            if (
                type(chunk_document_id) is not int
                or chunk_document_id != document_id
                or type(page_number) is not int
                or page_number not in batch_page_numbers
                or type(chunk_index) is not int
                or chunk_index < 0
                or not isinstance(text, str)
                or not text.strip()
                or text not in page_texts[page_number]
                or type(token_count) is not int
                or token_count < 1
            ):
                raise EmbeddingServiceError
            chunks.append(
                {
                    "document_id": chunk_document_id,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": text,
                    "token_count": token_count,
                }
            )

    chunks.sort(key=lambda item: (item["page_number"], item["chunk_index"]))
    seen: set[tuple[int, int]] = set()
    chunks_by_page: dict[int, list[int]] = defaultdict(list)
    for chunk in chunks:
        location = (chunk["page_number"], chunk["chunk_index"])
        if location in seen:
            raise EmbeddingServiceError
        seen.add(location)
        chunks_by_page[chunk["page_number"]].append(chunk["chunk_index"])

    for page in pages:
        indexes = chunks_by_page.get(page["page_number"], [])
        if bool(page["text"].strip()) != bool(indexes):
            raise EmbeddingServiceError
        if indexes != list(range(len(indexes))):
            raise EmbeddingServiceError
    return chunks


def _validated_embeddings(
    texts: Sequence[str],
    client: EmbeddingServiceClient,
) -> list[list[float]]:
    embeddings: list[list[float]] = []

    for text_batch in _text_batches(texts):
        response = client.embed(text_batch)
        if (
            response.get("model") != EMBEDDING_MODEL
            or response.get("dimensions") != EMBEDDING_DIMENSIONS
        ):
            raise EmbeddingServiceError
        response_embeddings = response.get("embeddings")
        if (
            not isinstance(response_embeddings, list)
            or len(response_embeddings) != len(text_batch)
        ):
            raise EmbeddingServiceError

        for vector in response_embeddings:
            if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
                raise EmbeddingServiceError
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingServiceError
            embeddings.append([float(value) for value in vector])

    return embeddings


def index_document(
    db: Session,
    document_id: int,
    client: EmbeddingServiceClient,
) -> tuple[int, str]:
    document = db.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError

    pages = [
        {
            "document_id": page.document_id,
            "page_number": page.page_number,
            "text": page.text,
        }
        for page in db.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == document_id)
            .order_by(DocumentPage.page_number)
        ).all()
    ]
    db.rollback()

    chunks = _validated_chunks(pages, document_id, client)
    embeddings = _validated_embeddings(
        [chunk["text"] for chunk in chunks],
        client,
    )
    if len(chunks) != len(embeddings):
        raise EmbeddingServiceError

    with db.begin():
        existing_document_id = db.scalar(
            select(Document.id)
            .where(Document.id == document_id)
            .with_for_update()
        )
        if existing_document_id is None:
            raise DocumentNotFoundError

        db.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        db.add_all(
            DocumentChunk(
                document_id=document_id,
                page_number=chunk["page_number"],
                chunk_index=chunk["chunk_index"],
                text=chunk["text"],
                embedding=embedding,
                embedding_model=EMBEDDING_MODEL,
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        )

    return len(chunks), EMBEDDING_MODEL
