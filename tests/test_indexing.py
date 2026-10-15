import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session

import app.main as main_module
from app.database import Base, get_db
from app.models import Document, DocumentChunk, DocumentPage
from app.services.indexing import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    EmbeddingServiceClient,
    EmbeddingServiceError,
    _validated_embeddings,
)


@pytest.fixture
def indexing_setup(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Engine, dict[str, Any]]]:
    database_url = URL.create(
        "sqlite+pysqlite",
        database=str(tmp_path / "indexing-tests.db"),
    )
    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app = main_module.app
    app.dependency_overrides[get_db] = override_get_db
    service_state: dict[str, Any] = {
        "embed_status": 200,
        "model": EMBEDDING_MODEL,
        "dimensions": EMBEDDING_DIMENSIONS,
        "omit_second_page_chunks": False,
        "calls": [],
    }

    def embedding_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        service_state["calls"].append(request.url.path)
        if request.url.path == "/chunk":
            chunks = [
                {
                    "document_id": page["document_id"],
                    "page_number": page["page_number"],
                    "chunk_index": 0,
                    "text": page["text"],
                    "token_count": 2,
                }
                for page in payload["pages"]
                if page["text"].strip()
                and not (
                    service_state["omit_second_page_chunks"]
                    and page["page_number"] == 2
                )
            ]
            return httpx.Response(
                200,
                json={"model": service_state["model"], "chunks": chunks},
            )
        if service_state["embed_status"] != 200:
            return httpx.Response(service_state["embed_status"])
        return httpx.Response(
            200,
            json={
                "model": service_state["model"],
                "dimensions": service_state["dimensions"],
                "embeddings": [
                    [0.25] * EMBEDDING_DIMENSIONS
                    for _ in payload["texts"]
                ],
            },
        )

    try:
        with TestClient(app) as test_client:
            test_client.app.state.embedding_client = EmbeddingServiceClient(
                "http://embeddings:8001",
                transport=httpx.MockTransport(embedding_handler),
            )
            yield test_client, engine, service_state
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def create_indexable_document(engine: Engine) -> int:
    with Session(engine) as session:
        document = Document(
            title="Historical lecture notes",
            course="MITA 101",
            semester="Fall 2026",
            document_type="notes",
            filename="lecture-notes.pdf",
        )
        session.add(document)
        session.flush()
        session.add_all(
            [
                DocumentPage(
                    document_id=document.id,
                    page_number=1,
                    text="First page source text.",
                ),
                DocumentPage(
                    document_id=document.id,
                    page_number=2,
                    text="Second page source text.",
                ),
            ]
        )
        session.commit()
        return document.id


def read_chunks(engine: Engine, document_id: int) -> list[DocumentChunk]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.page_number, DocumentChunk.chunk_index)
            ).all()
        )


def test_indexing_persists_page_chunks_and_embeddings(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, _ = indexing_setup
    document_id = create_indexable_document(engine)

    response = client.post(f"/documents/{document_id}/index")

    assert response.status_code == 200
    assert response.json() == {
        "document_id": document_id,
        "indexed_chunks": 2,
        "embedding_model": EMBEDDING_MODEL,
    }
    chunks = read_chunks(engine, document_id)
    assert [(chunk.page_number, chunk.chunk_index, chunk.text) for chunk in chunks] == [
        (1, 0, "First page source text."),
        (2, 0, "Second page source text."),
    ]
    assert all(chunk.embedding_model == EMBEDDING_MODEL for chunk in chunks)
    assert all(len(chunk.embedding) == EMBEDDING_DIMENSIONS for chunk in chunks)
    assert all(chunk.embedding == [0.25] * EMBEDDING_DIMENSIONS for chunk in chunks)


def test_reindexing_replaces_chunks_without_duplicates(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, _ = indexing_setup
    document_id = create_indexable_document(engine)

    assert client.post(f"/documents/{document_id}/index").status_code == 200
    assert client.post(f"/documents/{document_id}/index").status_code == 200

    chunks = read_chunks(engine, document_id)
    assert len(chunks) == 2
    assert [(chunk.page_number, chunk.chunk_index) for chunk in chunks] == [
        (1, 0),
        (2, 0),
    ]


def test_embedding_failure_preserves_existing_index(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, service_state = indexing_setup
    document_id = create_indexable_document(engine)
    assert client.post(f"/documents/{document_id}/index").status_code == 200
    previous_chunks = read_chunks(engine, document_id)
    service_state["embed_status"] = 503

    response = client.post(f"/documents/{document_id}/index")

    assert response.status_code == 503
    assert response.json() == {"detail": "Embedding service is unavailable."}
    chunks = read_chunks(engine, document_id)
    assert [
        (chunk.page_number, chunk.chunk_index, chunk.text, chunk.embedding)
        for chunk in chunks
    ] == [
        (chunk.page_number, chunk.chunk_index, chunk.text, chunk.embedding)
        for chunk in previous_chunks
    ]


def test_wrong_embedding_dimensions_do_not_persist_chunks(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, service_state = indexing_setup
    document_id = create_indexable_document(engine)
    service_state["dimensions"] = EMBEDDING_DIMENSIONS - 1

    response = client.post(f"/documents/{document_id}/index")

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Embedding service returned an invalid response."
    }
    assert read_chunks(engine, document_id) == []


def test_wrong_model_identity_does_not_persist_chunks(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, service_state = indexing_setup
    document_id = create_indexable_document(engine)
    service_state["model"] = "unexpected-model"

    response = client.post(f"/documents/{document_id}/index")

    assert response.status_code == 502
    assert read_chunks(engine, document_id) == []


def test_incomplete_chunk_response_preserves_existing_index(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, engine, service_state = indexing_setup
    document_id = create_indexable_document(engine)
    assert client.post(f"/documents/{document_id}/index").status_code == 200
    previous_chunks = read_chunks(engine, document_id)
    service_state["omit_second_page_chunks"] = True

    response = client.post(f"/documents/{document_id}/index")

    assert response.status_code == 502
    chunks = read_chunks(engine, document_id)
    assert [
        (chunk.page_number, chunk.chunk_index, chunk.text)
        for chunk in chunks
    ] == [
        (chunk.page_number, chunk.chunk_index, chunk.text)
        for chunk in previous_chunks
    ]


def test_indexing_missing_document_returns_404(
    indexing_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, _, service_state = indexing_setup

    response = client.post("/documents/999/index")

    assert response.status_code == 404
    assert service_state["calls"] == []


def test_embedding_validator_rejects_non_finite_values() -> None:
    def invalid_embedding_response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "model": EMBEDDING_MODEL,
                    "dimensions": EMBEDDING_DIMENSIONS,
                    "embeddings": [[float("nan")] * EMBEDDING_DIMENSIONS],
                },
                allow_nan=True,
            ).encode(),
            headers={"content-type": "application/json"},
        )

    client = EmbeddingServiceClient(
        "http://embeddings:8001",
        transport=httpx.MockTransport(invalid_embedding_response),
    )
    try:
        with pytest.raises(EmbeddingServiceError):
            _validated_embeddings(["source text"], client)
    finally:
        client.close()
