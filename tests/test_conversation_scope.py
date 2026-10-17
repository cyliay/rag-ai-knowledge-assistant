from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

import app.main as main_module
from app.database import Base, get_db
from app.models import Document, DocumentChunk
from app.services import conversational_rag
from app.services.indexing import EMBEDDING_MODEL
from app.services.llm import LLMAnswer, LLMProviderError


class FakeScopedLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.error: Exception | None = None

    def ask(self, question: str) -> LLMAnswer:
        raise AssertionError("Conversational RAG must use system prompts.")

    def ask_with_system_prompt(self, system_prompt: str, question: str) -> LLMAnswer:
        self.calls.append((system_prompt, question))
        if self.error is not None:
            raise self.error
        return LLMAnswer("Grounded answer [S2].", "fake", "fake-model")

    def close(self) -> None:
        return None


class FakeEmbeddingClient:
    def close(self) -> None:
        return None


@pytest.fixture
def scope_setup(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Any, dict[str, int]]]:
    engine = create_engine(
        URL.create("sqlite+pysqlite", database=str(tmp_path / "scope.db")),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    with Session(engine) as session:
        indexed = Document(
            title="Indexed notes",
            course="MITA 101",
            semester="Fall 2026",
            document_type="notes",
            filename="indexed.pdf",
        )
        second_indexed = Document(
            title="Second notes",
            course="MITA 101",
            semester="Fall 2026",
            document_type="notes",
            filename="second.pdf",
        )
        unindexed = Document(
            title="Unindexed notes",
            course="MITA 101",
            semester="Fall 2026",
            document_type="notes",
            filename="unindexed.pdf",
        )
        session.add_all([indexed, second_indexed, unindexed])
        session.flush()
        session.add_all(
            [
                DocumentChunk(
                    document_id=document.id,
                    page_number=1,
                    chunk_index=0,
                    text=f"Indexed text {document.id}",
                    embedding=[0.1] * 384,
                    embedding_model=EMBEDDING_MODEL,
                )
                for document in (indexed, second_indexed)
            ]
        )
        session.commit()
        document_ids = {
            "first": indexed.id,
            "second": second_indexed.id,
            "unindexed": unindexed.id,
        }
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)
    llm_service = FakeScopedLLM()
    monkeypatch.setattr(main_module, "create_llm_service", lambda: llm_service)
    retrieval_state: dict[str, Any] = {"calls": []}

    def fake_search_chunks(
        db: Session,
        question: str,
        embedding_client: Any,
        *,
        document_id: int | None,
        top_k: int,
        document_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        retrieval_state["calls"].append(
            {"question": question, "document_ids": document_ids, "top_k": top_k}
        )
        return [
            {
                "text": f"Evidence from document {document_id}",
                "document_id": document_id,
                "document_title": f"Document {document_id}",
                "page_number": 1,
                "chunk_index": 0,
                "cosine_similarity": 0.9,
            }
            for document_id in (document_ids or [])[:top_k]
        ]

    monkeypatch.setattr(conversational_rag, "search_chunks", fake_search_chunks)

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app = main_module.app
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            client.app.state.embedding_client = FakeEmbeddingClient()
            client.app.state.conversation_test_state = retrieval_state
            client.app.state.conversation_test_llm = llm_service
            yield client, engine, document_ids
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_conversation_scope_supports_multiple_indexed_documents(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    response = client.post(
        "/conversations",
        json={"document_ids": [document_ids["second"], document_ids["first"]]},
    )

    assert response.status_code == 201
    conversation_id = response.json()["id"]
    assert client.get(f"/conversations/{conversation_id}/documents").json() == {
        "conversation_id": conversation_id,
        "document_ids": [document_ids["first"], document_ids["second"]],
    }


def test_scope_update_replaces_documents_and_rejects_empty_selection(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post(
        "/conversations",
        json={"document_ids": [document_ids["first"]]},
    ).json()["id"]

    updated = client.put(
        f"/conversations/{conversation_id}/documents",
        json={"document_ids": [document_ids["second"]]},
    )
    empty = client.put(
        f"/conversations/{conversation_id}/documents",
        json={"document_ids": []},
    )

    assert updated.status_code == 200
    assert updated.json()["document_ids"] == [document_ids["second"]]
    assert empty.status_code == 422
    assert client.get(f"/conversations/{conversation_id}/documents").json()[
        "document_ids"
    ] == [document_ids["second"]]


@pytest.mark.parametrize("selection", [[999], [1, 999]])
def test_scope_rejects_missing_document_ids(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
    selection: list[int],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]
    selection = [document_ids["first"] if item == 1 else item for item in selection]

    response = client.put(
        f"/conversations/{conversation_id}/documents",
        json={"document_ids": selection},
    )

    assert response.status_code == 404
    assert response.json()["detail"]["missing_document_ids"] == [999]


def test_scope_rejects_unindexed_documents(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]

    response = client.put(
        f"/conversations/{conversation_id}/documents",
        json={"document_ids": [document_ids["unindexed"]]},
    )

    assert response.status_code == 422
    assert response.json()["detail"]["unindexed_document_ids"] == [
        document_ids["unindexed"]
    ]


def test_create_rejects_invalid_document_scope_without_persisting_conversation(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, engine, document_ids = scope_setup

    response = client.post(
        "/conversations",
        json={"document_ids": [document_ids["unindexed"]]},
    )

    assert response.status_code == 422
    with Session(engine) as session:
        from app.models import Conversation

        assert session.query(Conversation).count() == 0


def test_create_rejects_explicit_empty_document_selection(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, _ = scope_setup

    assert client.post("/conversations", json={"document_ids": []}).status_code == 422


def test_scope_rejects_duplicate_or_empty_ids_at_schema_boundary(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]

    duplicate = client.put(
        f"/conversations/{conversation_id}/documents",
        json={"document_ids": [document_ids["first"], document_ids["first"]]},
    )

    assert duplicate.status_code == 422


def test_conversation_turn_retrieves_only_scoped_documents_and_returns_valid_citations(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post(
        "/conversations",
        json={"document_ids": [document_ids["first"], document_ids["second"]]},
    ).json()["id"]

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "Compare these notes", "top_k": 2},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == conversation_id
    assert body["assistant_message"]["content"] == "Grounded answer [S2]."
    assert body["citations"] == [
        {
            "source_id": "S2",
            "document_id": document_ids["second"],
            "document_title": f"Document {document_ids['second']}",
            "page_number": 1,
            "chunk_index": 0,
            "similarity": 0.9,
        }
    ]
    assert client.app.state.conversation_test_state["calls"][0]["document_ids"] == [
        document_ids["first"],
        document_ids["second"],
    ]
    assert client.app.state.conversation_test_state["calls"][0]["top_k"] == 2
    assert len(client.get(f"/conversations/{conversation_id}/messages").json()) == 2


def test_conversation_provider_failure_returns_safe_error_without_persisting_user_turn(
    scope_setup: tuple[TestClient, Any, dict[str, int]],
) -> None:
    client, _, document_ids = scope_setup
    conversation_id = client.post(
        "/conversations",
        json={"document_ids": [document_ids["first"]]},
    ).json()["id"]
    client.app.state.conversation_test_llm.error = LLMProviderError("provider secrets")

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "Question"},
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "LLM provider request failed."}
    assert client.get(f"/conversations/{conversation_id}/messages").json() == []
