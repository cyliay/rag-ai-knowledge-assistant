from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

import app.main as main_module
from app.database import Base, get_db
from app.models import Conversation, ConversationMessage
from app.services.conversations import bounded_history
from app.services.llm import LLMAnswer, LLMProviderError
from app.services.rag import NO_EVIDENCE_ANSWER


class FakeConversationLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.answers = ["First answer", "Second answer"]
        self.error: Exception | None = None
        self.closed = False

    def ask(self, question: str) -> LLMAnswer:
        raise AssertionError("Conversation turns must use the system prompt.")

    def ask_with_system_prompt(self, system_prompt: str, question: str) -> LLMAnswer:
        self.calls.append((system_prompt, question))
        if self.error:
            raise self.error
        answer = self.answers.pop(0) if self.answers else "Another answer"
        return LLMAnswer(answer, "fake", "fake-model")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def conversation_setup(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Any, FakeConversationLLM]]:
    engine = create_engine(
        URL.create("sqlite+pysqlite", database=str(tmp_path / "conversations.db")),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)
    llm_service = FakeConversationLLM()
    monkeypatch.setattr(main_module, "create_llm_service", lambda: llm_service)

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app = main_module.app
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client, engine, llm_service
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
    assert llm_service.closed


def test_conversation_create_turn_and_ordered_message_retrieval(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
) -> None:
    client, engine, llm_service = conversation_setup
    created = client.post("/conversations", json={"title": "Study notes"})

    assert created.status_code == 201
    conversation_id = created.json()["id"]
    assert client.get(f"/conversations/{conversation_id}/messages").json() == []

    first = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "List the key points."},
    )
    second = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "Explain the second point."},
    )

    assert first.status_code == second.status_code == 200
    assert second.json()["assistant_message"]["content"] == NO_EVIDENCE_ANSWER
    assert second.json()["metadata"]["history_messages_used"] == 2
    assert second.json()["citations"] == []
    assert llm_service.calls == []

    messages = client.get(f"/conversations/{conversation_id}/messages").json()
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    with Session(engine) as session:
        persisted = list(
            session.scalars(
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation_id)
                .order_by(ConversationMessage.created_at, ConversationMessage.id)
            ).all()
        )
        assert len(persisted) == 4
        assert persisted[1].message_metadata == {
            "provider": None,
            "model": None,
            "history_messages_used": 0,
            "retrieval_query": None,
            "retrieved_chunks": 0,
            "citations": [],
        }


def test_conversations_are_isolated_and_unknown_ids_return_404(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
) -> None:
    client, _, _ = conversation_setup
    first = client.post("/conversations", json={}).json()["id"]
    second = client.post("/conversations", json={}).json()["id"]
    client.post(f"/conversations/{first}/messages", json={"question": "First only"})
    assert client.get(f"/conversations/{second}/messages").json() == []
    second_turn = client.post(
        f"/conversations/{second}/messages",
        json={"question": "Second only"},
    )

    assert second_turn.json()["metadata"]["history_messages_used"] == 0
    assert client.get("/conversations/999/messages").status_code == 404
    assert client.get("/conversations/999").status_code == 404
    assert client.post(
        "/conversations/999/messages",
        json={"question": "Unknown"},
    ).status_code == 404


def test_conversation_history_is_bounded(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
) -> None:
    client, engine, llm_service = conversation_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]
    with Session(engine) as session:
        session.add_all(
            ConversationMessage(
                conversation_id=conversation_id,
                role="user" if index % 2 == 0 else "assistant",
                content=f"history-{index}",
            )
            for index in range(16)
        )
        session.commit()

    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "Continue that."},
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["history_messages_used"] == 10
    assert llm_service.calls == []
    with Session(engine) as session:
        messages = list(
            session.scalars(
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation_id)
                .order_by(ConversationMessage.created_at, ConversationMessage.id)
            ).all()
        )
        history = bounded_history(messages[:-2])
    assert len(history) == 10
    assert "history-0" not in str(history)
    assert "history-15" in str(history)


def test_conversation_history_character_budget_is_enforced() -> None:
    message = ConversationMessage(
        conversation_id=1,
        role="user",
        content="x" * 13_000,
    )

    history = bounded_history([message])

    assert sum(len(item["content"]) for item in history) == 12_000


def test_unscoped_turn_abstains_without_calling_provider(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
) -> None:
    client, _, llm_service = conversation_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]
    client.app.state.llm_service = None
    response = client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": "Do not persist on failure"},
    )
    client.app.state.llm_service = llm_service

    assert response.status_code == 200
    assert response.json()["assistant_message"]["content"] == NO_EVIDENCE_ANSWER
    assert llm_service.calls == []
    assert len(client.get(f"/conversations/{conversation_id}/messages").json()) == 2


@pytest.mark.parametrize("payload", [{"title": " "}, {"title": "x" * 201}])
def test_conversation_create_validates_title(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
    payload: dict[str, Any],
) -> None:
    client, _, _ = conversation_setup

    assert client.post("/conversations", json=payload).status_code == 422


def test_conversation_message_validates_question(
    conversation_setup: tuple[TestClient, Any, FakeConversationLLM],
) -> None:
    client, _, llm_service = conversation_setup
    conversation_id = client.post("/conversations", json={}).json()["id"]

    assert client.post(
        f"/conversations/{conversation_id}/messages",
        json={"question": " "},
    ).status_code == 422
    assert llm_service.calls == []