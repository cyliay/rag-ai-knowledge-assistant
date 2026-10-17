"""Persistence and bounded-history orchestration for conversational turns."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Conversation, ConversationMessage, Document, DocumentChunk
from app.services.conversational_rag import (
    ConversationalRagResult,
    generate_conversational_answer,
)
from app.services.indexing import EmbeddingServiceClient
from app.services.indexing import EMBEDDING_MODEL
from app.services.llm import LLMService

MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHARACTERS = 12_000

class ConversationNotFoundError(LookupError):
    """Raised when the requested conversation does not exist."""


class EmptyDocumentSelectionError(ValueError):
    """Raised when an explicit conversation scope contains no documents."""


class DocumentSelectionError(ValueError):
    def __init__(self, missing: list[int], unindexed: list[int]) -> None:
        self.missing = missing
        self.unindexed = unindexed
        super().__init__("Selected documents must exist and be indexed.")


def validate_document_selection(db: Session, document_ids: list[int]) -> None:
    if not document_ids:
        raise EmptyDocumentSelectionError
    rows = db.execute(
        select(Document.id, func.count(DocumentChunk.id))
        .outerjoin(
            DocumentChunk,
            (DocumentChunk.document_id == Document.id)
            & (DocumentChunk.embedding_model == EMBEDDING_MODEL),
        )
        .where(Document.id.in_(document_ids))
        .group_by(Document.id)
    ).all()
    indexed_counts = {document_id: count for document_id, count in rows}
    missing = sorted(set(document_ids) - indexed_counts.keys())
    unindexed = sorted(
        document_id
        for document_id, chunk_count in indexed_counts.items()
        if chunk_count == 0
    )
    db.rollback()
    if missing or unindexed:
        raise DocumentSelectionError(missing, unindexed)


def create_conversation(
    db: Session,
    title: str | None,
    document_ids: list[int] | None = None,
) -> Conversation:
    selected_ids = document_ids or []
    if document_ids is not None and not selected_ids:
        raise EmptyDocumentSelectionError
    if selected_ids:
        validate_document_selection(db, selected_ids)
    conversation = Conversation(title=title)
    if selected_ids:
        conversation.documents = list(
            db.scalars(select(Document).where(Document.id.in_(selected_ids))).all()
        )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def get_conversation(db: Session, conversation_id: int) -> Conversation:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise ConversationNotFoundError
    return conversation


def get_messages(
    db: Session,
    conversation_id: int,
    *,
    limit: int,
) -> list[ConversationMessage]:
    get_conversation(db, conversation_id)
    statement = (
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.created_at.desc(), ConversationMessage.id.desc())
        .limit(limit)
    )
    messages = list(db.scalars(statement).all())
    db.rollback()
    return list(reversed(messages))


def replace_document_scope(
    db: Session,
    conversation_id: int,
    document_ids: list[int],
) -> list[int]:
    get_conversation(db, conversation_id)
    validate_document_selection(db, document_ids)
    documents = list(db.scalars(select(Document).where(Document.id.in_(document_ids))).all())
    documents_by_id = {document.id: document for document in documents}
    db.rollback()
    with db.begin():
        conversation = db.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .with_for_update()
        )
        if conversation is None:
            raise ConversationNotFoundError
        conversation.documents = [documents_by_id[item] for item in document_ids]
    return document_ids


def get_document_scope(db: Session, conversation_id: int) -> list[int]:
    conversation = get_conversation(db, conversation_id)
    document_ids = [document.id for document in conversation.documents]
    db.rollback()
    return document_ids


def bounded_history(messages: list[ConversationMessage]) -> list[dict[str, str]]:
    """Keep the newest messages within count and character budgets, chronologically."""
    selected: list[dict[str, str]] = []
    character_count = 0
    for message in reversed(messages):
        content = message.content
        if len(selected) >= MAX_HISTORY_MESSAGES:
            break
        remaining = MAX_HISTORY_CHARACTERS - character_count
        if remaining <= 0:
            break
        if len(content) > remaining:
            content = content[-remaining:]
        selected.append({"role": message.role, "content": content})
        character_count += len(content)
    return list(reversed(selected))


def create_turn(
    db: Session,
    conversation_id: int,
    question: str,
    embedding_client: EmbeddingServiceClient | None,
    llm_service: LLMService | None,
    *,
    top_k: int,
) -> tuple[ConversationMessage, ConversationMessage, int, ConversationalRagResult]:
    conversation = get_conversation(db, conversation_id)
    prior_messages = list(
        db.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at, ConversationMessage.id)
        ).all()
    )
    history = bounded_history(prior_messages)
    document_ids = [document.id for document in conversation.documents]
    db.rollback()

    rag_result = generate_conversational_answer(
        db,
        question,
        history,
        embedding_client,
        llm_service,
        document_ids=document_ids,
        top_k=top_k,
    )
    db.rollback()

    with db.begin():
        current_conversation = db.scalar(
            select(Conversation)
            .where(Conversation.id == conversation.id)
            .with_for_update()
        )
        if current_conversation is None:
            raise ConversationNotFoundError
        user_message = ConversationMessage(
            conversation_id=conversation_id,
            role="user",
            content=question,
            message_metadata={"kind": "question"},
        )
        assistant_message = ConversationMessage(
            conversation_id=conversation_id,
            role="assistant",
            content=rag_result.answer,
            message_metadata={
                "provider": rag_result.provider,
                "model": rag_result.model,
                "history_messages_used": len(history),
                "retrieval_query": rag_result.retrieval_query,
                "retrieved_chunks": rag_result.retrieved_chunks,
                "citations": [citation.model_dump() for citation in rag_result.citations],
            },
        )
        db.add_all([user_message, assistant_message])
        current_conversation.updated_at = datetime.now(UTC)
        db.flush()
    db.refresh(user_message)
    db.refresh(assistant_message)
    return user_message, assistant_message, len(history), rag_result