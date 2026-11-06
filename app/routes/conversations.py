from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    ConversationCreate,
    ConversationMessageCreate,
    ConversationMessageRead,
    ConversationDocumentScopeUpdate,
    ConversationRead,
    ConversationScopeRead,
    ConversationTurnResponse,
)
from app.services.conversations import (
    ConversationNotFoundError,
    DocumentSelectionError,
    EmptyDocumentSelectionError,
    create_conversation,
    create_turn,
    get_conversation,
    get_document_scope,
    get_messages,
    replace_document_scope,
)
from app.services.indexing import (
    EmbeddingServiceClient,
    EmbeddingServiceError,
    EmbeddingServiceTimeout,
    EmbeddingServiceUnavailable,
)
from app.services.llm import (
    LLMConfigurationError,
    LLMInvalidOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMService,
    LLMTimeoutError,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationRead, status_code=201)
def create_conversation_endpoint(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
) -> ConversationRead:
    try:
        return create_conversation(db, payload.title, payload.document_ids)
    except EmptyDocumentSelectionError as exc:
        raise HTTPException(status_code=422, detail="Select at least one document.") from exc
    except DocumentSelectionError as exc:
        raise HTTPException(
            status_code=422 if exc.unindexed else 404,
            detail={"missing_document_ids": exc.missing, "unindexed_document_ids": exc.unindexed},
        ) from exc


@router.get("/{conversation_id}", response_model=ConversationRead)
def get_conversation_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
) -> ConversationRead:
    try:
        return get_conversation(db, conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc


@router.get("/{conversation_id}/messages", response_model=list[ConversationMessageRead])
def get_conversation_messages_endpoint(
    conversation_id: int,
    limit: int = Query(default=100, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[ConversationMessageRead]:
    try:
        return get_messages(db, conversation_id, limit=limit)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc


@router.put("/{conversation_id}/documents", response_model=ConversationScopeRead)
def replace_conversation_documents_endpoint(
    conversation_id: int,
    payload: ConversationDocumentScopeUpdate,
    db: Session = Depends(get_db),
) -> ConversationScopeRead:
    try:
        document_ids = replace_document_scope(db, conversation_id, payload.document_ids)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except DocumentSelectionError as exc:
        raise HTTPException(
            status_code=422 if exc.unindexed else 404,
            detail={"missing_document_ids": exc.missing, "unindexed_document_ids": exc.unindexed},
        ) from exc
    return ConversationScopeRead(conversation_id=conversation_id, document_ids=document_ids)


@router.get("/{conversation_id}/documents", response_model=ConversationScopeRead)
def get_conversation_documents_endpoint(
    conversation_id: int,
    db: Session = Depends(get_db),
) -> ConversationScopeRead:
    try:
        document_ids = get_document_scope(db, conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    return ConversationScopeRead(conversation_id=conversation_id, document_ids=document_ids)


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationTurnResponse,
)
def create_conversation_message_endpoint(
    conversation_id: int,
    payload: ConversationMessageCreate,
    request: Request,
    db: Session = Depends(get_db),
) -> ConversationTurnResponse:
    llm_service: LLMService | None = getattr(request.app.state, "llm_service", None)
    try:
        embedding_client: EmbeddingServiceClient | None = getattr(
            request.app.state,
            "embedding_client",
            None,
        )
        user_message, assistant_message, history_count, rag_result = create_turn(
            db,
            conversation_id,
            payload.question,
            embedding_client,
            llm_service,
            top_k=payload.top_k,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="LLM provider is rate limited. Please try again later.",
        ) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=504, detail="LLM provider request timed out.") from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail="LLM service is not configured.") from exc
    except LLMInvalidOutputError as exc:
        raise HTTPException(status_code=502, detail="LLM provider returned invalid output.") from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail="LLM provider request failed.") from exc
    except EmbeddingServiceTimeout as exc:
        raise HTTPException(status_code=504, detail="Embedding service request timed out.") from exc
    except EmbeddingServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail="Embedding service is unavailable.") from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(status_code=502, detail="Embedding service returned an invalid response.") from exc
    return ConversationTurnResponse(
        conversation_id=conversation_id,
        user_message=user_message,
        assistant_message=assistant_message,
        citations=rag_result.citations,
        metadata={
            "history_messages_used": history_count,
            "retrieval_query": rag_result.retrieval_query,
            "retrieved_chunks": rag_result.retrieved_chunks,
            "provider": rag_result.provider,
            "model": rag_result.model,
        },
    )