from datetime import datetime
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class DocumentCreate(BaseModel):
    title: str
    course: str
    semester: str
    document_type: str
    filename: str


class DocumentRead(DocumentCreate):
    id: int
    storage_path: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class AskResponse(BaseModel):
    answer: str
    provider: str
    model: str


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: int | None = Field(default=None, gt=0)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class SearchResult(BaseModel):
    text: str
    document_id: int
    document_title: str
    page_number: int
    chunk_index: int
    cosine_similarity: float


class SearchResponse(BaseModel):
    results: list[SearchResult]


class RagCitation(BaseModel):
    source_id: str
    document_id: int
    document_title: str
    page_number: int
    chunk_index: int
    similarity: float


class RagResponse(BaseModel):
    answer: str
    provider: str | None
    model: str | None
    sources: list[RagCitation]


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    document_ids: list[int] | None = Field(default=None, max_length=20)

    @field_validator("document_ids")
    @classmethod
    def document_ids_must_be_positive_and_unique(
        cls,
        document_ids: list[int] | None,
    ) -> list[int] | None:
        if document_ids is None:
            return None
        if any(type(document_id) is not int or document_id < 1 for document_id in document_ids):
            raise ValueError("document_ids must contain positive integers.")
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("document_ids must not contain duplicates.")
        return document_ids

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, title: str | None) -> str | None:
        if title is None:
            return None
        title = title.strip()
        if not title:
            raise ValueError("Title must not be blank.")
        return title


class ConversationRead(BaseModel):
    id: int
    title: str | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationMessageCreate(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class ConversationMessageRead(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    metadata: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("message_metadata", "metadata"),
    )
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationTurnResponse(BaseModel):
    conversation_id: int
    user_message: ConversationMessageRead
    assistant_message: ConversationMessageRead
    citations: list[RagCitation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationDocumentScopeUpdate(BaseModel):
    document_ids: list[int] = Field(min_length=1, max_length=20)

    @field_validator("document_ids")
    @classmethod
    def document_ids_must_be_positive_and_unique(cls, document_ids: list[int]) -> list[int]:
        if any(type(document_id) is not int or document_id < 1 for document_id in document_ids):
            raise ValueError("document_ids must contain positive integers.")
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("document_ids must not contain duplicates.")
        return document_ids


class ConversationScopeRead(BaseModel):
    conversation_id: int
    document_ids: list[int]
