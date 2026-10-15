from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
