from datetime import datetime

from pydantic import BaseModel, ConfigDict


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
