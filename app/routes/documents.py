import re
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document, DocumentPage
from app.pdf_utils import PDFExtractionError, extract_pdf_pages
from app.schemas import DocumentCreate, DocumentRead

router = APIRouter(prefix="/documents", tags=["documents"])
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"


def _stored_filename(original_filename: str | None) -> str:
    original_name = Path((original_filename or "document.pdf").replace("\\", "/")).name
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem)
    safe_stem = safe_stem.strip("._") or "document"
    return f"uploads/{uuid4().hex}_{safe_stem}.pdf"


def _original_filename(filename: str | None) -> str:
    return Path((filename or "document.pdf").replace("\\", "/")).name or "document.pdf"


@router.post("", response_model=DocumentRead, status_code=201)
def create_document(
    document: DocumentCreate,
    db: Session = Depends(get_db),
) -> Document:
    db_document = Document(**document.model_dump())
    db.add(db_document)
    db.commit()
    db.refresh(db_document)
    return db_document


@router.post("/upload", response_model=DocumentRead, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    course: str = Form(...),
    semester: str = Form(...),
    document_type: str = Form(...),
    db: Session = Depends(get_db),
) -> Document:
    pdf_bytes = file.file.read()
    try:
        pages = extract_pdf_pages(pdf_bytes)
    except PDFExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    original_filename = _original_filename(file.filename)
    storage_path = _stored_filename(original_filename)
    file_path = UPLOADS_DIR.parent / storage_path

    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(pdf_bytes)

        with db.begin():
            document = Document(
                title=title,
                course=course,
                semester=semester,
                document_type=document_type,
                filename=original_filename,
                storage_path=storage_path,
            )
            db.add(document)
            db.flush()

            db.add_all(
                DocumentPage(
                    document_id=document.id,
                    page_number=page_number,
                    text=page_text,
                )
                for page_number, page_text in pages
            )
    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    db.refresh(document)
    return document


@router.get("", response_model=list[DocumentRead])
def list_documents(db: Session = Depends(get_db)) -> list[Document]:
    statement = select(Document).order_by(Document.id)
    return list(db.scalars(statement).all())


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: int, db: Session = Depends(get_db)) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db)) -> Response:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    db.delete(document)
    db.commit()
    return Response(status_code=204)
