from collections.abc import Iterator

import fitz
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session

import app.routes.documents as document_routes
import app.main as main_module
from app.database import Base, get_db
from app.main import app
from app.models import Document, DocumentPage


@pytest.fixture
def engine(tmp_path) -> Iterator[Engine]:
    database_url = URL.create(
        "sqlite+pysqlite",
        database=str(tmp_path / "upload-tests.db"),
    )
    test_engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=test_engine)
    try:
        yield test_engine
    finally:
        test_engine.dispose()


@pytest.fixture
def client(
    engine: Engine,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setattr(document_routes, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def make_pdf() -> bytes:
    pdf = fitz.open()
    first_page = pdf.new_page()
    first_page.insert_text((72, 72), "First page text")
    second_page = pdf.new_page()
    second_page.insert_text((72, 72), "Second page text")
    pdf_bytes = pdf.tobytes()
    pdf.close()
    return pdf_bytes


def upload_form() -> dict[str, str]:
    return {
        "title": "Course syllabus",
        "course": "MITA 101",
        "semester": "Fall 2026",
        "document_type": "syllabus",
    }


def test_upload_pdf_persists_document_and_each_page(
    client: TestClient,
    engine: Engine,
) -> None:
    pdf_bytes = make_pdf()

    response = client.post(
        "/documents/upload",
        data=upload_form(),
        files={"file": ("syllabus.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    result = response.json()
    assert result["title"] == "Course syllabus"
    assert result["course"] == "MITA 101"
    assert result["semester"] == "Fall 2026"
    assert result["document_type"] == "syllabus"
    assert result["filename"] == "syllabus.pdf"
    assert result["storage_path"].startswith("uploads/")
    saved_pdf = (
        document_routes.UPLOADS_DIR.parent / result["storage_path"]
    ).read_bytes()
    assert saved_pdf == pdf_bytes

    with Session(engine) as session:
        document = session.get(Document, result["id"])
        assert document is not None
        assert document.title == "Course syllabus"
        assert document.filename == "syllabus.pdf"
        assert document.storage_path == result["storage_path"]
        pages = session.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == document.id)
            .order_by(DocumentPage.page_number)
        ).all()

    assert [(page.page_number, page.text.strip()) for page in pages] == [
        (1, "First page text"),
        (2, "Second page text"),
    ]


def test_upload_rejects_non_pdf_file(client: TestClient) -> None:
    response = client.post(
        "/documents/upload",
        data=upload_form(),
        files={"file": ("notes.txt", b"not a PDF", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Uploaded file is not a valid, readable PDF."
    }


def test_upload_rejects_corrupted_pdf(client: TestClient) -> None:
    response = client.post(
        "/documents/upload",
        data=upload_form(),
        files={
            "file": (
                "corrupted.pdf",
                b"%PDF-1.7\nthis is not a valid PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Uploaded file is not a valid, readable PDF."
    }


def test_m1_endpoints_still_work(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "healthy"}

    create_response = client.post(
        "/documents",
        json={
            "title": "Existing CRUD document",
            "course": "MITA 101",
            "semester": "Fall 2026",
            "document_type": "notes",
            "filename": "notes.pdf",
        },
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]
    assert client.get("/documents").status_code == 200
    assert client.get(f"/documents/{document_id}").status_code == 200
    assert client.delete(f"/documents/{document_id}").status_code == 204
