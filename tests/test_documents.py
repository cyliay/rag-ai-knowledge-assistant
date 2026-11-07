from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

import app.main as main_module
from app.database import get_db
from app.database import Base
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    database_url = URL.create(
        "sqlite+pysqlite",
        database=str(tmp_path / "documents.db"),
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

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_create_and_list_documents(client: TestClient) -> None:
    document_data = {
        "title": "Introduction to AI",
        "course": "AI 101",
        "semester": "Fall 2026",
        "document_type": "syllabus",
        "filename": "ai-101-syllabus.pdf",
    }

    create_response = client.post("/documents", json=document_data)

    assert create_response.status_code == 201
    created_document = create_response.json()
    assert created_document["id"] == 1
    assert created_document["created_at"]
    assert created_document["storage_path"] is None
    assert {
        key: created_document[key] for key in document_data
    } == document_data

    list_response = client.get("/documents")

    assert list_response.status_code == 200
    assert list_response.json() == [created_document]


def test_get_document(client: TestClient) -> None:
    create_response = client.post(
        "/documents",
        json={
            "title": "Lecture notes",
            "course": "AI 101",
            "semester": "Fall 2026",
            "document_type": "notes",
            "filename": "lecture-1.pdf",
        },
    )

    response = client.get(f"/documents/{create_response.json()['id']}")

    assert response.status_code == 200
    assert response.json()["title"] == "Lecture notes"


def test_get_missing_document_returns_404(client: TestClient) -> None:
    response = client.get("/documents/999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_delete_document(client: TestClient) -> None:
    create_response = client.post(
        "/documents",
        json={
            "title": "Reading list",
            "course": "AI 101",
            "semester": "Fall 2026",
            "document_type": "reading list",
            "filename": "readings.pdf",
        },
    )
    document_id = create_response.json()["id"]

    delete_response = client.delete(f"/documents/{document_id}")

    assert delete_response.status_code == 204
    assert delete_response.content == b""
    assert client.get(f"/documents/{document_id}").status_code == 404


def test_delete_missing_document_returns_404(client: TestClient) -> None:
    response = client.delete("/documents/999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}
