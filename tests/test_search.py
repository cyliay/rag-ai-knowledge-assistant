import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session

import app.main as main_module
from app.database import Base, get_db
from app.models import Document, DocumentChunk
from app.services.indexing import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from app.services.retrieval import search_chunks


class FakeQueryResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class SearchSession:
    def __init__(
        self,
        session: Session,
        rows: list[tuple[Any, ...]],
        query_state: dict[str, Any],
    ) -> None:
        self._session = session
        self._rows = rows
        self._query_state = query_state

    def execute(self, statement: Any) -> FakeQueryResult:
        self._query_state["statement"] = statement
        compiled = statement.compile(dialect=postgresql.dialect())
        self._query_state["sql"] = str(compiled)
        self._query_state["params"] = compiled.params
        rows = self._rows
        document_filter = compiled.params.get("document_id_1")
        if document_filter is not None:
            rows = [row for row in rows if row[1] == document_filter]
        limit = statement._limit_clause.value
        return FakeQueryResult(rows[:limit])


@pytest.fixture
def search_setup(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Engine, dict[str, Any]]]:
    database_url = URL.create(
        "sqlite+pysqlite",
        database=str(tmp_path / "search-tests.db"),
    )
    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    with Session(engine) as session:
        session.add(
            Document(
                title="MITA Cloud Fundamentals",
                course="MITA 101",
                semester="Fall 2026",
                document_type="notes",
                filename="cloud-notes.pdf",
            )
        )
        session.commit()

    monkeypatch.setattr(main_module, "get_engine", lambda: engine)
    state: dict[str, Any] = {
        "embed_status": 200,
        "model": EMBEDDING_MODEL,
        "dimensions": EMBEDDING_DIMENSIONS,
        "embeddings": [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)],
        "calls": [],
        "rows": [
            (
                "Managed runtime environment passage.",
                1,
                "MITA Cloud Fundamentals",
                2,
                0,
                0.91,
            ),
            (
                "Another relevant passage.",
                1,
                "MITA Cloud Fundamentals",
                3,
                1,
                0.78,
            ),
            (
                "A chunk from another document.",
                2,
                "Other Course Notes",
                1,
                0,
                0.73,
            ),
        ],
        "query": {},
    }

    def embedding_handler(request: httpx.Request) -> httpx.Response:
        state["calls"].append(request.url.path)
        payload = json.loads(request.content)
        state["question"] = payload["texts"]
        if state["embed_status"] == "timeout":
            raise httpx.ReadTimeout("mock timeout")
        if state["embed_status"] != 200:
            return httpx.Response(state["embed_status"])
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "model": state["model"],
                    "dimensions": state["dimensions"],
                    "embeddings": state["embeddings"],
                },
                allow_nan=True,
            ).encode(),
            headers={"content-type": "application/json"},
        )

    app = main_module.app

    def override_get_db() -> Iterator[SearchSession]:
        with Session(engine) as session:
            yield SearchSession(session, state["rows"], state["query"])

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            test_client.app.state.embedding_client = main_module.EmbeddingServiceClient(
                "http://embeddings:8001",
                transport=httpx.MockTransport(embedding_handler),
            )
            yield test_client, engine, state
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_search_returns_ranked_chunk_metadata_and_default_top_k(
    search_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, _, state = search_setup

    response = client.post(
        "/search",
        json={"question": "  Which service provides a managed runtime?  "},
    )

    assert response.status_code == 200
    assert response.json() == {
        "results": [
            {
                "text": "Managed runtime environment passage.",
                "document_id": 1,
                "document_title": "MITA Cloud Fundamentals",
                "page_number": 2,
                "chunk_index": 0,
                "cosine_similarity": 0.91,
            },
            {
                "text": "Another relevant passage.",
                "document_id": 1,
                "document_title": "MITA Cloud Fundamentals",
                "page_number": 3,
                "chunk_index": 1,
                "cosine_similarity": 0.78,
            },
            {
                "text": "A chunk from another document.",
                "document_id": 2,
                "document_title": "Other Course Notes",
                "page_number": 1,
                "chunk_index": 0,
                "cosine_similarity": 0.73,
            },
        ]
    }
    assert state["question"] == ["Which service provides a managed runtime?"]
    assert state["calls"] == ["/embed"]
    assert "document_chunks.embedding <=> " in state["query"]["sql"]
    assert "document_chunks.embedding_model =" in state["query"]["sql"]
    assert "document_chunks.document_id =" not in state["query"]["sql"]
    assert "LIMIT" in state["query"]["sql"]
    assert state["query"]["params"]["param_2"] == 3


def test_search_applies_document_filter_and_top_k(
    search_setup: tuple[TestClient, Engine, dict[str, Any]],
) -> None:
    client, _, state = search_setup

    response = client.post(
        "/search",
        json={"question": "runtime", "document_id": 1, "top_k": 1},
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1
    assert response.json()["results"][0]["document_id"] == 1
    sql = state["query"]["sql"]
    params = state["query"]["params"]
    assert "document_chunks.document_id =" in sql
    assert params["document_id_1"] == 1
    assert params["param_2"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": ""},
        {"question": "x" * 4001},
        {"question": "runtime", "document_id": 0},
        {"question": "runtime", "top_k": 0},
        {"question": "runtime", "top_k": 11},
    ],
)
def test_search_rejects_invalid_request(
    search_setup: tuple[TestClient, Engine, dict[str, Any]],
    payload: dict[str, Any],
) -> None:
    client, _, state = search_setup

    response = client.post("/search", json=payload)

    assert response.status_code == 422
    assert state["calls"] == []
    assert "statement" not in state["query"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dimensions", EMBEDDING_DIMENSIONS - 1),
        ("model", "unexpected-model"),
        ("embeddings", []),
        ("embeddings", [[float("inf")] * EMBEDDING_DIMENSIONS]),
    ],
)
def test_search_rejects_invalid_embedding_response(
    search_setup: tuple[TestClient, Engine, dict[str, Any]],
    key: str,
    value: Any,
) -> None:
    client, _, state = search_setup
    state[key] = value

    response = client.post("/search", json={"question": "runtime"})

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Embedding service returned an invalid response."
    }
    assert "statement" not in state["query"]


@pytest.mark.parametrize(
    ("service_status", "expected_status"),
    [(500, 502), (503, 503), (504, 504), ("timeout", 504)],
)
def test_search_maps_embedding_service_errors_safely(
    search_setup: tuple[TestClient, Engine, dict[str, Any]],
    service_status: int | str,
    expected_status: int,
) -> None:
    client, _, state = search_setup
    state["embed_status"] = service_status

    response = client.post("/search", json={"question": "runtime"})

    assert response.status_code == expected_status
    assert "statement" not in state["query"]


def test_retrieval_sql_filters_model_and_uses_cosine_distance() -> None:
    class FakeClient:
        def embed(self, texts: list[str]) -> dict[str, Any]:
            return {
                "model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "embeddings": [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)],
            }

    statement_state: dict[str, Any] = {}

    class FakeDB:
        def execute(self, statement: Any) -> FakeQueryResult:
            compiled = statement.compile(dialect=postgresql.dialect())
            statement_state["sql"] = str(compiled)
            statement_state["params"] = compiled.params
            return FakeQueryResult([])

    result = search_chunks(
        FakeDB(),  # type: ignore[arg-type]
        "runtime",
        FakeClient(),  # type: ignore[arg-type]
        document_id=1,
        top_k=2,
    )

    assert result == []
    sql = statement_state["sql"]
    assert "document_chunks.embedding <=> " in sql
    assert "document_chunks.embedding_model =" in sql
    assert "document_chunks.document_id =" in sql
    assert "ORDER BY" in sql
    assert "LIMIT" in sql


def test_retrieval_sql_filters_multiple_document_ids() -> None:
    class FakeClient:
        def embed(self, texts: list[str]) -> dict[str, Any]:
            return {
                "model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "embeddings": [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)],
            }

    statement_state: dict[str, Any] = {}

    class FakeDB:
        def execute(self, statement: Any) -> FakeQueryResult:
            compiled = statement.compile(dialect=postgresql.dialect())
            statement_state["sql"] = str(compiled)
            statement_state["params"] = compiled.params
            return FakeQueryResult([])

    result = search_chunks(
        FakeDB(),  # type: ignore[arg-type]
        "compare notes",
        FakeClient(),  # type: ignore[arg-type]
        document_id=None,
        document_ids=[2, 7],
        top_k=5,
    )

    assert result == []
    assert "document_chunks.document_id IN" in statement_state["sql"]
    assert [2, 7] in statement_state["params"].values()
