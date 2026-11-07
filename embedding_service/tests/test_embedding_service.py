import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import embedding_service.main as embedding_app


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.tokenizer = SimpleNamespace(is_fast=True)

    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        self.calls.append(texts)
        return [
            [float(index) for index in range(embedding_app.EMBEDDING_DIMENSIONS)]
            for _ in texts
        ]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    model = FakeModel()
    loader = Mock(return_value=model)
    monkeypatch.setattr(embedding_app, "load_embedding_model", loader)

    with TestClient(embedding_app.app) as test_client:
        yield test_client

    loader.assert_called_once_with()


def test_health_and_embedding_load_model_once(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ready"}

    response = client.post("/embed", json={"texts": ["first text", "second text"]})

    assert response.status_code == 200
    result = response.json()
    assert result["model"] == embedding_app.MODEL_NAME
    assert result["dimensions"] == 384
    assert len(result["embeddings"]) == 2
    assert all(len(vector) == 384 for vector in result["embeddings"])
    assert result["embeddings"][0][1] == 1.0


@pytest.mark.parametrize(
    "texts",
    [
        [],
        ["   "],
        ["x" * (embedding_app.MAX_TEXT_LENGTH + 1)],
        ["x" * embedding_app.MAX_TOTAL_CHARACTERS, "x"],
        ["text"] * (embedding_app.MAX_BATCH_SIZE + 1),
    ],
)
def test_embed_rejects_invalid_or_oversized_batches(
    client: TestClient,
    texts: list[str],
) -> None:
    response = client.post("/embed", json={"texts": texts})

    assert response.status_code == 422


def test_inference_failure_returns_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenModel:
        tokenizer = SimpleNamespace(is_fast=True)

        def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
            raise RuntimeError("private model or request details")

    monkeypatch.setattr(
        embedding_app,
        "load_embedding_model",
        lambda: BrokenModel(),
    )

    with TestClient(embedding_app.app) as client:
        response = client.post("/embed", json={"texts": ["test"]})

    assert response.status_code == 502
    assert response.json() == {"detail": "Embedding generation failed."}
    assert "private" not in response.text


def test_timeout_keeps_only_one_inference_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SlowModel:
        tokenizer = SimpleNamespace(is_fast=True)

        def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
            time.sleep(0.15)
            return [[0.0] * embedding_app.EMBEDDING_DIMENSIONS]

    monkeypatch.setattr(
        embedding_app,
        "load_embedding_model",
        lambda: SlowModel(),
    )
    monkeypatch.setattr(embedding_app, "INFERENCE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(embedding_app, "INFERENCE_SLOT_WAIT_SECONDS", 0.01)

    with TestClient(embedding_app.app) as client:
        timed_out = client.post("/embed", json={"texts": ["slow"]})
        busy = client.post("/embed", json={"texts": ["second"]})

    assert timed_out.status_code == 504
    assert timed_out.json() == {"detail": "Embedding request timed out."}
    assert busy.status_code == 503
    assert busy.json() == {"detail": "Embedding service is busy. Please try again."}


def test_health_reports_not_ready_before_model_loaded() -> None:
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(embedding_model=None))
    )

    with pytest.raises(HTTPException) as error:
        embedding_app.health(request)

    assert error.value.status_code == 503
