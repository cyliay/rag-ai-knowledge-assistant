from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from web_ui.api_client import AIKnowledgeAssistantClient, APIError


def _response(
    request: httpx.Request,
    payload: Any,
    status_code: int = 200,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=payload,
        request=request,
    )


def test_document_upload_uses_existing_multipart_contract() -> None:
    observed: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed["method"] = request.method
        observed["path"] = request.url.path
        observed["content_type"] = request.headers["content-type"]
        observed["body"] = request.read().decode("latin-1")
        return _response(request, {"id": 9, "title": "Cloud notes"})

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.upload_document(
            filename="cloud.pdf",
            content=b"%PDF-1.4",
            title="Cloud notes",
            course="AI 501",
            semester="Fall 2026",
            document_type="lecture notes",
        )

    assert result["id"] == 9
    assert observed["method"] == "POST"
    assert observed["path"] == "/documents/upload"
    assert "name=\"file\"; filename=\"cloud.pdf\"" in observed["body"]
    assert 'name="title"\r\n\r\nCloud notes' in observed["body"]
    assert 'name="course"\r\n\r\nAI 501' in observed["body"]
    assert 'name="semester"\r\n\r\nFall 2026' in observed["body"]
    assert 'name="document_type"\r\n\r\nlecture notes' in observed["body"]


def test_conversation_methods_match_m6_routes_and_payloads() -> None:
    calls: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read()) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/conversations":
            return _response(request, {"id": 42, "title": "Class notes"}, 201)
        if request.url.path.endswith("/messages") and request.method == "POST":
            return _response(request, {"conversation_id": 42, "citations": []})
        if request.url.path.endswith("/documents"):
            return _response(request, {"conversation_id": 42, "document_ids": [1, 2]})
        if request.url.path.endswith("/messages"):
            return _response(request, [])
        return _response(request, {"id": 42, "title": "Class notes"})

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        created = client.create_conversation(title="Class notes", document_ids=[1, 2])
        client.get_conversation(42)
        assert client.get_messages(42) == []
        client.get_document_scope(42)
        client.update_document_scope(42, [2, 1])
        turn = client.create_turn(42, question="Explain this", top_k=3)

    assert created["id"] == 42
    assert turn["conversation_id"] == 42
    assert calls == [
        ("POST", "/conversations", {"title": "Class notes", "document_ids": [1, 2]}),
        ("GET", "/conversations/42", None),
        ("GET", "/conversations/42/messages", None),
        ("GET", "/conversations/42/documents", None),
        ("PUT", "/conversations/42/documents", {"document_ids": [2, 1]}),
        (
            "POST",
            "/conversations/42/messages",
            {"question": "Explain this", "top_k": 3},
        ),
    ]


def test_indexing_is_explicit_and_uses_existing_endpoint() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        return _response(
            request,
            {
                "document_id": 1,
                "indexed_chunks": 11,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            },
        )

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.index_document(1)

    assert result["indexed_chunks"] == 11
    assert requests == [("POST", "/documents/1/index")]


def test_api_422_reports_unindexed_ids_without_raw_validation_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _response(
            request,
            {
                "detail": {
                    "missing_document_ids": [],
                    "unindexed_document_ids": [4],
                }
            },
            422,
        )

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(APIError, match="Index these documents before selecting them: 4") as error:
            client.create_conversation(title=None, document_ids=[4])

    assert error.value.status_code == 422


def test_api_server_errors_do_not_expose_response_details_or_stack_traces() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _response(
            request,
            {"detail": "database password or internal stack trace"},
            500,
        )

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(APIError) as error:
            client.list_documents()

    assert error.value.status_code == 500
    assert "database password" not in str(error.value)
    assert "stack trace" not in str(error.value)


def test_backend_connection_failure_has_safe_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sensitive low-level details", request=request)

    with AIKnowledgeAssistantClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(APIError, match="AI Knowledge Assistant API is unavailable") as error:
            client.list_documents()

    assert "sensitive low-level details" not in str(error.value)


def test_invalid_base_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="http:// or https://"):
        AIKnowledgeAssistantClient("api.local:8000")
