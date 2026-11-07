"""HTTP-only client for the AI Knowledge Assistant FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIError(Exception):
    """A safe, user-displayable error returned by the API client."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AIKnowledgeAssistantClient:
    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        normalized_url = base_url.strip().rstrip("/")
        if not normalized_url.startswith(("http://", "https://")):
            raise ValueError("API base URL must start with http:// or https://.")
        self.base_url = normalized_url
        self._client = httpx.Client(
            base_url=normalized_url,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AIKnowledgeAssistantClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIError(
                "The API request timed out. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise APIError(
                "The AI Knowledge Assistant API is unavailable. Check that the backend is running."
            ) from exc

        if not response.is_success:
            message = self._safe_error_message(response)
            raise APIError(message, status_code=response.status_code)
        if response.status_code == 204:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                "The API returned an unreadable response.",
                status_code=response.status_code,
            ) from exc

    @staticmethod
    def _safe_error_message(response: httpx.Response) -> str:
        status = response.status_code
        if 500 <= status:
            return f"The API could not complete the request (HTTP {status}). Check backend service health."

        detail: Any = None
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = payload.get("detail")
        except ValueError:
            pass

        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, dict):
            missing = detail.get("missing_document_ids")
            unindexed = detail.get("unindexed_document_ids")
            parts = []
            if isinstance(missing, list) and missing:
                parts.append(f"Unknown document IDs: {', '.join(map(str, missing))}.")
            if isinstance(unindexed, list) and unindexed:
                parts.append(
                    "Index these documents before selecting them: "
                    f"{', '.join(map(str, unindexed))}."
                )
            if parts:
                return " ".join(parts)
        if status == 422:
            return "The API rejected the request. Check the required fields and selected documents."
        if status == 404:
            return "The requested item was not found."
        return f"The API rejected the request (HTTP {status})."

    @staticmethod
    def _expect_object(payload: Any, operation: str) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise APIError(f"The API returned an invalid {operation} response.")
        return payload

    def list_documents(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/documents")
        if not isinstance(payload, list) or any(
            not isinstance(document, dict) for document in payload
        ):
            raise APIError("The API returned an invalid document list.")
        return payload

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        title: str,
        course: str,
        semester: str,
        document_type: str,
    ) -> dict[str, Any]:
        payload = self._request(
            "POST",
            "/documents/upload",
            data={
                "title": title,
                "course": course,
                "semester": semester,
                "document_type": document_type,
            },
            files={"file": (filename, content, "application/pdf")},
        )
        return self._expect_object(payload, "document upload")

    def index_document(self, document_id: int) -> dict[str, Any]:
        payload = self._request("POST", f"/documents/{document_id}/index")
        return self._expect_object(payload, "indexing")

    def create_conversation(
        self,
        *,
        title: str | None,
        document_ids: list[int],
    ) -> dict[str, Any]:
        payload = self._request(
            "POST",
            "/conversations",
            json={"title": title or None, "document_ids": document_ids},
        )
        return self._expect_object(payload, "conversation")

    def get_conversation(self, conversation_id: int) -> dict[str, Any]:
        payload = self._request("GET", f"/conversations/{conversation_id}")
        return self._expect_object(payload, "conversation")

    def get_messages(self, conversation_id: int) -> list[dict[str, Any]]:
        payload = self._request(
            "GET",
            f"/conversations/{conversation_id}/messages",
            params={"limit": 200},
        )
        if not isinstance(payload, list) or any(
            not isinstance(message, dict) for message in payload
        ):
            raise APIError("The API returned an invalid conversation history.")
        return payload

    def get_document_scope(self, conversation_id: int) -> dict[str, Any]:
        payload = self._request(
            "GET",
            f"/conversations/{conversation_id}/documents",
        )
        return self._expect_object(payload, "conversation scope")

    def update_document_scope(
        self,
        conversation_id: int,
        document_ids: list[int],
    ) -> dict[str, Any]:
        payload = self._request(
            "PUT",
            f"/conversations/{conversation_id}/documents",
            json={"document_ids": document_ids},
        )
        return self._expect_object(payload, "conversation scope")

    def create_turn(
        self,
        conversation_id: int,
        *,
        question: str,
        top_k: int = 3,
    ) -> dict[str, Any]:
        payload = self._request(
            "POST",
            f"/conversations/{conversation_id}/messages",
            json={"question": question, "top_k": top_k},
        )
        return self._expect_object(payload, "conversation turn")


MITAAPIClient = AIKnowledgeAssistantClient


def get_streamlit_api_client() -> AIKnowledgeAssistantClient:
    """Get the per-browser-session client shared by Streamlit pages."""
    import streamlit as st

    base_url = os.getenv(
        "AI_KNOWLEDGE_ASSISTANT_API_BASE_URL",
        os.getenv("MITA_API_BASE_URL", "http://127.0.0.1:8000"),
    ).strip()
    current = st.session_state.get("_ai_knowledge_assistant_api_client")
    normalized_url = base_url.rstrip("/")
    if isinstance(current, AIKnowledgeAssistantClient) and current.base_url == normalized_url:
        return current
    if isinstance(current, AIKnowledgeAssistantClient):
        current.close()
    client = AIKnowledgeAssistantClient(base_url)
    st.session_state["_ai_knowledge_assistant_api_client"] = client
    return client
