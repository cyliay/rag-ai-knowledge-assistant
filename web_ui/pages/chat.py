"""Chat-first persistent conversation page."""

from __future__ import annotations

from typing import Any

import streamlit as st

from web_ui.api_client import (
    AIKnowledgeAssistantClient,
    APIError,
    get_streamlit_api_client,
)


QUERY_PARAMETER = "conversation_id"


def _document_label(document: dict[str, Any]) -> str:
    return (
        f"{document.get('id', '?')} — {document.get('title', 'Untitled')} "
        f"({document.get('course', 'Course unknown')})"
    )


def _set_conversation_id(conversation_id: int) -> None:
    st.query_params[QUERY_PARAMETER] = str(conversation_id)
    st.rerun()


def _show_citations(citations: Any) -> None:
    if not isinstance(citations, list) or not citations:
        return
    st.markdown("**Sources**")
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        title = citation.get("document_title") or "Document"
        document_id = citation.get("document_id", "?")
        page_number = citation.get("page_number", "?")
        chunk_index = citation.get("chunk_index", "?")
        similarity = citation.get("similarity")
        score = f" · similarity {similarity:.3f}" if isinstance(similarity, (int, float)) else ""
        st.caption(
            f"{title} (document {document_id}) · page {page_number} · "
            f"chunk {chunk_index}{score}"
        )


def _show_resume_form(client: AIKnowledgeAssistantClient) -> None:
    with st.form("resume-conversation"):
        conversation_id = st.number_input(
            "Conversation ID",
            min_value=1,
            step=1,
            value=1,
        )
        submitted = st.form_submit_button("Resume conversation")
    if submitted:
        try:
            with st.spinner("Loading conversation…"):
                client.get_conversation(int(conversation_id))
            _set_conversation_id(int(conversation_id))
        except APIError as exc:
            st.error(str(exc))


def _create_default_conversation(
    client: AIKnowledgeAssistantClient,
    documents: list[dict[str, Any]],
) -> None:
    document_ids = [
        document["id"]
        for document in documents
        if isinstance(document.get("id"), int) and document["id"] > 0
    ]
    if not document_ids:
        st.info("Upload and index a document before starting a grounded chat.")
        return
    try:
        with st.spinner("Starting a conversation across your indexed documents…"):
            conversation = client.create_conversation(
                title="AI Knowledge Assistant",
                document_ids=document_ids,
            )
        _set_conversation_id(int(conversation["id"]))
    except (APIError, KeyError, TypeError, ValueError) as exc:
        st.error(
            str(exc)
            if isinstance(exc, APIError)
            else "The API returned an invalid conversation."
        )


def _render_messages(messages: list[dict[str, Any]]) -> None:
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        with st.chat_message(role):
            st.markdown(str(message.get("content", "")))
            if role == "assistant":
                metadata = message.get("metadata")
                citations = metadata.get("citations") if isinstance(metadata, dict) else None
                _show_citations(citations)


def _render_sidebar_history(
    client: AIKnowledgeAssistantClient,
    conversation_id: int | None,
    messages: list[dict[str, Any]] | None = None,
) -> None:
    with st.sidebar:
        st.subheader("Conversation")
        if conversation_id is None:
            with st.expander("Resume conversation"):
                _show_resume_form(client)
            return

        if st.button("New chat", use_container_width=True):
            if QUERY_PARAMETER in st.query_params:
                del st.query_params[QUERY_PARAMETER]
            st.rerun()

        st.caption(f"Conversation {conversation_id}")
        st.markdown("**History**")
        if not messages:
            st.caption("No messages yet.")
            return
        for message in messages:
            role = message.get("role")
            if role not in {"user", "assistant"}:
                continue
            content = " ".join(str(message.get("content", "")).split())
            if len(content) > 160:
                content = f"{content[:157]}..."
            label = "You" if role == "user" else "Assistant"
            st.caption(f"**{label}:** {content}")


def _update_scope(
    client: AIKnowledgeAssistantClient,
    conversation_id: int,
    documents: list[dict[str, Any]],
    current_document_ids: list[int],
) -> None:
    ids_by_label = {_document_label(item): item["id"] for item in documents}
    label_by_id = {document_id: label for label, document_id in ids_by_label.items()}
    default_labels = [
        label_by_id[document_id]
        for document_id in current_document_ids
        if document_id in label_by_id
    ]
    with st.expander("Document filters", expanded=False):
        st.caption("By default, this conversation searches all indexed documents.")
        with st.form("update-conversation-scope"):
            selected_labels = st.multiselect(
                "Search only these documents",
                options=list(ids_by_label),
                default=default_labels,
            )
            submitted = st.form_submit_button("Apply document filter")
    if submitted:
        selected_ids = [ids_by_label[label] for label in selected_labels]
        if not selected_ids:
            st.error("Select at least one indexed document.")
            return
        try:
            with st.spinner("Updating document scope…"):
                client.update_document_scope(conversation_id, selected_ids)
            st.success("Conversation scope updated.")
            st.rerun()
        except APIError as exc:
            st.error(str(exc))


def render() -> None:
    client = get_streamlit_api_client()
    st.title("AI Knowledge Assistant")
    st.caption("Ask questions about your indexed course documents.")

    try:
        documents = client.list_documents()
    except APIError as exc:
        st.error(str(exc))
        documents = []

    current_id = st.query_params.get(QUERY_PARAMETER)
    conversation_id: int | None = None
    if current_id is not None:
        try:
            conversation_id = int(current_id)
            if conversation_id < 1:
                raise ValueError
        except (TypeError, ValueError):
            st.warning("The conversation_id URL parameter must be a positive integer.")

    if conversation_id is None:
        _render_sidebar_history(client, None)
        if documents:
            _create_default_conversation(client, documents)
        return

    try:
        with st.spinner("Loading saved conversation…"):
            conversation = client.get_conversation(conversation_id)
            messages = client.get_messages(conversation_id)
            scope = client.get_document_scope(conversation_id)
    except APIError as exc:
        st.error(str(exc))
        st.info(
            "You can correct the conversation ID in the URL or resume another "
            "conversation below."
        )
        _render_sidebar_history(client, conversation_id)
        return

    title = conversation.get("title") or f"Conversation {conversation_id}"
    _render_sidebar_history(client, conversation_id, messages)
    st.subheader(title)

    document_ids = scope.get("document_ids")
    if not isinstance(document_ids, list):
        st.error("The API returned an invalid conversation document scope.")
        return
    if documents:
        _update_scope(client, conversation_id, documents, document_ids)
    else:
        st.info("No documents are currently available to select.")

    _render_messages(messages)

    question = st.chat_input("Ask a question about your selected course documents")
    if question:
        try:
            with st.spinner("Searching your documents and preparing an answer…"):
                client.create_turn(conversation_id, question=question, top_k=3)
            st.rerun()
        except APIError as exc:
            st.error(str(exc))
