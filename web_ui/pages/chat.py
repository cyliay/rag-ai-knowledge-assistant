"""Persistent, document-scoped conversation page."""

from __future__ import annotations

from typing import Any

import streamlit as st

from web_ui.api_client import APIError, MITAAPIClient, get_streamlit_api_client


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


def _show_resume_form(client: MITAAPIClient) -> None:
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


def _create_conversation(
    client: MITAAPIClient,
    documents: list[dict[str, Any]],
) -> None:
    st.subheader("Start a conversation")
    ids_by_label = {_document_label(item): item["id"] for item in documents}
    with st.form("create-conversation"):
        title = st.text_input("Conversation title (optional)")
        selected_labels = st.multiselect(
            "Choose one or more indexed documents",
            options=list(ids_by_label),
            help=(
                "The backend validates that selected documents are indexed. "
                "If one is not indexed, use the Documents page to index it first."
            ),
        )
        submitted = st.form_submit_button("Create conversation", type="primary")
    if submitted:
        selected_ids = [ids_by_label[label] for label in selected_labels]
        if not selected_ids:
            st.error("Select at least one document for a grounded conversation.")
            return
        try:
            with st.spinner("Creating conversation…"):
                conversation = client.create_conversation(
                    title=title.strip() or None,
                    document_ids=selected_ids,
                )
            _set_conversation_id(int(conversation["id"]))
        except (APIError, KeyError, TypeError, ValueError) as exc:
            st.error(str(exc) if isinstance(exc, APIError) else "The API returned an invalid conversation.")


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


def _update_scope(
    client: MITAAPIClient,
    conversation_id: int,
    documents: list[dict[str, Any]],
    current_document_ids: list[int],
) -> None:
    st.subheader("Conversation documents")
    ids_by_label = {_document_label(item): item["id"] for item in documents}
    label_by_id = {document_id: label for label, document_id in ids_by_label.items()}
    default_labels = [
        label_by_id[document_id]
        for document_id in current_document_ids
        if document_id in label_by_id
    ]
    with st.form("update-conversation-scope"):
        selected_labels = st.multiselect(
            "Selected document scope",
            options=list(ids_by_label),
            default=default_labels,
        )
        submitted = st.form_submit_button("Update document scope")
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
    st.title("MITA Course Assistant")
    st.caption("Ask questions grounded in the documents selected for your conversation.")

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
        _show_resume_form(client)
        if documents:
            _create_conversation(client, documents)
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
        _show_resume_form(client)
        return

    title = conversation.get("title") or f"Conversation {conversation_id}"
    st.subheader(title)
    if st.button("Start a different conversation"):
        if QUERY_PARAMETER in st.query_params:
            del st.query_params[QUERY_PARAMETER]
        st.rerun()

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
