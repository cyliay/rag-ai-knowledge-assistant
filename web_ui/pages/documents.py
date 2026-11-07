"""Document upload and explicit indexing page."""

from __future__ import annotations

from typing import Any

import streamlit as st

from web_ui.api_client import APIError, AIKnowledgeAssistantClient, get_streamlit_api_client


def _document_label(document: dict[str, Any]) -> str:
    return (
        f"{document.get('id', '?')} — {document.get('title', 'Untitled')} "
        f"({document.get('course', 'Course unknown')})"
    )


def render() -> None:
    client = get_streamlit_api_client()
    st.title("Documents")
    st.caption("Upload course PDFs, then explicitly index them for retrieval.")

    try:
        documents = client.list_documents()
    except APIError as exc:
        st.error(str(exc))
        documents = []

    if documents:
        st.subheader("Uploaded documents")
        st.dataframe(
            [
                {
                    "ID": item.get("id"),
                    "Title": item.get("title"),
                    "Course": item.get("course"),
                    "Semester": item.get("semester"),
                    "Type": item.get("document_type"),
                    "Filename": item.get("filename"),
                }
                for item in documents
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No documents are available yet, or the API could not load them.")

    st.subheader("Upload a PDF")
    with st.form("document-upload", clear_on_submit=True):
        uploaded_file = st.file_uploader("PDF file", type=["pdf"])
        title = st.text_input("Document title")
        course = st.text_input("Course")
        semester = st.text_input("Semester")
        document_type = st.text_input("Document type", value="lecture notes")
        upload_submitted = st.form_submit_button("Upload PDF")

    if upload_submitted:
        if uploaded_file is None:
            st.error("Choose a PDF file to upload.")
        elif not all(value.strip() for value in (title, course, semester, document_type)):
            st.error("Complete all document metadata fields.")
        else:
            try:
                with st.spinner("Uploading and extracting PDF pages…"):
                    document = client.upload_document(
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        title=title.strip(),
                        course=course.strip(),
                        semester=semester.strip(),
                        document_type=document_type.strip(),
                    )
                st.success(
                    f"Uploaded “{document.get('title', title)}” "
                    f"(document {document.get('id', 'ID unavailable')})."
                )
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

    if documents:
        st.subheader("Index a document")
        st.caption(
            "Indexing is an explicit action. The API does not expose a persistent "
            "index-status endpoint; this page shows the result of indexing actions "
            "performed during this browser session."
        )
        ids_by_label = {_document_label(item): item["id"] for item in documents}
        selected_label = st.selectbox(
            "Select document",
            options=list(ids_by_label),
            key="index-document-selection",
        )
        if st.button("Index selected document", type="primary"):
            try:
                with st.spinner("Chunking text and generating embeddings…"):
                    result = client.index_document(ids_by_label[selected_label])
                index_results = st.session_state.get("index_results", {})
                if not isinstance(index_results, dict):
                    index_results = {}
                index_results[ids_by_label[selected_label]] = result
                st.session_state["index_results"] = index_results
            except APIError as exc:
                st.error(str(exc))

        index_results = st.session_state.get("index_results", {})
        result = (
            index_results.get(ids_by_label[selected_label])
            if isinstance(index_results, dict)
            else None
        )
        if isinstance(result, dict):
            st.success(
                f"Document {result.get('document_id')} indexed: "
                f"{result.get('indexed_chunks')} chunks using "
                f"{result.get('embedding_model', 'the configured embedding model')}."
            )
        else:
            st.info("No indexing result for this document in the current browser session.")
