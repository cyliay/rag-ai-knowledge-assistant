"""Streamlit entry point for the AI Knowledge Assistant presentation layer."""

from __future__ import annotations

import streamlit as st

from web_ui.api_client import get_streamlit_api_client
from web_ui.pages.chat import render as render_chat
from web_ui.pages.documents import render as render_documents


def main() -> None:
    st.set_page_config(
        page_title="AI Knowledge Assistant",
        page_icon="📚",
        layout="wide",
    )
    st.sidebar.title("AI Knowledge Assistant")
    st.sidebar.caption("Document-grounded academic assistance")
    st.sidebar.markdown(
        "[Open retrieval evaluation dashboard](http://127.0.0.1:8501)"
    )

    try:
        get_streamlit_api_client()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    chat_page = st.Page(
        render_chat,
        title="Chat",
        icon="💬",
        url_path="chat",
        default=True,
    )
    documents_page = st.Page(
        render_documents,
        title="Documents",
        icon="📄",
        url_path="documents",
    )
    page = st.navigation([chat_page, documents_page])
    page.run()


if __name__ == "__main__":
    main()
