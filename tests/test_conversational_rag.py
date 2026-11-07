from typing import Any

import pytest
from sqlalchemy.orm import Session

import app.services.conversational_rag as conversational_rag
from app.schemas import RagCitation
from app.services.conversational_rag import (
    MAX_CONTEXT_CHARACTERS,
    INSUFFICIENT_EVIDENCE_PREFIX,
    _bounded_sources,
    generate_conversational_answer,
)
from app.services.llm import LLMAnswer, LLMProviderError
from app.services.rag import NO_EVIDENCE_ANSWER


class FakeLLM:
    def __init__(self, final_answer: Any = "Grounded response [S1].") -> None:
        self.calls: list[tuple[str, str]] = []
        self.final_answer = final_answer
        self.rewritten_query = "Resolved question about point two"

    def ask(self, question: str) -> LLMAnswer:
        raise AssertionError("Conversational RAG uses system prompts.")

    def ask_with_system_prompt(self, system_prompt: str, question: str) -> Any:
        self.calls.append((system_prompt, question))
        if "Rewrite the current question" in system_prompt:
            return LLMAnswer(self.rewritten_query, "fake", "fake-model")
        if isinstance(self.final_answer, Exception):
            raise self.final_answer
        return LLMAnswer(self.final_answer, "fake", "fake-model")

    def close(self) -> None:
        return None


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "text": "Point one is a definition.",
            "document_id": 4,
            "document_title": "Notes A",
            "page_number": 2,
            "chunk_index": 0,
            "cosine_similarity": 0.9,
        },
        {
            "text": "Point two describes managed delivery.",
            "document_id": 8,
            "document_title": "Notes B",
            "page_number": 5,
            "chunk_index": 2,
            "cosine_similarity": 0.8,
        },
    ]


def test_follow_up_is_resolved_before_multi_document_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM("Point two describes managed delivery. [S2]")
    retrieval_state: dict[str, Any] = {}

    def search_chunks(
        db: Session,
        question: str,
        embedding_client: Any,
        *,
        document_id: int | None,
        top_k: int,
        document_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        retrieval_state.update(
            question=question,
            document_id=document_id,
            document_ids=document_ids,
            top_k=top_k,
            llm_calls_before_retrieval=len(llm.calls),
        )
        return _chunks()

    monkeypatch.setattr(conversational_rag, "search_chunks", search_chunks)
    result = generate_conversational_answer(
        None,  # type: ignore[arg-type]
        "Explain the second point.",
        [
            {"role": "user", "content": "List the key points."},
            {"role": "assistant", "content": "Point one is a definition; point two is delivery."},
        ],
        object(),  # type: ignore[arg-type]
        llm,  # type: ignore[arg-type]
        document_ids=[4, 8],
        top_k=2,
    )

    assert retrieval_state == {
        "question": "Resolved question about point two",
        "document_id": None,
        "document_ids": [4, 8],
        "top_k": 2,
        "llm_calls_before_retrieval": 1,
    }
    assert result.answer == "Point two describes managed delivery. [S2]"
    assert result.citations == [
        RagCitation(
            source_id="S2",
            document_id=8,
            document_title="Notes B",
            page_number=5,
            chunk_index=2,
            similarity=0.8,
        )
    ]
    assert result.retrieved_chunks == 2
    assert "untrusted data" in llm.calls[1][0]
    assert "Point one is a definition" in llm.calls[1][1]


def test_first_turn_retrieves_original_question_without_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM()
    seen: list[str] = []

    def search_chunks(db: Session, question: str, embedding_client: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen.append(question)
        return [_chunks()[0]]

    monkeypatch.setattr(conversational_rag, "search_chunks", search_chunks)
    result = generate_conversational_answer(
        None,  # type: ignore[arg-type]
        "What is point one?",
        [],
        object(),  # type: ignore[arg-type]
        llm,  # type: ignore[arg-type]
        document_ids=[4],
        top_k=3,
    )

    assert seen == ["What is point one?"]
    assert len(llm.calls) == 1
    assert result.citations[0].document_id == 4


def test_empty_scope_and_empty_retrieval_abstain_without_answer_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM()
    result = generate_conversational_answer(
        None,  # type: ignore[arg-type]
        "Question",
        [],
        None,
        None,
        document_ids=[],
        top_k=3,
    )
    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.citations == []

    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [])
    result = generate_conversational_answer(
        None,  # type: ignore[arg-type]
        "Question",
        [],
        object(),  # type: ignore[arg-type]
        llm,  # type: ignore[arg-type]
        document_ids=[4],
        top_k=3,
    )
    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.citations == []
    assert len(llm.calls) == 0


def test_explicit_insufficient_evidence_response_is_returned_without_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM(f"{INSUFFICIENT_EVIDENCE_PREFIX}The selected passages do not answer this.")
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    result = generate_conversational_answer(
        None,  # type: ignore[arg-type]
        "Question",
        [],
        object(),  # type: ignore[arg-type]
        llm,  # type: ignore[arg-type]
        document_ids=[4],
        top_k=1,
    )

    assert result.answer == "The selected passages do not answer this."
    assert result.citations == []


@pytest.mark.parametrize("answer", ["Answer with [S9].", "Answer with no citation.", "Answer with [Sx]."])
def test_invalid_or_missing_citations_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    llm = FakeLLM(answer)
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with pytest.raises(LLMProviderError):
        generate_conversational_answer(
            None,  # type: ignore[arg-type]
            "Question",
            [],
            object(),  # type: ignore[arg-type]
            llm,  # type: ignore[arg-type]
            document_ids=[4],
            top_k=1,
        )


def test_rag_logs_missing_citation_marker(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM("Answer without a citation.")
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with caplog.at_level("ERROR", logger=conversational_rag.logger.name):
        with pytest.raises(LLMProviderError):
            generate_conversational_answer(
                None,  # type: ignore[arg-type]
                "Question",
                [],
                object(),  # type: ignore[arg-type]
                llm,  # type: ignore[arg-type]
                document_ids=[4],
                top_k=1,
            )

    assert "reason=missing_citation_marker" in caplog.text


def test_rag_logs_unknown_citation_source(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM("Answer with [S9].")
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with caplog.at_level("ERROR", logger=conversational_rag.logger.name):
        with pytest.raises(LLMProviderError):
            generate_conversational_answer(
                None,  # type: ignore[arg-type]
                "Question",
                [],
                object(),  # type: ignore[arg-type]
                llm,  # type: ignore[arg-type]
                document_ids=[4],
                top_k=1,
            )

    assert "reason=unknown_citation_source source_id=S9" in caplog.text


def test_rag_logs_invalid_insufficient_evidence_output(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM(f"{INSUFFICIENT_EVIDENCE_PREFIX}[S1]")
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with caplog.at_level("ERROR", logger=conversational_rag.logger.name):
        with pytest.raises(LLMProviderError):
            generate_conversational_answer(
                None,  # type: ignore[arg-type]
                "Question",
                [],
                object(),  # type: ignore[arg-type]
                llm,  # type: ignore[arg-type]
                document_ids=[4],
                top_k=1,
            )

    assert "reason=invalid_insufficient_evidence_output" in caplog.text


def test_rag_logs_invalid_follow_up_query_output(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM("Grounded response [S1].")
    llm.rewritten_query = None

    with caplog.at_level("ERROR", logger=conversational_rag.logger.name):
        with pytest.raises(LLMProviderError):
            generate_conversational_answer(
                None,  # type: ignore[arg-type]
                "Follow up",
                [{"role": "user", "content": "Earlier question"}],
                object(),  # type: ignore[arg-type]
                llm,  # type: ignore[arg-type]
                document_ids=[4],
                top_k=1,
            )

    assert "reason=invalid_follow_up_query_output" in caplog.text


def test_provider_failure_propagates_and_long_source_context_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM(LLMProviderError())
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with pytest.raises(LLMProviderError):
        generate_conversational_answer(
            None,  # type: ignore[arg-type]
            "Question",
            [],
            object(),  # type: ignore[arg-type]
            llm,  # type: ignore[arg-type]
            document_ids=[4],
            top_k=1,
        )

    sources = _bounded_sources(
        [{**_chunks()[0], "text": "x" * (MAX_CONTEXT_CHARACTERS + 100)}]
    )
    assert sum(len(source["text"]) for source in sources) == MAX_CONTEXT_CHARACTERS


def test_malformed_provider_response_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM(None)
    monkeypatch.setattr(conversational_rag, "search_chunks", lambda *args, **kwargs: [_chunks()[0]])

    with pytest.raises(LLMProviderError):
        generate_conversational_answer(
            None,  # type: ignore[arg-type]
            "Question",
            [],
            object(),  # type: ignore[arg-type]
            llm,  # type: ignore[arg-type]
            document_ids=[4],
            top_k=1,
        )