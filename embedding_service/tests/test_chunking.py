import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

import embedding_service.main as embedding_app
from embedding_service.chunking import (
    CHUNK_OVERLAP_TOKENS,
    MAX_CHUNK_TOKENS,
    MODEL_MAX_TOKENS,
    PageText,
    chunk_pages,
)


class FakeMiniLMTokenizer:
    is_fast = True

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
        truncation: bool,
    ) -> dict[str, list]:
        offsets = [
            (match.start(), match.end())
            for match in re.finditer(r"\w+|[^\w\s]", text)
        ]
        input_ids = list(range(len(offsets) + (2 if add_special_tokens else 0)))
        if return_offsets_mapping:
            return {"offset_mapping": offsets}
        return {"input_ids": input_ids}


def test_chunks_prefer_sentence_boundaries_and_preserve_metadata() -> None:
    tokenizer = FakeMiniLMTokenizer()
    text = " ".join(f"word{i}." for i in range(240))
    page = PageText(document_id=71, page_number=4, text=text)

    chunks = chunk_pages([page], tokenizer)

    assert len(chunks) > 1
    assert all(chunk.document_id == 71 for chunk in chunks)
    assert all(chunk.page_number == 4 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text.endswith(".") for chunk in chunks[:-1])
    assert all(chunk.token_count <= MODEL_MAX_TOKENS for chunk in chunks)


def test_chunks_overlap_by_approximately_twenty_tokens() -> None:
    tokenizer = FakeMiniLMTokenizer()
    text = " ".join(f"word{i}" for i in range(450))
    chunks = chunk_pages(
        [PageText(document_id=1, page_number=1, text=text)],
        tokenizer,
    )

    token_sets = [
        re.findall(r"\w+|[^\w\s]", chunk.text)
        for chunk in chunks
    ]
    for previous, current in zip(token_sets, token_sets[1:]):
        overlap = 0
        for size in range(1, min(len(previous), len(current)) + 1):
            if previous[-size:] == current[:size]:
                overlap = size
        assert overlap == CHUNK_OVERLAP_TOKENS


def test_long_sentence_is_split_without_exceeding_chunk_budget() -> None:
    tokenizer = FakeMiniLMTokenizer()
    text = " ".join(f"term{i}" for i in range(430))

    chunks = chunk_pages(
        [PageText(document_id=2, page_number=3, text=text)],
        tokenizer,
    )

    assert len(chunks) > 1
    assert all(chunk.token_count <= MAX_CHUNK_TOKENS + 2 for chunk in chunks)
    assert all(chunk.text in text for chunk in chunks)


@pytest.mark.parametrize("text", ["", " \t\n  "])
def test_empty_pages_produce_no_chunks(text: str) -> None:
    chunks = chunk_pages(
        [PageText(document_id=5, page_number=6, text=text)],
        FakeMiniLMTokenizer(),
    )

    assert chunks == []


def test_paragraph_boundaries_are_preferred() -> None:
    tokenizer = FakeMiniLMTokenizer()
    paragraphs = [
        " ".join(f"p{paragraph}word{i}" for i in range(120))
        for paragraph in range(3)
    ]
    text = "\n\n".join(paragraphs)

    chunks = chunk_pages(
        [PageText(document_id=9, page_number=2, text=text)],
        tokenizer,
    )

    assert len(chunks) > 1
    assert chunks[0].text == paragraphs[0]
    assert chunks[1].text.endswith(paragraphs[1])


def test_chunk_text_preserves_page_edge_whitespace() -> None:
    text = " \n  Source text stays unchanged. \t\n"

    chunks = chunk_pages(
        [PageText(document_id=5, page_number=1, text=text)],
        FakeMiniLMTokenizer(),
    )

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_repeated_chunking_is_deterministic() -> None:
    tokenizer = FakeMiniLMTokenizer()
    page = PageText(
        document_id=13,
        page_number=7,
        text=" ".join(f"stable{i}" for i in range(300)),
    )

    assert chunk_pages([page], tokenizer) == chunk_pages([page], tokenizer)


class FakeModel:
    def __init__(self) -> None:
        self.tokenizer = FakeMiniLMTokenizer()

    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        return [[0.0] * embedding_app.EMBEDDING_DIMENSIONS for _ in texts]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(embedding_app, "load_embedding_model", FakeModel)

    with TestClient(embedding_app.app) as test_client:
        yield test_client


def test_chunk_endpoint_returns_page_metadata_and_original_text(
    client: TestClient,
) -> None:
    response = client.post(
        "/chunk",
        json={
            "pages": [
                {"document_id": 31, "page_number": 8, "text": "A useful sentence."},
                {"document_id": 31, "page_number": 9, "text": "   "},
            ]
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["model"] == embedding_app.MODEL_NAME
    assert result["chunks"] == [
        {
            "document_id": 31,
            "page_number": 8,
            "chunk_index": 0,
            "text": "A useful sentence.",
            "token_count": 6,
        }
    ]


def test_chunk_endpoint_validates_identifiers_and_batch_size(
    client: TestClient,
) -> None:
    invalid_identifier = client.post(
        "/chunk",
        json={"pages": [{"document_id": 0, "page_number": 1, "text": "text"}]},
    )
    oversized_batch = client.post(
        "/chunk",
        json={
            "pages": [
                {"document_id": 1, "page_number": page, "text": "text"}
                for page in range(1, embedding_app.MAX_BATCH_SIZE + 2)
            ]
        },
    )

    assert invalid_identifier.status_code == 422
    assert oversized_batch.status_code == 422
