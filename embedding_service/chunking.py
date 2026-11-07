import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

MODEL_MAX_TOKENS = 256
MAX_CHUNK_TOKENS = 200
CHUNK_OVERLAP_TOKENS = 20

_BOUNDARY_PATTERN = re.compile(r'(?:[.!?]["\'”’)]*\s+|\n\s*\n+)')


class OffsetTokenizer(Protocol):
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
        truncation: bool,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class PageText:
    document_id: int
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    token_count: int


class ChunkingError(ValueError):
    pass


def _get_offsets(tokenizer: OffsetTokenizer, text: str) -> list[tuple[int, int]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = encoded["offset_mapping"]
    if offsets and isinstance(offsets[0], Sequence):
        offsets = offsets[0] if offsets and isinstance(offsets[0][0], Sequence) else offsets
    return [(int(start), int(end)) for start, end in offsets if end > start]


def _count_model_tokens(tokenizer: OffsetTokenizer, text: str) -> int:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=False,
        truncation=False,
    )
    input_ids = encoded["input_ids"]
    if input_ids and isinstance(input_ids[0], Sequence):
        input_ids = input_ids[0]
    return len(input_ids)


def _preferred_boundaries(
    text: str,
    offsets: list[tuple[int, int]],
) -> set[int]:
    starts = [start for start, _ in offsets]
    boundaries = {0, len(offsets)}
    for match in _BOUNDARY_PATTERN.finditer(text):
        boundary = match.end()
        token_boundary = next(
            (index for index, start in enumerate(starts) if start >= boundary),
            len(offsets),
        )
        if token_boundary > 0:
            boundaries.add(token_boundary)
    return boundaries


def chunk_pages(
    pages: Sequence[PageText],
    tokenizer: OffsetTokenizer,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []

    for page in pages:
        if not page.text.strip():
            continue

        offsets = _get_offsets(tokenizer, page.text)
        if not offsets:
            continue

        boundaries = _preferred_boundaries(page.text, offsets)
        chunk_start = 0
        page_chunk_index = 0

        while chunk_start < len(offsets):
            hard_end = min(chunk_start + MAX_CHUNK_TOKENS, len(offsets))
            preferred_ends = [
                boundary
                for boundary in boundaries
                if chunk_start < boundary <= hard_end
            ]
            chunk_end = max(preferred_ends) if preferred_ends else hard_end

            char_start = 0 if chunk_start == 0 else offsets[chunk_start][0]
            char_end = (
                len(page.text)
                if chunk_end == len(offsets)
                else offsets[chunk_end - 1][1]
            )
            chunk_text = page.text[char_start:char_end]
            model_token_count = _count_model_tokens(tokenizer, chunk_text)
            if model_token_count > MODEL_MAX_TOKENS:
                raise ChunkingError("Chunk exceeds the model token limit.")

            chunks.append(
                TextChunk(
                    document_id=page.document_id,
                    page_number=page.page_number,
                    chunk_index=page_chunk_index,
                    text=chunk_text,
                    token_count=model_token_count,
                )
            )
            page_chunk_index += 1

            if chunk_end == len(offsets):
                break
            chunk_start = max(chunk_start + 1, chunk_end - CHUNK_OVERLAP_TOKENS)

    return chunks
