import asyncio
import logging
import math
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from embedding_service.chunking import (
    MAX_CHUNK_TOKENS,
    ChunkingError,
    PageText,
    chunk_pages,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
MAX_BATCH_SIZE = 32
MAX_TEXT_LENGTH = 8_000
MAX_TOTAL_CHARACTERS = 64_000
INFERENCE_TIMEOUT_SECONDS = 30.0
INFERENCE_SLOT_WAIT_SECONDS = 1.0

logger = logging.getLogger(__name__)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, texts: list[str]) -> list[str]:
        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not be blank.")
        if any(len(text) > MAX_TEXT_LENGTH for text in texts):
            raise ValueError("Each text must be 8,000 characters or fewer.")
        if sum(map(len, texts)) > MAX_TOTAL_CHARACTERS:
            raise ValueError("The request exceeds the total text limit.")
        return texts


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[list[float]]


class ChunkPageRequest(BaseModel):
    document_id: int = Field(gt=0)
    page_number: int = Field(gt=0)
    text: str = Field(max_length=MAX_TOTAL_CHARACTERS)


class ChunkRequest(BaseModel):
    pages: list[ChunkPageRequest] = Field(min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("pages")
    @classmethod
    def validate_pages(cls, pages: list[ChunkPageRequest]) -> list[ChunkPageRequest]:
        if sum(len(page.text) for page in pages) > MAX_TOTAL_CHARACTERS:
            raise ValueError("The request exceeds the total text limit.")
        return pages


class TextChunkResponse(BaseModel):
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    token_count: int


class ChunkResponse(BaseModel):
    model: str
    chunks: list[TextChunkResponse]


def load_embedding_model() -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256
    if not getattr(model.tokenizer, "is_fast", False):
        raise RuntimeError("The MiniLM fast tokenizer is required for chunking.")
    return model


def _encode_texts(model: Any, texts: list[str]) -> list[list[float]]:
    encoded = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=min(len(texts), MAX_BATCH_SIZE),
    )
    rows = encoded.tolist() if hasattr(encoded, "tolist") else encoded
    if len(rows) != len(texts):
        raise ValueError("Embedding output count does not match input count.")

    embeddings: list[list[float]] = []
    for row in rows:
        vector = [float(value) for value in row]
        if len(vector) != EMBEDDING_DIMENSIONS or not all(
            math.isfinite(value) for value in vector
        ):
            raise ValueError("Embedding output has an invalid shape.")
        embeddings.append(vector)
    return embeddings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.embedding_model = load_embedding_model()
    app.state.embedding_tokenizer = app.state.embedding_model.tokenizer
    app.state.inference_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="embedding",
    )
    app.state.inference_slot = asyncio.Semaphore(1)
    try:
        yield
    finally:
        app.state.inference_executor.shutdown(wait=True)


app = FastAPI(title="AI Knowledge Assistant Embedding Service", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "embedding_model", None) is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready.")
    return {"status": "ready"}


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: Request, payload: EmbedRequest) -> EmbedResponse:
    model = getattr(request.app.state, "embedding_model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready.")

    inference_slot: asyncio.Semaphore = request.app.state.inference_slot
    try:
        await asyncio.wait_for(
            inference_slot.acquire(),
            timeout=INFERENCE_SLOT_WAIT_SECONDS,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="Embedding service is busy. Please try again.",
        ) from exc

    loop = asyncio.get_running_loop()
    inference = loop.run_in_executor(
        request.app.state.inference_executor,
        _encode_texts,
        model,
        payload.texts,
    )
    inference.add_done_callback(
        lambda _: loop.call_soon_threadsafe(inference_slot.release)
    )

    try:
        embeddings = await asyncio.wait_for(
            asyncio.shield(inference),
            timeout=INFERENCE_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Embedding request timed out.",
        ) from exc
    except Exception as exc:
        logger.error("Embedding inference failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Embedding generation failed.",
        ) from exc

    return EmbedResponse(
        model=MODEL_NAME,
        dimensions=EMBEDDING_DIMENSIONS,
        embeddings=embeddings,
    )


@app.post("/chunk", response_model=ChunkResponse)
def chunk(request: Request, payload: ChunkRequest) -> ChunkResponse:
    tokenizer = getattr(request.app.state, "embedding_tokenizer", None)
    if tokenizer is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready.")

    pages = [
        PageText(
            document_id=page.document_id,
            page_number=page.page_number,
            text=page.text,
        )
        for page in payload.pages
    ]
    try:
        chunks = chunk_pages(pages, tokenizer)
    except ChunkingError as exc:
        logger.error("Chunking failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Text chunking failed.",
        ) from exc

    return ChunkResponse(
        model=MODEL_NAME,
        chunks=[
            TextChunkResponse(
                document_id=item.document_id,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                text=item.text,
                token_count=item.token_count,
            )
            for item in chunks
        ],
    )
