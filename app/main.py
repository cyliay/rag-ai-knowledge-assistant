import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database import Base, get_engine
from app.models import Conversation, ConversationMessage, Document, DocumentPage
from app.routes.conversations import router as conversations_router
from app.routes.ask import router as ask_router
from app.routes.documents import router as documents_router
from app.routes.indexing import router as indexing_router
from app.routes.rag import router as rag_router
from app.routes.search import router as search_router
from app.services.indexing import EmbeddingServiceClient
from app.services.llm import LLMConfigurationError, create_llm_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(
        bind=get_engine(),
        tables=[Document.__table__, DocumentPage.__table__],
    )
    app.state.llm_service = None
    app.state.embedding_client = None
    try:
        app.state.llm_service = create_llm_service()
    except LLMConfigurationError:
        pass

    embedding_service_url = os.getenv("EMBEDDING_SERVICE_URL")
    if embedding_service_url:
        app.state.embedding_client = EmbeddingServiceClient(embedding_service_url)

    try:
        yield
    finally:
        if app.state.llm_service is not None:
            app.state.llm_service.close()
        if app.state.embedding_client is not None:
            app.state.embedding_client.close()


app = FastAPI(
    title="MITA AI Knowledge Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(documents_router)
app.include_router(indexing_router)
app.include_router(search_router)
app.include_router(rag_router)
app.include_router(conversations_router)
app.include_router(ask_router)


@app.get("/")
def read_root() -> dict[str, str]:
    return {
        "application": "MITA AI Knowledge Assistant",
        "version": "0.1.0",
    }


@app.get("/health")
def read_health() -> dict[str, str]:
    return {"status": "healthy"}
