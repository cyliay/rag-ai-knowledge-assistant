from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database import Base, get_engine
from app.routes.ask import router as ask_router
from app.routes.documents import router as documents_router
from app.services.llm import LLMConfigurationError, create_llm_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=get_engine())
    app.state.llm_service = None
    try:
        app.state.llm_service = create_llm_service()
    except LLMConfigurationError:
        pass

    try:
        yield
    finally:
        if app.state.llm_service is not None:
            app.state.llm_service.close()


app = FastAPI(
    title="MITA AI Knowledge Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(documents_router)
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
