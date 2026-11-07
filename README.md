# AI Knowledge Assistant

AI Knowledge Assistant is a local FastAPI and Streamlit application for indexing
course PDFs and answering questions with grounded, source-cited conversational RAG.
It is a completed M1-M6 portfolio project; later agentic-AI and production features
are intentionally outside the current scope.

## System Architecture

```mermaid
flowchart TB
    subgraph presentation["Presentation Layer"]
        chat["Streamlit Chat UI<br/>localhost:8502"]
        eval["Streamlit Evaluation Dashboard<br/>localhost:8501"]
    end

    subgraph api["API & Application Layer"]
        fastapi["FastAPI Backend<br/>localhost:8000"]
        routes["Document, Indexing, Search,<br/>RAG, and Conversation Routes"]
        orchestration["Conversational RAG<br/>and Conversation Memory"]
    end

    subgraph rag["Document Processing & RAG Layer"]
        upload["PDF Upload and<br/>Page Extraction"]
        chunk["Deterministic Page Chunking"]
        embed["MiniLM Embedding Service<br/>Docker: embeddings:8001"]
        retrieve["Semantic Retrieval<br/>and Document Filtering"]
        citations["Grounded Response<br/>with Source Citations"]
    end

    subgraph storage["Data & Vector Storage Layer"]
        postgres[("PostgreSQL<br/>+ pgvector")]
        records["Documents, Pages, Chunks,<br/>Conversations, Messages"]
    end

    subgraph external["External AI Services"]
        groq["Groq LLM API"]
    end

    chat -->|"upload PDFs, ask questions,<br/>manage conversations"| fastapi
    eval -->|"read saved evaluation runs"| evaldata["Evaluation Results JSON"]
    fastapi --> routes
    routes --> upload
    routes --> orchestration
    upload -->|"page text"| chunk
    chunk -->|"texts for vectors"| embed
    embed -->|"384-dim embeddings"| postgres
    upload -->|"PDF metadata and pages"| postgres
    routes --> retrieve
    retrieve -->|"filtered ranked chunks"| postgres
    postgres -->|"conversation history"| orchestration
    orchestration -->|"question + retrieved context"| retrieve
    orchestration -->|"grounded prompt"| groq
    groq -->|"answer text"| citations
    retrieve -->|"source chunks"| citations
    citations -->|"answer and citations"| fastapi
    fastapi -->|"JSON responses"| chat
    postgres --> records
    records --> evaldata
    evaldata --> eval

    classDef local fill:#e8f1fb,stroke:#2563eb,color:#111827
    classDef docker fill:#e8f7ee,stroke:#16a34a,color:#111827
    classDef externalNode fill:#fff4e5,stroke:#ea580c,color:#111827
    class chat,eval,fastapi,routes,orchestration,upload,chunk,retrieve,citations,postgres,records,evaldata local
    class embed docker
    class groq externalNode
```

The local Streamlit chat sends PDF uploads, questions, and conversation actions to
the FastAPI backend. Uploaded PDFs are extracted page by page, chunked, embedded by
the Dockerized MiniLM service, and persisted with metadata and vectors in PostgreSQL.
For a question, conversational RAG loads bounded conversation history, applies the
optional document scope, retrieves ranked chunks with pgvector, and sends grounded
context to Groq. The response is returned with source document and page citations.
The evaluation dashboard is a separate local Streamlit process that reads saved
retrieval-evaluation JSON results.

The diagram treats Streamlit and the evaluation runner as local application processes,
the API, embedding service, and PostgreSQL as local Docker/Compose services, and Groq
as the only external cloud API. The evaluation-results connection represents the
implemented saved-results workflow rather than a live dashboard query to FastAPI.

- **FastAPI** exposes document, indexing, search, RAG, and conversation APIs.
- **Pydantic** validates API input and output.
- **SQLAlchemy** manages relational models and sessions.
- **PostgreSQL + pgvector** stores metadata, pages, chunks, conversations, and vectors.
- **MiniLM** creates 384-dimensional document and query embeddings through the internal
  CPU embedding service.
- **Groq** generates grounded answers when configured.
- **Streamlit** provides the chat and document-management interfaces.

## Implemented capabilities

- M1: PostgreSQL document metadata CRUD.
- M2: PDF validation, page-by-page extraction, and local PDF storage.
- M3: Docker Compose services for API, PostgreSQL/pgvector, and embeddings.
- M4: Provider-independent LLM interface with Groq integration.
- M5: deterministic chunking, MiniLM embeddings, pgvector search, grounded answers,
  citations, and retrieval evaluation.
- M6: persistent conversations, bounded history, follow-up questions, multi-document
  retrieval, optional document filtering, and Streamlit chat.

Not implemented: PDF chunk generation in the browser, LangChain, LangGraph, autonomous
agents, public authentication, AWS/S3 deployment, or production hosting.

## Project structure

```text
app/
  main.py                 FastAPI application and service lifecycle
  database.py             DATABASE_URL, SQLAlchemy engine, and sessions
  migrations.py           Explicit schema migration runner and tracking
  models.py               SQLAlchemy models and relationships
  pdf_utils.py            PDF validation and page extraction
  schemas.py              Pydantic API schemas
  routes/                 Document, indexing, search, RAG, and conversation endpoints
  services/               Embeddings, retrieval, LLM, RAG, and conversation orchestration
migrations/
  0000_create_base_schema.sql       Fresh-install document/page schema
  0001_create_document_chunks.sql   Chunk and pgvector schema
  0002_create_conversations.sql     Conversation and message schema
  0003_add_conversation_document_scope.sql
  0004_add_document_storage_path.sql Compatibility column for existing databases
tests/                    Unit and API tests, including migration tests
embedding_service/        CPU MiniLM embedding and deterministic chunking service
web_ui/                   Streamlit chat and document-management application
evaluation/               Retrieval dataset, runner, saved results, and dashboard
compose.yaml              API, embedding service, database, and persistent volumes
requirements.txt          Backend dependencies
```

## Local setup

Prerequisites:

- Python 3.10+
- PostgreSQL with the pgvector extension
- Windows PowerShell, or an equivalent shell

Create and activate the virtual environment on Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Configure environment variables without committing secrets:

```powershell
Copy-Item .env.example .env
```

Set `DATABASE_URL`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` in `.env`.
Set `LLM_PROVIDER=groq`, `GROQ_API_KEY`, and `LLM_MODEL` only when using live Groq
generation. Never put real credentials in `.env.example` or source control.

### Initialize or upgrade the database

Migrations are explicit and are **not** executed automatically when FastAPI starts.
Run this command after configuring `.env`:

```powershell
python -m app.migrations
```

The runner creates `schema_migrations`, applies SQL files in numeric order, and records
each successful version. Existing databases are detected safely: tables created by the
previous manual migration process are recorded as applied instead of being re-executed.
The runner never drops, truncates, or resets application tables.

For Docker:

```powershell
docker compose up -d
docker compose run --rm api python -m app.migrations
```

The existing database name, Docker image identifier, local repository path, and named
volumes are intentionally preserved for compatibility. Do not rename them as part of
normal application setup.

### Run the API

```powershell
uvicorn app.main:app --reload
```

- API: <http://127.0.0.1:8000>
- Health: <http://127.0.0.1:8000/health>
- Swagger: <http://127.0.0.1:8000/docs>

The API expects the schema to have been initialized explicitly before document,
indexing, or conversation operations are used.

## API endpoints

- `GET /`
- `GET /health`
- `POST /documents`
- `POST /documents/upload`
- `GET /documents`
- `GET /documents/{document_id}`
- `DELETE /documents/{document_id}`
- `POST /documents/{document_id}/index`
- `POST /search`
- `POST /ask`
- `POST /ask/rag`
- `POST /conversations`
- `GET /conversations/{conversation_id}`
- `GET /conversations/{conversation_id}/messages`
- `POST /conversations/{conversation_id}/messages`
- `GET|PUT /conversations/{conversation_id}/documents`

Upload stores the original PDF under `uploads/`, extracts each page, and persists the
page number and text. Indexing is an explicit operation that chunks pages, calls the
MiniLM service, and stores vectors in PostgreSQL.

## Streamlit applications

Start the chat and document-management UI:

```powershell
python -m streamlit run web_ui/app.py --server.port 8502
```

Open <http://127.0.0.1:8502>. The chat page creates conversations automatically,
searches all indexed documents by default, supports optional document filters, restores
conversation history, and renders source document/page citations.

Start the read-only retrieval evaluation dashboard separately:

```powershell
python -m streamlit run evaluation/dashboard.py --server.port 8501
```

The dashboard reads saved evaluation JSON files and displays Recall@K, MRR, mean,
median, and maximum retrieval latency, request failures, per-question sources, and
historical comparisons. These metrics evaluate retrieval, not generated-answer
faithfulness or citation truthfulness.

## Tests

Run the full automated suite:

```powershell
python -m pytest -q
```

The current suite contains 143 passing tests in the validated baseline, including
API behavior, PDF ingestion, embeddings, retrieval, RAG validation, conversations,
Streamlit API-client behavior, and migration tracking. Tests use isolated SQLite
databases and mocked external services where appropriate.

## Known limitations and security

- No authentication or authorization is implemented.
- Upload size and request-rate limits are not configured.
- Groq requires a valid API key and network access; live provider calls are not needed
  for the automated tests.
- Database migrations are lightweight SQL files rather than a full migration framework.
- Dependency versions are not pinned.
- The default API binding is local-only; public deployment requires additional security,
  secrets management, TLS, observability, and access controls.
- Retrieval evaluation does not measure answer correctness or faithfulness.
