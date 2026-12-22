# RAG AI Knowledge Assistant

RAG AI Knowledge Assistant is a local FastAPI and Streamlit application for indexing
course PDFs and answering questions with grounded, source-cited conversational RAG.
It is a completed M1-M6 portfolio project; later agentic-AI and production features
are intentionally outside the current scope.

## System Architecture

```mermaid
flowchart LR
    subgraph presentation["Presentation Layer"]
        chat["Streamlit Chat UI<br/>Port 8502"]
        dashboard["Streamlit Evaluation Dashboard<br/>Port 8501"]
    end

    subgraph application["Application Layer"]
        api["FastAPI Backend<br/>Port 8000"]
        rag["Conversational RAG<br/>Orchestration"]
    end

    subgraph processing["AI Processing Layer"]
        ingestion["PDF Ingestion<br/>PyMuPDF"]
        embeddings["MiniLM Embedding<br/>Service"]
        retrieval["Semantic Retrieval<br/>Document Filtering"]
    end

    subgraph persistence["Persistence Layer"]
        database["PostgreSQL<br/>+ pgvector"]
        files["Local PDF Storage"]
        results["Saved Evaluation<br/>Results"]
    end

    subgraph external["External AI Service"]
        groq["Groq LLM API"]
    end

    chat -->|"upload, index, ask,<br/>manage conversations"| api
    dashboard -->|"read evaluation results"| results

    api -->|"document upload"| ingestion
    ingestion -->|"PDF files"| files
    ingestion -->|"pages and chunks"| embeddings
    embeddings -->|"vectors"| database
    ingestion -->|"document metadata<br/>and page text"| database

    api -->|"questions and scopes"| rag
    rag -->|"query embedding"| embeddings
    embeddings -->|"query vector"| retrieval
    retrieval -->|"ranked chunks<br/>and filters"| database
    database -->|"conversation history"| rag
    retrieval -->|"grounded context"| rag
    rag -->|"grounded prompt"| groq
    groq -->|"generated answer"| rag
    rag -->|"answer and citations"| api
    api -->|"chat response"| chat

    database -->|"retrieval evaluation data"| results

    classDef presentationNode fill:#eef4ff,stroke:#4472c4,color:#172033
    classDef applicationNode fill:#edf8f1,stroke:#3a8f5b,color:#172033
    classDef processingNode fill:#fff7e6,stroke:#c88719,color:#172033
    classDef persistenceNode fill:#f3efff,stroke:#7652a8,color:#172033
    classDef externalNode fill:#fff0f0,stroke:#c94c4c,color:#172033

    class chat,dashboard presentationNode
    class api,rag applicationNode
    class ingestion,embeddings,retrieval processingNode
    class database,files,results persistenceNode
    class groq externalNode
```

The document-ingestion flow starts in the Streamlit interface and passes through
FastAPI to PyMuPDF extraction. Page text is chunked, embedded by the internal
MiniLM service, and stored with document metadata, pages, chunks, and vectors in
PostgreSQL with pgvector. Uploaded PDFs are retained in local storage.

The conversational RAG flow starts with a question from the Streamlit chat UI.
FastAPI loads bounded conversation history and the optional document scope, creates
a query embedding, retrieves ranked chunks from pgvector, and sends grounded
context to Groq. The generated answer returns through FastAPI with source
document and page citations. The separate evaluation dashboard reads saved
retrieval-evaluation results rather than calling the live chat pipeline.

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

Clone the repository:

```powershell
git clone https://github.com/cyliay/rag-ai-knowledge-assistant.git
cd rag-ai-knowledge-assistant
```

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
