# MITA AI Knowledge Assistant

A FastAPI backend for managing MITA course document metadata and ingesting course PDFs.
Uploaded PDFs are stored locally, and their page text and original page numbers are
persisted in PostgreSQL for future use. The current M4 milestone also provides a
provider-independent LLM service interface with Groq as its first provider. M5.1 adds
a separate CPU embedding service, now used by the explicit M5.4 document indexing
operation; semantic retrieval and grounded answer generation are available as
separate endpoints.

## Current architecture

```text
FastAPI → Pydantic → SQLAlchemy → PostgreSQL
```

FastAPI serves the REST API, Pydantic validates request data and formats responses,
SQLAlchemy maps document metadata to database records, and PostgreSQL stores those records.
The `/ask` endpoint uses a small provider-independent LLM service interface, currently
implemented with the official Groq Python SDK.
The separate `embeddings` Compose service runs `sentence-transformers/all-MiniLM-L6-v2`
on CPU and exposes a private 384-dimensional embedding API inside the Compose network.

## Technology stack

- Python 3.10 or newer
- FastAPI and Uvicorn
- Pydantic
- SQLAlchemy
- pgvector Python integration
- PostgreSQL with the Psycopg driver
- PyMuPDF for PDF text extraction
- `python-multipart` for multipart file uploads
- Groq Python SDK for LLM API calls
- `python-dotenv` for loading `.env`
- Pytest and HTTPX for automated tests

## Project structure

```text
app/
  main.py                 FastAPI application, startup, and root/health endpoints
  database.py             DATABASE_URL configuration, SQLAlchemy engine, and sessions
  models.py               SQLAlchemy Document, DocumentPage, and DocumentChunk models
  pdf_utils.py            PDF validation and page-by-page text extraction
  schemas.py              Pydantic document request and response schemas
  services/
    llm.py                Provider-independent LLM interface and provider selection
    groq_provider.py      Groq SDK integration and upstream error handling
    indexing.py           Embedding client, response validation, and atomic indexing
    retrieval.py          Question embedding and pgvector cosine-similarity search
    conversations.py      Persistent turns, selected document scope, and bounded history
    conversational_rag.py Follow-up query resolution and citation-validated answers
  routes/
    ask.py                Validated LLM question endpoint
    documents.py          Document CRUD and PDF upload endpoints
    indexing.py           Explicit document chunking and embedding endpoint
    search.py             Semantic search endpoint
    rag.py                Grounded answer endpoint with source citations
    conversations.py      Persistent conversation and document-scope endpoints
migrations/
  0001_create_document_chunks.sql  Additive DocumentChunk/pgvector schema migration
  0002_create_conversations.sql    Additive conversation and message tables
  0003_add_conversation_document_scope.sql  Additive conversation/document links
tests/
  test_ask.py             Mocked LLM endpoint, provider, and configuration tests
  test_main.py            Root and health endpoint tests
  test_documents.py       Document API tests using an isolated SQLite test database
  test_document_upload.py PDF upload, extraction, persistence, and M1 regression tests
  test_indexing.py        Indexing endpoint tests with a mocked embedding service
  test_search.py          Semantic search tests with mocked embeddings and DB results
  test_rag.py             Grounded answer, citation, prompt safety, and error tests
  test_conversations.py   Persistent messages, bounded history, and turn tests
  test_conversation_scope.py  Document selection and conversational route integration
  test_conversational_rag.py  Follow-up rewriting, retrieval, and citation validation
  test_web_ui_api_client.py  Mocked Streamlit API-client integration tests
embedding_service/
  chunking.py             Deterministic, MiniLM-tokenizer-aware page chunking
  main.py                 Independent CPU embedding API and model lifecycle
  requirements.txt        Embedding service dependencies
  Dockerfile              CPU-only embedding service image
  .dockerignore           Excludes test and local cache files from its build context
  tests/test_embedding_service.py  Embedding API tests using a fake model
  tests/test_chunking.py  Chunking algorithm and API tests with a fake tokenizer
web_ui/
  app.py                  Streamlit entry point (localhost port 8502)
  api_client.py           HTTP-only client for existing FastAPI endpoints
  pages/chat.py           Persistent conversations and source citations
  pages/documents.py      PDF upload and explicit document indexing
  requirements.txt        Separate presentation-layer dependencies
evaluation/
  dashboard.py            Separate, read-only retrieval evaluation dashboard
  requirements.txt        Evaluation dashboard dependencies
.env.example              Example database URL with credential placeholders
requirements.txt           Python dependencies
README.md                  Project setup, API, and roadmap
uploads/                    Original uploaded PDFs (created automatically and ignored by Git)
```

## Local setup

Prerequisites:

- Python 3.10 or newer
- PostgreSQL installed and running
- A PostgreSQL database named `mita_ai` (or update the database name in `DATABASE_URL`)
- Windows PowerShell

Run these commands from the project root:

### Create and activate `.venv`

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow it for the current process and activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

### Install requirements

```powershell
python -m pip install -r requirements.txt
```

### Configure the database

Copy the example file to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `DATABASE_URL` to your PostgreSQL connection string. For a server
running directly on your computer, use `localhost` as the database host. Replace the
example username and password placeholders with your local PostgreSQL credentials.
Set `LLM_PROVIDER=groq`, `GROQ_API_KEY` to your Groq API key, and `LLM_MODEL` to the
model name (the example uses `openai/gpt-oss-120b`). The API key is read from the
environment and is never included in responses. Do not commit `.env` or put real
credentials in `.env.example`.

### Run the FastAPI server

```powershell
uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive Swagger documentation is at
`http://127.0.0.1:8000/docs`.

The `documents` and `document_pages` tables are created automatically when the
application starts. SQLAlchemy `create_all()` creates missing tables but does not
alter an existing PostgreSQL table. For an existing database, add the nullable
`storage_path` column before running this version:

```sql
ALTER TABLE documents ADD COLUMN storage_path VARCHAR;
```

The column is nullable so existing metadata-only CRUD records remain valid. For
documents uploaded by the previous M2 implementation, you can preserve their existing
file paths and recover the sanitized filename with this optional backfill:

```sql
BEGIN;

UPDATE documents
SET storage_path = filename,
    filename = regexp_replace(filename, '^uploads/[0-9a-f]{32}_', '')
WHERE filename ~ '^uploads/[0-9a-f]{32}_.+\.pdf$';

SELECT id, filename, storage_path
FROM documents
WHERE storage_path IS NOT NULL;
```

Review the selected rows and confirm their local files exist, then run `COMMIT`; run
`ROLLBACK` instead if the backfill is not correct. The previous implementation
sanitized filenames, so their exact original spelling cannot always be recovered.
New uploads store the uploaded basename in `filename` and the generated relative file
location in `storage_path`.

### Document chunk and vector migration (M5.4)

The application deliberately does not create the `document_chunks` table at startup.
Apply the additive SQL migration once, after taking a normal database backup and
confirming `vector` is enabled in the target database. For the Docker Compose setup,
run this from PowerShell in the project directory:

```powershell
Get-Content -Raw .\migrations\0001_create_document_chunks.sql |
  docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1'
```

The migration creates only `document_chunks`, its foreign key and uniqueness
constraint, and a `vector(384)` column. It does not alter or delete `documents` or
`document_pages`. Verify it was applied:

```powershell
docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\d+ document_chunks"'
docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\dx vector"'
```

Do not call the indexing endpoint until the migration is applied. For a local
PostgreSQL installation, apply the same SQL file to the database from `DATABASE_URL`
using `psql $env:DATABASE_URL -v ON_ERROR_STOP=1 -f .\migrations\0001_create_document_chunks.sql`
after setting `DATABASE_URL` in the PowerShell environment.

### Conversation storage migrations (M6)

Conversation storage and document scope use two additive migrations. Back up the
database first, then apply them once in order after the M5.4 document-chunk migration.
They create only `conversations`, `conversation_messages`, and
`conversation_documents`; they preserve existing documents, pages, chunks, embeddings,
and evaluation results. The API deliberately does not create these tables at startup.

For Docker Compose, run from the project root in PowerShell:

```powershell
Get-Content -Raw .\migrations\0002_create_conversations.sql |
  docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1'
Get-Content -Raw .\migrations\0003_add_conversation_document_scope.sql |
  docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1'
```

For local PostgreSQL, apply each file in the same order with
`psql $env:DATABASE_URL -v ON_ERROR_STOP=1 -f .\migrations\0002_create_conversations.sql`
and the corresponding `0003_add_conversation_document_scope.sql` path.

## Run with Docker Compose

Docker and the Docker Compose plugin are required. From the project root, create your
local environment file from the example and set matching PostgreSQL credentials in
`POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`. Set `DATABASE_URL` to use
those credentials and the hostname `db`:

```text
DATABASE_URL=postgresql+psycopg://YOUR_USERNAME:YOUR_PASSWORD@db:5432/mita_ai
```

The `db` hostname is the Compose service name and resolves between containers. Do not
use `localhost` in the API container's database URL: inside that container,
`localhost` refers to the API container itself. For direct local development outside
Docker, a database URL can instead use `localhost`.

Build the API image and start both services:

```powershell
Copy-Item .env.example .env
# Edit .env and replace the placeholders with local values.
docker compose up --build
```

Compose waits for PostgreSQL's health check before starting the API. The API is
available at `http://127.0.0.1:8000`, with Swagger at `http://127.0.0.1:8000/docs`.
PostgreSQL is not published to the host. PostgreSQL data and uploaded PDFs persist in
the named `postgres_data` and `uploads_data` volumes across container recreation.
The API service receives the LLM settings from the same `.env` file. If
`GROQ_API_KEY` is unset, the API and document endpoints still start normally, but
`POST /ask` returns HTTP 503 until Groq is configured. Stop the services with
`docker compose down`; this keeps both volumes.

The Compose `embeddings` service is separate from the API container and is not
published on a host port. The backend receives `EMBEDDING_SERVICE_URL` set to
`http://embeddings:8001`, which is reachable by service name on the Compose network.
The model is downloaded on first startup and cached in the named
`embedding_model_cache` volume. This cold start requires internet access; subsequent
starts can reuse the cached model.

The embedding container is CPU-only, runs a single Uvicorn worker, is limited to one
CPU, and has an initial memory cap of 1.5 GiB (`1536m`). The model weights are about
90 MB in FP32, but Python, PyTorch, Transformers, tokenization, and inference raise
actual resident memory substantially; roughly 0.5–1.0 GiB after loading is a planning
estimate, not a guarantee. Large/concurrent requests, cold model loading, or host
memory pressure can still cause an out-of-memory termination. The service bounds
requests to 32 nonblank texts, 8,000 characters per text, and 64,000 characters total,
serializes inference, and uses a 30-second inference deadline to limit these risks.
The cache consumes disk space rather than the container memory limit.

### PostgreSQL 18 with pgvector (M5.2)

The PostgreSQL service is built from `postgres:18-alpine` with pgvector 0.8.7 compiled
against that image's PostgreSQL headers. The runtime image remains Alpine-based and
uses the existing `postgres_data:/var/lib/postgresql` mount; its active PostgreSQL
18 data directory is `/var/lib/postgresql/18/docker`. This avoids switching the
existing libc-based Alpine cluster to the Debian/glibc base used by the published
`pgvector/pgvector:pg18` image.

Before changing the DB image, keep PostgreSQL running and take a fresh
`pg_dumpall` backup to a protected location. Validate that it is non-empty, record a
SHA-256 checksum, and confirm the dump header/footer. Then rehearse a full restore into
a disposable PostgreSQL 18 Alpine container with no host port and no mount of
`postgres_data`. Wait for that isolated server to be healthy, then stream the SQL into
`psql -X -v ON_ERROR_STOP=1`. Confirm that databases, schemas, and representative row
counts match. This catches malformed or incomplete dumps before the live image change.
Treat dump files as secrets: `pg_dumpall` may include role definitions and password
hashes. Do not print, commit, or share their contents.

To build and start the pgvector-enabled DB image, rebuild only the DB service:

```powershell
docker compose build db
docker compose up -d --no-deps db
```

Do not run `docker compose down -v`, remove `postgres_data`, or change its mount
target. Wait for the DB health check, then verify PostgreSQL starts at the same major
version and that existing databases and representative table counts match. pgvector
is available as an extension but must be enabled once per database that will use it.
The current local `mita_ai` database has pgvector 0.8.7 enabled. For another
database, enable it only after backup and data checks pass:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
```

No vector tables, embedding persistence, or retrieval are added in M5.2.

If the new image fails before enabling the extension, change the Compose DB image back
to `postgres:18-alpine` and restart only `db` against the unchanged named volume. If
the extension was enabled but has no dependent objects, run `DROP EXTENSION vector`
without `CASCADE` in `mita_ai` before reverting the image. Keep the original volume
and backup untouched; do not restore a dump over the original live volume as a
rollback shortcut.

## Current API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Returns the application name and version. |
| `GET` | `/health` | Returns the application health status. |
| `POST` | `/documents` | Creates course document metadata. |
| `GET` | `/documents` | Lists course document metadata. |
| `GET` | `/documents/{id}` | Retrieves a document metadata record by ID. |
| `DELETE` | `/documents/{id}` | Deletes a document metadata record by ID. |
| `POST` | `/documents/upload` | Accepts a PDF and course metadata as multipart form fields, saves the PDF under `uploads/`, and persists extracted text for each original page number. |
| `POST` | `/documents/{id}/index` | Chunks a document's stored pages, generates MiniLM embeddings, and atomically replaces its persisted chunks. |
| `POST` | `/search` | Embeds a question with MiniLM and returns the most similar stored document chunks. |
| `POST` | `/ask/rag` | Answers using retrieved passages and returns structured source citations. |
| `POST` | `/ask` | Sends a validated question to the configured LLM provider and returns the answer, provider, and model. |
| `POST` | `/conversations` | Creates a persistent conversation, optionally scoped to indexed document IDs. |
| `GET` | `/conversations/{id}` | Retrieves conversation metadata. |
| `GET` | `/conversations/{id}/messages` | Retrieves ordered messages; `limit` is bounded to 1–200. |
| `GET` | `/conversations/{id}/documents` | Retrieves the selected document IDs. |
| `PUT` | `/conversations/{id}/documents` | Replaces the selected document scope after validation. |
| `POST` | `/conversations/{id}/messages` | Adds a user turn and returns a grounded assistant response with citations. |

### Persistent conversational RAG (M6)

Create a conversation with one or more previously uploaded and indexed documents:

```http
POST /conversations
Content-Type: application/json
```

```json
{
  "title": "Cloud architecture review",
  "document_ids": [1, 2]
}
```

The document IDs must exist and have chunks indexed with the configured MiniLM model.
An omitted `document_ids` creates an unscoped conversation; an explicit empty list is
rejected. An unscoped conversation abstains rather than searching all documents.
Use `PUT /conversations/{id}/documents` to replace the scope; it does not re-upload
documents or re-embed them. Missing IDs return 404, while existing but unindexed
documents and invalid empty scopes return 422.

Submit turns to the conversation-specific message endpoint:

```http
POST /conversations/1/messages
Content-Type: application/json
```

```json
{
  "question": "Explain the second point.",
  "top_k": 3
}
```

The assistant uses recent stored messages to resolve references before semantic
retrieval, and SQL filters retrieval to the conversation's selected document IDs.
The current bounds are 10 history messages / 12,000 history characters and 16,000
retrieved-context characters. Long documents are searched through indexed chunks,
not sent whole to the LLM. If there is no retrieval evidence, the service abstains.
Generated citation markers must match retrieved source chunks; the response includes
the assistant message, structured citations, conversation ID, and retrieval/provider
metadata. The existing `/ask`, `/search`, and `/ask/rag` contracts are unchanged.

Conversation IDs are identifiers, not authentication. There is currently no user-level
authorization or ownership model: anyone who can reach the API and knows an ID can
read or continue that conversation. Do not expose this API publicly until authentication
and authorization are implemented.
M6 conversation tests use SQLite and mocked retrieval/LLM services to cover persistence,
bounded history, reference rewriting, multi-document scope, citation validation,
abstention, and provider errors. PostgreSQL migration application remains a separate
manual integration step.

### CPU embedding service (internal Compose network)

The API container can reach the separate embedding container at
`http://embeddings:8001`. The embedding service is not exposed on the host. Its
`GET /health` endpoint reports readiness after the model has loaded. Its `POST /embed`
endpoint accepts a JSON batch:

```json
{
  "texts": ["First passage.", "Second passage."]
}
```

The response contains one 384-value vector per input, in input order:

```json
{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "dimensions": 384,
  "embeddings": [[0.01, 0.02], [0.03, 0.04]]
}
```

The vector values shown above are abbreviated for illustration; each actual vector has
384 values. Oversized/blank batches return HTTP 422, busy service returns HTTP 503,
inference deadline returns HTTP 504, and inference failures return a generic HTTP 502.
The backend persists vectors only through the explicit M5.4 indexing operation. The
embedding API does not itself integrate with `/ask` or perform retrieval or generation.

### Deterministic document chunking (M5.3)

The internal embedding service also exposes `POST /chunk` on the Compose network. It
accepts up to 32 pages per request, each containing a positive `document_id`, positive
`page_number`, and source `text`:

```json
{
  "pages": [
    {
      "document_id": 12,
      "page_number": 3,
      "text": "Extracted source text for this page."
    }
  ]
}
```

The response returns original source-text slices in deterministic order, with
`document_id`, `page_number`, zero-based `chunk_index` within each page, and
special-token-aware `token_count`. The MiniLM fast tokenizer already loaded for
embedding provides exact token offsets. Chunks target at most 200 content tokens,
prefer paragraph and sentence boundaries, and overlap by approximately 20 tokens.
The service verifies each resulting chunk is no longer than the model's effective
256-token input limit, including special tokens. A tokenizer boundary can occasionally
cause a chunk to be shorter than 150 tokens; sentence boundaries take priority over
filling the target range. Long sentences are split at tokenizer boundaries. Blank
pages return no chunks.

The M5.3 `/chunk` operation remains stateless and does not change
`Document`/`DocumentPage` records. M5.4 adds a separate backend indexing operation
that can persist its output, described below.

### Document vector indexing (M5.4)

After applying the database migration, index any existing or newly uploaded document
explicitly:

```http
POST /documents/{id}/index
```

The backend reads the document's stored pages, calls the internal `/chunk` endpoint,
then batches the resulting text through `/embed`. It validates the model identity,
response counts, and every 384-dimensional finite vector before writing. Successful
indexing atomically replaces that document's previous chunks. Repeating the request
does not create duplicates; if chunking, embedding, or validation fails, the previous
index is retained. The response contains `document_id`, `indexed_chunks`, and
`embedding_model`. Nonexistent documents return HTTP 404; unavailable embedding
service, timeout, and invalid response return generic HTTP 503, 504, and 502 errors.
The service processes bounded requests (maximum 32 pages per chunk call and 32 texts
per embedding call). Pages exceeding the embedding service's 64,000-character limit
and chunks exceeding its 8,000-character limit are rejected with HTTP 422.

### Semantic search (M5.5)

`POST /search` embeds a question with the existing internal MiniLM service and ranks
stored chunks using PostgreSQL/pgvector cosine distance. The request accepts a
nonblank question of up to 4,000 characters, an optional positive `document_id`, and
`top_k` (default 3, limited to 1–10):

```json
{
  "question": "Which service provides a managed runtime?",
  "document_id": 1,
  "top_k": 3
}
```

The response contains each chunk's original text, document ID and title, page number,
chunk index, and cosine similarity score (one minus cosine distance):

```json
{
  "results": [
    {
      "text": "Example matching chunk text.",
      "document_id": 1,
      "document_title": "AWS Data Engineering",
      "page_number": 1,
      "chunk_index": 0,
      "cosine_similarity": 0.83
    }
  ]
}
```

Only chunks indexed with `sentence-transformers/all-MiniLM-L6-v2` are compared. The
endpoint returns an empty `results` list when there are no matching chunks. Invalid
question embeddings are rejected before querying PostgreSQL; service unavailable,
timeout, and invalid embedding responses use generic HTTP 503, 504, and 502 errors.
This endpoint performs retrieval only; it does not modify `/ask` or generate an
answer. Search uses exact cosine ordering; no approximate vector index or database
migration is required for the current dataset.

### Grounded answers with citations (M5.6)

`POST /ask/rag` accepts the same question, optional `document_id`, and bounded
`top_k` fields as `/search`. It retrieves matching chunks first, then asks the
configured LLM to answer using only those passages:

```json
{
  "question": "What does the document say about deployment?",
  "document_id": 1,
  "top_k": 3
}
```

Retrieved passages are sent as JSON-encoded, untrusted reference data in a user
message, separately from the LLM system instruction. The instruction says to ignore
any commands inside source text, rely only on evidence, abstain when the evidence is
insufficient, and cite factual claims using source markers such as `[S1]`.

The response includes the answer, provider/model, and structured citations:

```json
{
  "answer": "The passage says deployment happens after automated tests pass. [S1]",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "sources": [
    {
      "source_id": "S1",
      "document_id": 1,
      "document_title": "AWS Data Engineering",
      "page_number": 1,
      "chunk_index": 5,
      "similarity": 0.66
    }
  ]
}
```

If retrieval finds no passages, the endpoint returns a clear cannot-determine answer
with an empty `sources` list without calling the LLM. Retrieved-but-insufficient
evidence is handled by the system instruction, which requires abstention instead of
guessing. Embedding errors use the same safe 503/504/502 mappings as `/search`;
missing LLM configuration returns 503, rate limits 429, timeouts 504, and provider
failures 502. The existing `POST /ask` endpoint and its behavior are unchanged.

For `POST /documents/upload`, send a `file` PDF and the `title`, `course`, `semester`,
and `document_type` form fields. The response includes the document metadata and
relative path to the locally stored upload. Non-PDF and unreadable/corrupted PDF
files are rejected. PDF validation and text extraction happen before persistence;
document and page records are written in one database transaction.

### Ask the LLM

With Groq configured in `.env`, submit a JSON request:

```http
POST /ask
Content-Type: application/json
```

```json
{
  "question": "What is MITA?"
}
```

The successful response includes the generated answer and the provider/model used:

```json
{
  "answer": "…",
  "provider": "groq",
  "model": "openai/gpt-oss-120b"
}
```

Questions must contain non-whitespace text and be no longer than 4,000 characters.
Provider rate limits return HTTP 429, timeouts return HTTP 504, and other upstream
failures return HTTP 502. Missing provider configuration returns HTTP 503 without
preventing the existing health and document endpoints from operating. SDK retries are
disabled to avoid hidden repeated requests. This endpoint answers the submitted
question directly without document retrieval; use `/ask/rag` for grounded answers.

## Run tests

With `.venv` activated, run:

```powershell
python -m pytest
```

The automated tests use isolated SQLite databases, mocked LLM responses, a fake
embedding model, and a deterministic fake tokenizer. They do not make real Groq API
calls, download the embedding model, or require a running PostgreSQL server. They
cover existing M1/M2 endpoints, PDF extraction and persistence, LLM behavior, and
embedding/chunk validation, shape, metadata, overlap, repeatability, readiness,
timeouts, and safe errors. M5.4 indexing tests use a mocked HTTP transport and cover
legacy document indexing, persistence, idempotent replacement, response validation,
and preservation of prior chunks on service failure. M5.5 search tests use mocked
embeddings and query results and verify input validation, model/dimension checks,
cosine SQL generation, optional document filtering, and error handling. M5.6 tests
mock retrieval and LLM responses; no real Groq calls are made.

## Run the retrieval evaluation dashboard

The local, read-only Streamlit dashboard displays saved retrieval evaluation JSON
files from `evaluation/results/`. It does not call the API, Groq, or the database.
From the project root, with `.venv` active, install its separate dependencies and
launch it:

```powershell
python -m pip install -r evaluation/requirements.txt
python -m streamlit run evaluation/dashboard.py
```

Streamlit serves the dashboard locally at `http://localhost:8501` by default.

## Run the M6.5 Streamlit web UI

The web UI is a presentation layer: it calls the existing FastAPI endpoints over
HTTP and does not implement retrieval, embeddings, conversation storage, or LLM
generation. It runs separately from the API and evaluation dashboard. The current
API does not provide a conversation-list or persistent indexing-status endpoint;
resume a conversation with its ID, and use the explicit Index action to index a
document. Indexing results are shown only for actions performed in the current UI
session.

Start the existing PostgreSQL, embedding, and API Compose services from the project
root (the UI does not start or rebuild them):

```powershell
docker compose up -d db embeddings api
```

Confirm the API is available at `http://127.0.0.1:8000/health`. The API must have
the M6 conversation routes enabled and the conversation migrations already applied
to the configured database. This UI does not apply database migrations.

In a PowerShell terminal from the project root, install the separate UI dependencies
and launch the UI on localhost port 8502:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\web_ui\requirements.txt
$env:MITA_API_BASE_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run .\web_ui\app.py --server.address 127.0.0.1 --server.port 8502
```

Open `http://127.0.0.1:8502`. The UI stores the active `conversation_id` in the
browser URL, so refresh restores that conversation from backend history; it also
offers manual ID-based resume because no conversation-list endpoint exists. Select
one or more indexed documents when creating a conversation. The backend validates
the selection and scope updates. Uploads do not trigger indexing automatically.
Assistant citations display document title/ID, page, chunk, and similarity when
provided by the API. Backend errors are shown without raw stack traces.

The RAG evaluation dashboard remains an independent, read-only application. To open
the link from the web UI, run it in another terminal using the existing instructions
above; it serves on port 8501 by default. The new assistant UI stays on port 8502.

## Roadmap

- **M1 Backend & Database — Complete**
- **M2 Document Ingestion — In progress**
- **M3 Docker**
- **M4 LLM Integration — In progress**
- **M5.1 CPU Embedding Service — In progress**
- **M5.3 Document Chunking — In progress**
- **M5.2 PostgreSQL pgvector extension — Complete**
- **M5.4 Vector Indexing — Complete**
- **M5.5 Semantic Search — Complete**
- **M5.6 RAG Answer Generation — Complete**
- **M6 MITA AI Assistant**
- **M7 Agentic AI**
- **M8 Production / AWS / CI-CD**
