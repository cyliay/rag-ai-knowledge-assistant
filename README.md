# MITA AI Knowledge Assistant

A FastAPI backend for managing MITA course document metadata and ingesting course PDFs.
Uploaded PDFs are stored locally, and their page text and original page numbers are
persisted in PostgreSQL for future use.

## Current architecture

```text
FastAPI → Pydantic → SQLAlchemy → PostgreSQL
```

FastAPI serves the REST API, Pydantic validates request data and formats responses,
SQLAlchemy maps document metadata to database records, and PostgreSQL stores those records.

## Technology stack

- Python 3.10 or newer
- FastAPI and Uvicorn
- Pydantic
- SQLAlchemy
- PostgreSQL with the Psycopg driver
- PyMuPDF for PDF text extraction
- `python-multipart` for multipart file uploads
- `python-dotenv` for loading `.env`
- Pytest and HTTPX for automated tests

## Project structure

```text
app/
  main.py                 FastAPI application, startup, and root/health endpoints
  database.py             DATABASE_URL configuration, SQLAlchemy engine, and sessions
  models.py               SQLAlchemy Document and DocumentPage models
  pdf_utils.py            PDF validation and page-by-page text extraction
  schemas.py              Pydantic document request and response schemas
  routes/
    documents.py          Document CRUD and PDF upload endpoints
tests/
  test_main.py            Root and health endpoint tests
  test_documents.py       Document API tests using an isolated SQLite test database
  test_document_upload.py PDF upload, extraction, persistence, and M1 regression tests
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
Do not commit `.env` or put real credentials in `.env.example`.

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
Stop the services with `docker compose down`; this keeps both volumes.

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

For `POST /documents/upload`, send a `file` PDF and the `title`, `course`, `semester`,
and `document_type` form fields. The response includes the document metadata and
relative path to the locally stored upload. Non-PDF and unreadable/corrupted PDF
files are rejected. PDF validation and text extraction happen before persistence;
document and page records are written in one database transaction.

## Run tests

With `.venv` activated, run:

```powershell
python -m pytest
```

The automated tests use isolated SQLite databases and do not require a running
PostgreSQL server. They cover the existing M1 endpoints as well as PDF upload,
page-by-page text extraction, metadata and page persistence, and invalid file rejection.

## Roadmap

- **M1 Backend & Database — Complete**
- **M2 Document Ingestion — In progress**
- **M3 Docker**
- **M4 LLM Integration**
- **M5 RAG**
- **M6 MITA AI Assistant**
- **M7 Agentic AI**
- **M8 Production / AWS / CI-CD**
