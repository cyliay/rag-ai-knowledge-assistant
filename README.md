# MITA AI Knowledge Assistant

A FastAPI backend for managing MITA course document metadata, persisted in PostgreSQL.
The current version supports metadata records only; it does not ingest or process document files.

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
- `python-dotenv` for loading `.env`
- Pytest and HTTPX for automated tests

## Project structure

```text
app/
  main.py                 FastAPI application, startup, and root/health endpoints
  database.py             DATABASE_URL configuration, SQLAlchemy engine, and sessions
  models.py               SQLAlchemy Document model
  schemas.py              Pydantic document request and response schemas
  routes/
    documents.py          Document metadata REST endpoints
tests/
  test_main.py            Root and health endpoint tests
  test_documents.py       Document API tests using an isolated SQLite test database
.env.example              Example database URL with credential placeholders
requirements.txt           Python dependencies
README.md                  Project setup, API, and roadmap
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

Edit `.env` and set `DATABASE_URL` to your PostgreSQL connection string. Replace the
example username and password placeholders with your local PostgreSQL credentials.
Do not commit `.env` or put real credentials in `.env.example`.

### Run the FastAPI server

```powershell
uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive Swagger documentation is at
`http://127.0.0.1:8000/docs`.

The `documents` table is created automatically when the application starts.

## Current API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Returns the application name and version. |
| `GET` | `/health` | Returns the application health status. |
| `POST` | `/documents` | Creates course document metadata. |
| `GET` | `/documents` | Lists course document metadata. |
| `GET` | `/documents/{id}` | Retrieves a document metadata record by ID. |
| `DELETE` | `/documents/{id}` | Deletes a document metadata record by ID. |

## Run tests

With `.venv` activated, run:

```powershell
python -m pytest
```

The 7 automated tests currently pass. The document API tests use an isolated SQLite
database and do not require a running PostgreSQL server.

## Roadmap

- **M1 Backend & Database — Complete**
- **M2 Document Ingestion — Next**
- **M3 Docker**
- **M4 LLM Integration**
- **M5 RAG**
- **M6 MITA AI Assistant**
- **M7 Agentic AI**
- **M8 Production / AWS / CI-CD**
