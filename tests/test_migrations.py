from pathlib import Path

from sqlalchemy import create_engine, text

from app.migrations import run_migrations


def _write_migrations(directory: Path) -> None:
    (directory / "0000_first.sql").write_text(
        "CREATE TABLE base_table (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )
    (directory / "0001_second.sql").write_text(
        "CREATE TABLE second_table (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )


def test_fresh_database_applies_migrations_in_order(tmp_path: Path) -> None:
    migration_dir = tmp_path / "migrations"
    migration_dir.mkdir()
    _write_migrations(migration_dir)
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'fresh.db'}")

    assert run_migrations(engine, migration_dir) == ["0000", "0001"]
    with engine.connect() as connection:
        assert connection.execute(
            text(
                "SELECT version FROM schema_migrations "
                "ORDER BY version"
            )
        ).scalars().all() == ["0000", "0001"]


def test_existing_schema_is_recorded_without_reexecution(tmp_path: Path) -> None:
    migration_dir = tmp_path / "migrations"
    migration_dir.mkdir()
    (migration_dir / "0000_first.sql").write_text(
        "CREATE TABLE documents (id INTEGER PRIMARY KEY);"
        "CREATE TABLE document_pages (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )
    (migration_dir / "0001_second.sql").write_text(
        "CREATE TABLE document_chunks (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'existing.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE documents (id INTEGER PRIMARY KEY)"))
        connection.execute(text("CREATE TABLE document_pages (id INTEGER PRIMARY KEY)"))
        connection.execute(text("CREATE TABLE document_chunks (id INTEGER PRIMARY KEY)"))

    assert run_migrations(engine, migration_dir) == ["0000", "0001"]
    assert run_migrations(engine, migration_dir) == []


def test_repeated_execution_is_a_no_op(tmp_path: Path) -> None:
    migration_dir = tmp_path / "migrations"
    migration_dir.mkdir()
    _write_migrations(migration_dir)
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'repeat.db'}")

    run_migrations(engine, migration_dir)
    assert run_migrations(engine, migration_dir) == []
    with engine.connect() as connection:
        assert connection.execute(
            text("SELECT COUNT(*) FROM schema_migrations")
        ).scalar_one() == 2
