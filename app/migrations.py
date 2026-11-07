"""Explicit, lightweight database migration management."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Connection, Engine, inspect, text


MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
_VERSION_PATTERN = re.compile(r"^(?P<version>\d+)_.*\.sql$")


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    path: Path


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    migrations: list[Migration] = []
    for path in sorted(directory.glob("*.sql")):
        match = _VERSION_PATTERN.match(path.name)
        if match is None:
            raise ValueError(f"Migration filename must start with a numeric version: {path.name}")
        migrations.append(
            Migration(
                version=match.group("version"),
                name=path.name,
                path=path,
            )
        )
    if len({migration.version for migration in migrations}) != len(migrations):
        raise ValueError("Migration versions must be unique.")
    return migrations


def _create_tracking_table(connection: Connection) -> None:
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version VARCHAR(20) PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
    )


def _applied_versions(connection: Connection) -> set[str]:
    rows = connection.execute(text("SELECT version FROM schema_migrations")).scalars()
    return set(rows)


def _legacy_schema_is_present(connection: Connection, version: str) -> bool:
    tables = set(inspect(connection).get_table_names())
    inspector = inspect(connection)
    required_tables = {
        "0000": {"documents", "document_pages"},
        "0001": {"document_chunks"},
        "0002": {"conversations", "conversation_messages"},
        "0003": {"conversation_documents"},
    }
    required = required_tables.get(version)
    if required is not None:
        return required.issubset(tables)
    if version == "0004":
        return "storage_path" in {
            column["name"] for column in inspector.get_columns("documents")
        }
    return False


def _execute_script(connection: Connection, script: str) -> None:
    statements = [
        statement.strip()
        for statement in re.split(r";\s*(?:\r?\n|$)", script)
        if statement.strip() and statement.strip().upper() not in {"BEGIN", "COMMIT"}
    ]
    for statement in statements:
        connection.exec_driver_sql(statement)


def run_migrations(
    engine: Engine,
    directory: Path = MIGRATIONS_DIR,
) -> list[str]:
    """Apply pending migrations and return versions newly recorded as applied."""
    migrations = discover_migrations(directory)
    newly_applied: list[str] = []

    with engine.begin() as connection:
        _create_tracking_table(connection)
        applied = _applied_versions(connection)
        for migration in migrations:
            if migration.version in applied:
                continue

            if not _legacy_schema_is_present(connection, migration.version):
                _execute_script(connection, migration.path.read_text(encoding="utf-8"))

            connection.execute(
                text(
                    """
                    INSERT INTO schema_migrations (version, name)
                    VALUES (:version, :name)
                    """
                ),
                {"version": migration.version, "name": migration.name},
            )
            newly_applied.append(migration.version)
            applied.add(migration.version)

    return newly_applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply pending AI Knowledge Assistant migrations.")
    parser.add_argument(
        "--database-url",
        help="Database URL. Defaults to DATABASE_URL loaded by app.database.",
    )
    args = parser.parse_args()

    if args.database_url:
        from sqlalchemy import create_engine

        engine = create_engine(args.database_url)
    else:
        from app.database import get_engine

        engine = get_engine()

    applied = run_migrations(engine)
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database schema is already up to date.")


if __name__ == "__main__":
    main()
