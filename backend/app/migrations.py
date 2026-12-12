"""Versioned schema migrations shared by both database paths.

The device runtime is stdlib SQLite (``app.db``); production is SQLAlchemy on
PostgreSQL (``app.database``). Both use the same ``schema_migrations`` ledger
and the same runner, so a schema change is written once, numbered, and applied
exactly once per database.

Rules for new migrations:
- Append only. Never edit a migration that may already be applied.
- Make ``up`` idempotent: check ``table_exists``/``column_exists`` first.
  Fresh production databases are built from the SQLAlchemy models and may
  already contain the change.
- Prefer single statements through ``execute`` so both paths can run them;
  ``executescript`` exists only on the SQLite path, and parameter placeholders
  differ (``?`` tuples on SQLite, ``:name`` dicts on SQLAlchemy).
"""
from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Iterator

LEDGER_TABLE = "schema_migrations"

LEDGER_SQL = f"""
CREATE TABLE IF NOT EXISTS {LEDGER_TABLE} (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    up: Callable[["BaseAdapter"], None]


class BaseAdapter:
    """Minimal connection surface a migration may rely on."""

    kind = ""

    def execute(self, sql: str, params: Iterable | dict = ()) -> None:
        raise NotImplementedError

    def executescript(self, script: str) -> None:
        raise NotImplementedError(f"executescript is not supported on the {self.kind} path")

    def table_exists(self, table: str) -> bool:
        raise NotImplementedError

    def column_exists(self, table: str, column: str) -> bool:
        raise NotImplementedError

    def applied_versions(self) -> list[int]:
        raise NotImplementedError

    def record(self, migration: Migration) -> None:
        raise NotImplementedError

    @contextlib.contextmanager
    def step(self) -> Iterator["BaseAdapter"]:
        """One migration plus its ledger row as a unit."""
        yield self


class SQLiteAdapter(BaseAdapter):
    """Adapter over a stdlib ``sqlite3.Connection`` (autocommit mode)."""

    kind = "sqlite"

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def execute(self, sql: str, params: Iterable | dict = ()) -> None:
        self.conn.execute(sql, tuple(params) if not isinstance(params, dict) else params)

    def executescript(self, script: str) -> None:
        self.conn.executescript(script)

    def table_exists(self, table: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def column_exists(self, table: str, column: str) -> bool:
        if not self.table_exists(table):
            return False
        safe = table.replace('"', '""')
        return any(row[1] == column for row in self.conn.execute(f'PRAGMA table_info("{safe}")'))

    def applied_versions(self) -> list[int]:
        if not self.table_exists(LEDGER_TABLE):
            self.execute(LEDGER_SQL)
        return [row[0] for row in self.conn.execute(
            f"SELECT version FROM {LEDGER_TABLE} ORDER BY version"
        )]

    def record(self, migration: Migration) -> None:
        self.execute(
            f"INSERT INTO {LEDGER_TABLE}(version, name, applied_at) VALUES (?, ?, ?)",
            (migration.version, migration.name, _now()),
        )
        self.conn.commit()

    @contextlib.contextmanager
    def step(self) -> Iterator["SQLiteAdapter"]:
        yield self
        self.conn.commit()


class SQLAlchemyAdapter(BaseAdapter):
    """Adapter over a SQLAlchemy ``Engine`` (production PostgreSQL path).

    ``sqlalchemy`` is imported lazily so the device runtime never needs it.
    """

    kind = "sqlalchemy"

    def __init__(self, engine):
        self.engine = engine
        self._conn = None

    def _require_conn(self):
        if self._conn is None:
            raise RuntimeError("migration statements must run inside run_migrations()")
        return self._conn

    def execute(self, sql: str, params: Iterable | dict = ()) -> None:
        from sqlalchemy import text

        conn = self._require_conn()
        conn.execute(text(sql), dict(params) if params else {})

    def table_exists(self, table: str) -> bool:
        from sqlalchemy import inspect

        return inspect(self._require_conn()).has_table(table)

    def column_exists(self, table: str, column: str) -> bool:
        from sqlalchemy import inspect

        conn = self._require_conn()
        inspector = inspect(conn)
        if not inspector.has_table(table):
            return False
        return any(col["name"] == column for col in inspector.get_columns(table))

    def applied_versions(self) -> list[int]:
        from sqlalchemy import text

        with self.engine.begin() as conn:
            conn.execute(text(LEDGER_SQL))
            rows = conn.execute(text(f"SELECT version FROM {LEDGER_TABLE} ORDER BY version")).all()
        return [row[0] for row in rows]

    def record(self, migration: Migration) -> None:
        from sqlalchemy import text

        conn = self._require_conn()
        conn.execute(
            text(f"INSERT INTO {LEDGER_TABLE}(version, name, applied_at) "
                 "VALUES (:version, :name, :applied_at)"),
            {"version": migration.version, "name": migration.name, "applied_at": _now()},
        )

    @contextlib.contextmanager
    def step(self) -> Iterator["SQLAlchemyAdapter"]:
        with self.engine.begin() as conn:
            self._conn = conn
            try:
                yield self
            finally:
                self._conn = None


def _validate(migrations: list[Migration]) -> None:
    versions = [m.version for m in migrations]
    if len(set(versions)) != len(versions):
        raise ValueError(f"duplicate migration versions: {sorted(versions)}")
    if any(v < 1 for v in versions):
        raise ValueError("migration versions must be positive integers")


def run_migrations(adapter: BaseAdapter, migrations: list[Migration] | None = None) -> list[int]:
    """Apply every unapplied migration in order. Returns the versions applied."""
    ordered = sorted(MIGRATIONS if migrations is None else migrations, key=lambda m: m.version)
    _validate(ordered)
    applied = set(adapter.applied_versions())
    newly_applied: list[int] = []
    for migration in ordered:
        if migration.version in applied:
            continue
        with adapter.step():
            migration.up(adapter)
            adapter.record(migration)
        newly_applied.append(migration.version)
    return newly_applied


def _baseline(adapter: BaseAdapter) -> None:
    """Version 1 is the schema as it existed before versioning.

    On SQLite it is the idempotent ``SCHEMA`` script, so pre-versioning
    databases are adopted without losing data. On the SQLAlchemy path the
    tables already come from ``Base.metadata.create_all``; the migration only
    records the baseline.
    """
    if adapter.kind == "sqlite":
        from .db import SCHEMA

        adapter.executescript(SCHEMA)


def _add_token_version(adapter: BaseAdapter) -> None:
    """JWT revocation counter (production path). The SQLite path revokes by
    deleting rows from its ``sessions`` table instead, so it is left untouched."""
    if adapter.kind != "sqlalchemy":
        return
    if not adapter.column_exists("users", "token_version"):
        adapter.execute("ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0")


MIGRATIONS: list[Migration] = [
    Migration(1, "baseline-schema", _baseline),
    Migration(2, "user-token-version", _add_token_version),
]

LATEST_VERSION = MIGRATIONS[-1].version
