"""Versioned migration engine: fresh, legacy, idempotent and SQLAlchemy paths."""
import sqlite3

import pytest

from app import db as app_db
from app.migrations import (
    LATEST_VERSION,
    LEDGER_TABLE,
    MIGRATIONS,
    Migration,
    SQLAlchemyAdapter,
    SQLiteAdapter,
    run_migrations,
)


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def ledger_versions(conn) -> list[int]:
    return [row[0] for row in conn.execute(f"SELECT version FROM {LEDGER_TABLE} ORDER BY version")]


def schema_map(conn) -> dict[str, list[str]]:
    tables = {}
    for (name,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ):
        safe = name.replace('"', '""')
        tables[name] = sorted(row[1] for row in conn.execute(f'PRAGMA table_info("{safe}")'))
    return tables


def add_nickname(adapter) -> None:
    if not adapter.column_exists("users", "nickname"):
        adapter.execute("ALTER TABLE users ADD COLUMN nickname TEXT NOT NULL DEFAULT ''")


NICKNAME = Migration(LATEST_VERSION + 1, "test-add-nickname", add_nickname)


def test_fresh_database_applies_every_migration(tmp_path):
    conn = connect(tmp_path / "fresh.db")
    applied = run_migrations(SQLiteAdapter(conn))
    assert applied == [m.version for m in MIGRATIONS]
    assert ledger_versions(conn) == [m.version for m in MIGRATIONS]
    assert conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
    ).fetchone()
    conn.close()


def test_rerun_applies_nothing_and_keeps_ledger_rows(tmp_path):
    conn = connect(tmp_path / "rerun.db")
    adapter = SQLiteAdapter(conn)
    run_migrations(adapter)
    before = [tuple(row) for row in conn.execute(
        f"SELECT version, name, applied_at FROM {LEDGER_TABLE} ORDER BY version"
    )]
    assert run_migrations(adapter) == []
    after = [tuple(row) for row in conn.execute(
        f"SELECT version, name, applied_at FROM {LEDGER_TABLE} ORDER BY version"
    )]
    assert before == after
    conn.close()


def test_legacy_database_baselines_then_applies_new_migration(tmp_path):
    conn = connect(tmp_path / "legacy.db")
    conn.executescript(app_db.SCHEMA)  # database created before versioning
    conn.execute(
        "INSERT INTO users(id,email,password_hash,full_name,created_at) "
        "VALUES ('usr_1','a@example.com','h','A','2026-01-01T00:00:00Z')"
    )
    assert not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (LEDGER_TABLE,)
    ).fetchone()

    applied = run_migrations(SQLiteAdapter(conn), list(MIGRATIONS) + [NICKNAME])
    assert applied == [*[m.version for m in MIGRATIONS], NICKNAME.version]
    assert any(row[1] == "nickname" for row in conn.execute("PRAGMA table_info(users)"))
    # Data written before the migration system survives the upgrade.
    assert conn.execute("SELECT nickname FROM users WHERE id='usr_1'").fetchone()[0] == ""

    assert run_migrations(SQLiteAdapter(conn), list(MIGRATIONS) + [NICKNAME]) == []
    conn.close()


def test_migration_skips_change_already_present_in_models_schema(tmp_path):
    # A fresh production database is built from the SQLAlchemy models, which may
    # already contain a later migration's change. The guard must skip it.
    conn = connect(tmp_path / "drifted.db")
    conn.executescript(app_db.SCHEMA)
    conn.execute("ALTER TABLE users ADD COLUMN nickname TEXT NOT NULL DEFAULT ''")
    applied = run_migrations(SQLiteAdapter(conn), list(MIGRATIONS) + [NICKNAME])
    assert applied == [*[m.version for m in MIGRATIONS], NICKNAME.version]
    columns = [row[1] for row in conn.execute("PRAGMA table_info(users)")]
    assert columns.count("nickname") == 1
    conn.close()


def test_migrated_schema_matches_schema_script(tmp_path):
    direct = connect(tmp_path / "direct.db")
    direct.executescript(app_db.SCHEMA)
    migrated = connect(tmp_path / "migrated.db")
    run_migrations(SQLiteAdapter(migrated))
    migrated_schema = schema_map(migrated)
    migrated_schema.pop(LEDGER_TABLE)
    assert migrated_schema == schema_map(direct)
    direct.close()
    migrated.close()


def test_duplicate_versions_are_rejected(tmp_path):
    conn = connect(tmp_path / "dupes.db")
    migrations = [
        Migration(1, "one", lambda adapter: None),
        Migration(1, "one-again", lambda adapter: None),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        run_migrations(SQLiteAdapter(conn), migrations)
    conn.close()


def test_conftest_database_is_migrated():
    with app_db.session() as conn:
        assert ledger_versions(conn) == [m.version for m in MIGRATIONS]


def test_token_version_migration_runs_on_sqlalchemy_path_only(tmp_path):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path / 'tokenver.db'}")
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE TABLE users (id INTEGER PRIMARY KEY)"))
    run_migrations(SQLAlchemyAdapter(engine))
    with engine.begin() as conn:
        columns = [row[1] for row in conn.execute(sqlalchemy.text("PRAGMA table_info(users)"))]
        versions = [row[0] for row in conn.execute(
            sqlalchemy.text(f"SELECT version FROM {LEDGER_TABLE} ORDER BY version"))]
    assert "token_version" in columns
    assert versions == [m.version for m in MIGRATIONS]
    engine.dispose()


def test_sqlalchemy_adapter_uses_the_same_ledger(tmp_path):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path / 'prod.db'}")
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL)"
        ))

    def add_note(adapter):
        if not adapter.column_exists("users", "note"):
            adapter.execute("ALTER TABLE users ADD COLUMN note TEXT NOT NULL DEFAULT ''")

    migrations = list(MIGRATIONS) + [Migration(LATEST_VERSION + 1, "test-add-note", add_note)]
    adapter = SQLAlchemyAdapter(engine)
    assert run_migrations(adapter, migrations) == [m.version for m in migrations]
    assert run_migrations(adapter, migrations) == []

    with engine.begin() as conn:
        versions = [row[0] for row in conn.execute(
            sqlalchemy.text(f"SELECT version FROM {LEDGER_TABLE} ORDER BY version")
        )]
        columns = [row[1] for row in conn.execute(sqlalchemy.text("PRAGMA table_info(users)"))]
    assert versions == [m.version for m in migrations]
    assert columns.count("note") == 1
    engine.dispose()
