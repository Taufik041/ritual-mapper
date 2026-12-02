"""Postgres connection helpers."""
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from ritual_mapper.config import settings

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def connect(*, vector: bool = True, autocommit: bool = False) -> psycopg.Connection:
    """Open a connection. Registers the pgvector type unless vector=False
    (needed only before the extension exists, i.e. inside init_db)."""
    conn = psycopg.connect(settings.database_url, autocommit=autocommit)
    if vector:
        register_vector(conn)
    return conn


def init_db() -> None:
    """Apply sql/001_schema.sql (idempotent: every statement uses IF NOT EXISTS)."""
    schema = (SQL_DIR / "001_schema.sql").read_text()
    with connect(vector=False, autocommit=True) as conn:
        conn.execute(schema)


# Tables the pipeline writes. llm_cache is deliberately not here: it should survive reruns.
PIPELINE_TABLES = ["event_sessions", "sessions", "session_embeddings",
                   "session_clusters", "cluster_labels"]


def reset_pipeline_tables(conn: psycopg.Connection) -> None:
    """Truncate everything downstream of events so the pipeline can rerun cleanly.
    Takes the caller's connection so it can be part of a bigger transaction."""
    conn.execute(f"TRUNCATE {', '.join(PIPELINE_TABLES)}")
