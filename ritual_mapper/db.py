"""Postgres connection helpers."""
from pathlib import Path

import psycopg

from ritual_mapper.config import settings

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def connect() -> psycopg.Connection:
    """Open a connection with pgvector types registered."""
    raise NotImplementedError("TODO: psycopg.connect + pgvector.psycopg.register_vector")


def init_db() -> None:
    """Apply sql/001_schema.sql."""
    raise NotImplementedError


def reset_pipeline_tables() -> None:
    """Truncate everything downstream of events so the pipeline can rerun cleanly."""
    raise NotImplementedError
