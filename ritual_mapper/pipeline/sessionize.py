"""Step 1: split each user's event stream into sessions by idle gap (see sql/sessionize.sql).

Done in SQL because it is a textbook window-function problem and the events never have to
leave Postgres. An idle gap is the simplest session boundary that matches how people work:
a pause of more than N minutes usually means a new task.
"""
import psycopg

from ritual_mapper.db import SQL_DIR, reset_pipeline_tables


def sessionize(conn: psycopg.Connection, gap_minutes: int) -> int:
    """Fill event_sessions and sessions. Returns number of sessions.

    Resets every downstream table first: new sessions make old embeddings/clusters/labels stale.
    """
    reset_pipeline_tables(conn)
    for stmt in (SQL_DIR / "sessionize.sql").read_text().split(";\n"):
        if stmt.strip():
            conn.execute(stmt, {"gap_minutes": gap_minutes})
    return conn.execute("SELECT count(*) FROM sessions").fetchone()[0]


def normalize_step(app: str, action: str) -> str:
    """'SAP', 'Search_Vendor' -> 'sap:search_vendor'. Targets are never part of the sequence.
    Python twin of the SQL expression, used where steps are built outside the database."""
    return f"{app.lower()}:{action.lower()}"
