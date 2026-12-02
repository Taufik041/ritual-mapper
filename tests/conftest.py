"""Shared DB fixture: each test runs inside a transaction that is rolled back, so tests can
TRUNCATE and insert freely without touching the real generated dataset."""
import psycopg
import pytest

from ritual_mapper.db import connect


@pytest.fixture
def conn():
    try:
        c = connect()
    except psycopg.OperationalError:
        pytest.skip("database unreachable (docker compose up -d)")
    c.execute("TRUNCATE events CASCADE")
    yield c
    c.rollback()
    c.close()


def add_events(conn, rows):
    """rows: (id, user_id, ts, app, action[, target])"""
    for r in rows:
        conn.execute("INSERT INTO events (id, user_id, ts, app, action, target) VALUES (%s,%s,%s,%s,%s,%s)",
                     (*r, None) if len(r) == 5 else r)
