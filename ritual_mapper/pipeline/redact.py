"""Step 2: remove PII from targets before anything is sent to an LLM or stored downstream.

v1: regex for emails, phone numbers, invoice/claim/ticket/charge/employee ids, and person names
(capitalised-bigram heuristic). v2: Microsoft Presidio.

Why regex: the formats are known, it's fast, deterministic and testable. Names are the weak
spot, so the name rule is deliberately greedy: any run of 2+ capitalised words is redacted.
That over-redacts ("Welcome John Smith" -> "<PERSON>", vendor names too), which is the right
trade-off here: a missed name leaks PII to an external API, an extra <PERSON> costs nothing
because clustering never looks at targets.
"""
import re

import psycopg
from psycopg.types.json import Jsonb

PLACEHOLDERS = {
    "email": "<EMAIL>",
    "phone": "<PHONE>",
    "id": "<ID>",
    "person": "<PERSON>",
}

_NAME_TOKEN = r"[A-Z][a-zA-Z'-]+\.?"     # Mary, O'Neil, McDonald, Dr.

# Order matters: emails before names (local parts), ids before phones (digit runs).
RULES = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("id", re.compile(r"\b[A-Z]{1,4}-\d{4,}\b")),               # INV-123456, EMP-1234, CLM-, T-
    ("id", re.compile(r"\bch_[A-Za-z0-9]{14}\b")),              # Stripe charge id
    ("phone", re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\w-])")),
    ("person", re.compile(rf"\b{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})+")),
]


def redact(text: str | None) -> str | None:
    if text is None:
        return None
    for kind, pattern in RULES:
        text = pattern.sub(PLACEHOLDERS[kind], text)
    return text


def redact_sessions(conn: psycopg.Connection) -> int:
    """Write redacted targets into sessions.redacted_targets. Returns rows updated.

    Stored as a JSON list aligned with the session's sequence steps, so a step and its
    (redacted) target can be shown side by side to the LLM.
    """
    rows = conn.execute("""
        SELECT s.session_id, array_agg(e.target ORDER BY e.ts, e.id)
        FROM event_sessions s JOIN events e ON e.id = s.event_id
        GROUP BY s.session_id
    """).fetchall()
    with conn.cursor() as cur:
        cur.executemany("UPDATE sessions SET redacted_targets = %s WHERE session_id = %s",
                        [(Jsonb([redact(t) for t in targets]), sid) for sid, targets in rows])
    return len(rows)
