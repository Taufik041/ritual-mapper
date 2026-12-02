"""Step 2: remove PII from targets before anything is sent to an LLM or stored downstream.

v1: regex for emails, phone numbers, invoice/claim/ticket/charge/employee ids, and person names
(names via a capitalised-bigram heuristic plus a known-names list). v2: Microsoft Presidio.
"""

PLACEHOLDERS = {
    "email": "<EMAIL>",
    "phone": "<PHONE>",
    "id": "<ID>",
    "person": "<PERSON>",
}


def redact(text: str) -> str:
    raise NotImplementedError


def redact_sessions() -> int:
    """Write redacted targets into sessions.redacted_targets. Returns rows updated."""
    raise NotImplementedError
