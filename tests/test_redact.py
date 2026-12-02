import pytest
from conftest import add_events

from ritual_mapper.generator.simulate import simulate
from ritual_mapper.pipeline.redact import redact, redact_sessions
from ritual_mapper.pipeline.sessionize import sessionize


@pytest.mark.parametrize("raw, expected", [
    ("Ticket T-1042: refund for jane@acme.com", "Ticket <ID>: refund for <EMAIL>"),
    ("Invoice INV-123456 approved", "Invoice <ID> approved"),
    ("laptop request EMP-0042", "laptop request <ID>"),
    ("claim CLM-55555 Mark Sullivan", "claim <ID> <PERSON>"),
    ("ch_aB3dE5gH7jK9mN", "<ID>"),
    ("call +1 (415) 555-0132 now", "call <PHONE> now"),
    ("call 415.555.0132", "call <PHONE>"),
    ("New joiner: Mary-Kate O'Neil", "New joiner: <PERSON>"),
    ("dm Dr. John McDonald", "dm <PERSON>"),
    # things that must survive
    ("revenue_2025-12.csv", "revenue_2025-12.csv"),
    ("PO_tracker.xlsx", "PO_tracker.xlsx"),
    ("pending claims", "pending claims"),
    ("#general", "#general"),
])
def test_redact(raw, expected):
    assert redact(raw) == expected


def test_none_passes_through():
    assert redact(None) is None


def test_no_planted_pii_survives_in_generated_data():
    """Every PII string the generator planted must be gone after redaction."""
    events = simulate(users=10, days=3, seed=1)
    planted = [(e.target, p) for e in events for p in e.pii]
    assert planted, "generator planted no PII"
    leaks = [(t, p) for t, p in planted if p in redact(t)]
    assert leaks == []


def test_redact_sessions_aligned_with_sequence(conn):
    add_events(conn, [
        (1, "u1", "2026-01-05 09:00+00", "zendesk", "open_ticket", "Ticket T-12345: refund for a@b.com"),
        (2, "u1", "2026-01-05 09:01+00", "stripe", "issue_refund", "ch_aB3dE5gH7jK9mN"),
        (3, "u1", "2026-01-05 09:02+00", "zendesk", "close_ticket", None),
    ])
    sessionize(conn, 10)
    assert redact_sessions(conn) == 1
    targets = conn.execute("SELECT redacted_targets FROM sessions").fetchone()[0]
    assert targets == ["Ticket <ID>: refund for <EMAIL>", "<ID>", None]
