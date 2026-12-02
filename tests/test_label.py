from ritual_mapper.pipeline.label import (ProcessLabel, Step, build_messages, input_hash, label_cluster,
                                          mock_label, normalize_name, vote)

EX = [{"sequence": "zendesk:open_ticket > stripe:issue_refund > zendesk:close_ticket",
       "redacted_targets": ["Ticket <ID>: refund for <EMAIL>", "<ID>", "Ticket <ID>"]}]


def lab(name):
    return ProcessLabel(process_name=name, steps=[Step(app="a", action="b", description="c")] * 2,
                        automation_potential=3, rationale="r")


def test_normalize_name():
    assert normalize_name("Invoice Approval") == normalize_name("invoice-approval") == "invoice_approval"


def test_vote_majority_and_agreement():
    winner, agreement = vote([lab("refund"), lab("customer_refund"), lab("customer_refund")])
    assert (winner.process_name, round(agreement, 2)) == ("customer_refund", 0.67)


def test_vote_tie_goes_to_first_sample():
    assert vote([lab("a"), lab("b")])[0].process_name == "a"


def test_cache_key_changes_with_prompt_version_and_model():
    keys = {input_hash("v1", "m", EX), input_hash("v2", "m", EX), input_hash("v1", "m2", EX)}
    assert len(keys) == 3 and input_hash("v1", "m", EX) == input_hash("v1", "m", EX)


def test_prompt_holds_only_redacted_targets():
    user = build_messages(EX)[1]["content"]
    assert "<EMAIL>" in user and "stripe:issue_refund" in user and "@" not in user


def test_mock_is_deterministic():
    assert mock_label(EX) == mock_label(EX)
    assert mock_label(EX).process_name == "open_ticket_to_close_ticket"


def test_second_call_hits_cache(conn):
    conn.execute("TRUNCATE llm_cache")
    first = label_cluster(conn, EX, "mock", 3)
    second = label_cluster(conn, EX, "mock", 3)
    assert first == second
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 1
