from ritual_mapper.pipeline.label import (
    Factor,
    ProcessAssessment,
    ProcessLabel,
    Step,
    build_messages,
    exceptions_factor,
    input_hash,
    label_cluster,
    mock_label,
    normalize_name,
    score_label,
    step_stats,
    vote,
)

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


def test_step_stats_counts_presence_and_repeats():
    stats = step_stats(["a:x > b:y > b:y", "a:x > c:z", "a:x > b:y"])
    by_step = {s["step"]: s for s in stats["steps"]}
    assert stats["n_sessions"] == 3
    assert by_step["a:x"] == {"step": "a:x", "present": 1.0, "repeated": 0.0}
    assert by_step["b:y"] == {"step": "b:y", "present": 0.67, "repeated": 0.33}
    assert stats["steps"][0]["step"] == "a:x"            # most common first


def test_v2_prompt_has_rubric_and_observed_rates():
    msgs = build_messages(EX, step_stats([EX[0]["sequence"]]), prompt_version="v2")
    assert "decision:" in msgs[0]["content"] and "computed from your verdicts" in msgs[0]["content"]
    assert "present 100%, repeated 0%" in msgs[1]["content"]
    assert "decision:" not in build_messages(EX, prompt_version="v1")[0]["content"]


def assessment(**verdicts):
    f = {k: Factor(verdict=verdicts.get(k, "for"), reason="r") for k in ("repetitiveness", "decision", "data", "systems")}
    return ProcessAssessment(process_name="x", steps=[Step(app="a", action="b", description="c")] * 2, **f)


CLEAN = step_stats(["a:x > b:y"] * 10)                                  # no exceptions
REPEATY = step_stats(["a:x > b:y > b:y"] * 4 + ["a:x > b:y"] * 6)      # b:y repeated in 40%


def test_exceptions_factor_is_measured():
    assert exceptions_factor(CLEAN).verdict == "for"
    assert exceptions_factor(step_stats(["a:x > b:y"] * 8 + ["a:x"] * 2)).verdict == "mixed"   # b:y skipped 20%
    assert exceptions_factor(REPEATY).verdict == "against"


def test_score_rounds_half_up_and_cites_every_factor():
    label = score_label(assessment(decision="mixed"), CLEAN)                       # 4.5 -> 5
    assert label.automation_potential == 5
    assert all(f in label.rationale for f in ("repetitiveness", "decision", "data", "systems", "exceptions"))
    assert score_label(assessment(decision="against", data="mixed"), REPEATY).automation_potential == 3   # 2.5 -> 3
    all_against = dict.fromkeys(("repetitiveness", "decision", "data", "systems"), "against")
    assert score_label(assessment(**all_against), REPEATY).automation_potential == 1                 # 0 -> min 1


def test_cache_key_includes_step_rates():
    s1, s2 = step_stats(["a:x > b:y"]), step_stats(["a:x"])
    assert input_hash("v2", "m", EX, s1) != input_hash("v2", "m", EX, s2) != input_hash("v2", "m", EX)
