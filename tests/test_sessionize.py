from conftest import add_events

from ritual_mapper.pipeline.sessionize import normalize_step, sessionize


def sessions(conn):
    return conn.execute(
        "SELECT user_id, started_at::text, ended_at::text, n_events, sequence FROM sessions ORDER BY session_id"
    ).fetchall()


def test_gap_splits_sessions(conn):
    """Events 9:00, 9:05, 9:30 with a 10-min gap -> 2 sessions."""
    add_events(conn, [
        (1, "u1", "2026-01-05 09:00+00", "sap", "a"),
        (2, "u1", "2026-01-05 09:05+00", "sap", "b"),
        (3, "u1", "2026-01-05 09:30+00", "sap", "c"),
    ])
    assert sessionize(conn, 10) == 2
    assert [s[3] for s in sessions(conn)] == [2, 1]


def test_gap_equal_to_threshold_does_not_split(conn):
    add_events(conn, [
        (1, "u1", "2026-01-05 09:00+00", "sap", "a"),
        (2, "u1", "2026-01-05 09:10+00", "sap", "b"),
    ])
    assert sessionize(conn, 10) == 1


def test_users_never_share_a_session(conn):
    add_events(conn, [
        (1, "u1", "2026-01-05 09:00+00", "sap", "a"),
        (2, "u2", "2026-01-05 09:01+00", "sap", "b"),
    ])
    assert sessionize(conn, 10) == 2


def test_duplicate_timestamps_stay_ordered_by_id(conn):
    # inserted out of id order, same ts: the sequence must follow id
    add_events(conn, [
        (2, "u1", "2026-01-05 09:00+00", "SAP", "Second_Step"),
        (1, "u1", "2026-01-05 09:00+00", "Outlook", "First_Step"),
    ])
    sessionize(conn, 10)
    assert sessions(conn)[0][4] == "outlook:first_step > sap:second_step"


def test_session_across_midnight(conn):
    add_events(conn, [
        (1, "u1", "2026-01-05 23:55+00", "sap", "a"),
        (2, "u1", "2026-01-06 00:03+00", "sap", "b"),
    ])
    assert sessionize(conn, 10) == 1
    _, started, ended, n, _ = sessions(conn)[0]
    assert (started[:10], ended[:10], n) == ("2026-01-05", "2026-01-06", 2)


def test_normalize_step():
    assert normalize_step("SAP", "Search_Vendor") == "sap:search_vendor"
