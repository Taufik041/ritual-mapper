import pytest


@pytest.mark.skip(reason="TODO")
def test_gap_splits_sessions():
    """Events 9:00, 9:05, 9:30 with a 10-min gap -> 2 sessions."""


@pytest.mark.skip(reason="TODO")
def test_duplicate_timestamps_stay_ordered_by_id():
    ...


@pytest.mark.skip(reason="TODO")
def test_session_across_midnight():
    ...
