"""Step 1: split each user's event stream into sessions by idle gap (see sql/sessionize.sql)."""


def sessionize(gap_minutes: int) -> int:
    """Fill event_sessions and sessions. Returns number of sessions."""
    raise NotImplementedError


def normalize_step(app: str, action: str) -> str:
    """'SAP', 'Search_Vendor' -> 'sap:search_vendor'. Targets are never part of the sequence."""
    raise NotImplementedError
