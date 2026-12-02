"""Render reports/<timestamp>.md: metrics table, one section per discovered process
(name, steps, size, automation score, avg duration, matched ground truth), and failure examples.
"""


def write_report(metrics: dict) -> str:
    """Returns the report path."""
    raise NotImplementedError
