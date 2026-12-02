import pytest


@pytest.mark.skip(reason="TODO")
def test_redacts_email_and_ids():
    """'Ticket T-1042: refund for jane@acme.com' -> 'Ticket <ID>: refund for <EMAIL>'"""
