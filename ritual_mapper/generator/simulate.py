"""Synthetic activity generator.

Simulates employees working through their day: planted process runs from processes.yaml,
interleaved with noise, gaps and lunch. Writes `events` and the hidden `ground_truth` answer key.
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

TEMPLATES = Path(__file__).with_name("processes.yaml")


@dataclass
class Event:
    user_id: str
    ts: datetime
    app: str
    action: str
    target: str
    process: str | None      # ground truth only, never written to `events`
    run_id: UUID | None


def load_templates(path: Path = TEMPLATES) -> dict:
    raise NotImplementedError


def make_users(n: int, roles_mix: dict[str, float], seed: int) -> list[tuple[str, str]]:
    """Return [(user_id, role)]."""
    raise NotImplementedError


def simulate_run(user_id: str, process: str, spec: dict, start: datetime, rng) -> list[Event]:
    """One execution of a process: apply p_skip / p_repeat, fill {placeholders} with Faker."""
    raise NotImplementedError


def simulate_day(user_id: str, role: str, day: datetime, templates: dict, rng) -> list[Event]:
    """Schedule runs for the day, add noise at rate_per_hour, respect lunch and gaps."""
    raise NotImplementedError


def generate(users: int, days: int, seed: int) -> int:
    """Generate everything and bulk-insert (COPY). Returns number of events written."""
    raise NotImplementedError
