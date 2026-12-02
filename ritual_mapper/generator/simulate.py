"""Synthetic activity generator.

Simulates employees working through their day: planted process runs from processes.yaml,
interleaved with noise, gaps and lunch. Writes `events` and the hidden `ground_truth` answer key.

Determinism: one random.Random(seed) is created in generate() and passed everywhere, and Faker
is seeded from it. Same seed => byte-identical dataset, which is what makes the evals (and the
CI gate) reproducible. Run ids come from the same rng instead of uuid4() for the same reason.
"""
import string
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from random import Random
from uuid import UUID

import yaml
from faker import Faker

from ritual_mapper.db import PIPELINE_TABLES, connect

TEMPLATES = Path(__file__).with_name("processes.yaml")
FIRST_DAY = datetime(2026, 1, 5, tzinfo=UTC)          # a Monday; fixed so output never depends on "today"
PII_KEYS = {"person_name", "customer_email", "employee_id"}   # placeholders that count as PII


@dataclass
class Event:
    user_id: str
    ts: datetime
    app: str
    action: str
    target: str
    process: str | None      # ground truth only, never written to `events`
    run_id: UUID | None
    pii: list[str] = field(default_factory=list)   # ground truth only: planted PII in target


def load_templates(path: Path = TEMPLATES) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_users(n: int, roles_mix: dict[str, float], rng: Random) -> list[tuple[str, str]]:
    """Return [(user_id, role)].

    Exact role counts by largest remainder (not random draws), so a 10-user CI run still gets
    every role and therefore every process. Then shuffled so roles aren't blocked by id.
    """
    quotas = {r: n * w / sum(roles_mix.values()) for r, w in roles_mix.items()}
    counts = {r: int(q) for r, q in quotas.items()}
    by_remainder = sorted(roles_mix, key=lambda r: quotas[r] - counts[r], reverse=True)
    for r in by_remainder[: n - sum(counts.values())]:
        counts[r] += 1
    roles = [r for r in roles_mix for _ in range(counts[r])]
    rng.shuffle(roles)
    width = max(3, len(str(n)))
    return [(f"user_{i + 1:0{width}d}", role) for i, role in enumerate(roles)]


def fill_values(names: set[str], day: datetime, rng: Random, fake: Faker) -> dict[str, str]:
    """One value per placeholder, generated once per run so every step of a run refers to the
    same invoice / person / ticket (as in real work)."""
    makers = {
        "invoice_id": lambda: fake.numerify("INV-######"),
        "employee_id": lambda: fake.numerify("EMP-####"),
        "claim_id": lambda: fake.numerify("CLM-#####"),
        "ticket_id": lambda: fake.numerify("T-#####"),
        "charge_id": lambda: "ch_" + "".join(rng.choices(string.ascii_letters + string.digits, k=14)),
        "month": lambda: (day.replace(day=1) - timedelta(days=1)).strftime("%Y-%m"),  # last month
        "vendor": fake.company,
        "person_name": fake.name,
        "customer_email": fake.email,
    }
    return {k: makers[k]() for k in sorted(names)}   # sorted: stable rng consumption order


def placeholders(target: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(target) if name}


def render(target: str, values: dict[str, str]) -> tuple[str, list[str]]:
    """Fill a target template; also return which filled values are PII (for the redaction eval)."""
    used = placeholders(target)
    return target.format(**values), [values[k] for k in sorted(used & PII_KEYS)]


def simulate_run(user_id: str, process: str, spec: dict, start: datetime,
                 rng: Random, fake: Faker) -> list[Event]:
    """One execution of a process: apply p_skip / p_repeat, fill {placeholders} with Faker."""
    run_id = UUID(int=rng.getrandbits(128))
    values = fill_values(set().union(*(placeholders(s["target"]) for s in spec["steps"])),
                         start, rng, fake)
    events, t = [], start
    for step in spec["steps"]:
        if rng.random() < step.get("p_skip", 0):
            continue
        times = 2 if rng.random() < step.get("p_repeat", 0) else 1
        for _ in range(times):
            target, pii = render(step["target"], values)
            events.append(Event(user_id, t, step["app"], step["action"], target, process, run_id, pii))
            t += timedelta(seconds=rng.uniform(*step["secs"]))
    return events


def _at(day: datetime, hhmm: str) -> datetime:
    return datetime.combine(day.date(), time.fromisoformat(hhmm), tzinfo=UTC)


def simulate_day(user_id: str, role: str, day: datetime, templates: dict,
                 rng: Random, fake: Faker) -> list[Event]:
    """Schedule runs for the day, add noise at rate_per_hour, respect lunch and gaps."""
    sched = templates["schedule"]
    day_start, day_end = _at(day, sched["day_start"]), _at(day, sched["day_end"])
    lunch_start, lunch_end = (_at(day, h) for h in sched["lunch"])

    runs = [name for name, spec in templates["processes"].items() if role in spec["roles"]
            for _ in range(rng.randint(*spec["runs_per_user_per_day"]))]
    rng.shuffle(runs)

    events, cursor = [], day_start
    for name in runs:
        gap_min = (rng.uniform(0, 2) if rng.random() < sched["p_back_to_back"]
                   else rng.uniform(*sched["gap_between_runs_minutes"]))
        run = simulate_run(user_id, name, templates["processes"][name],
                           cursor + timedelta(minutes=gap_min), rng, fake)
        if not run:                     # every step skipped (very unlikely)
            continue
        start, end = run[0].ts, run[-1].ts
        if start < lunch_end and end > lunch_start:          # overlaps lunch -> start after lunch
            shift = lunch_end - start
            for e in run:
                e.ts += shift
            end += shift
        if end > day_end:                                     # wouldn't finish today -> drop
            continue
        events += run
        cursor = end

    # Noise: one rate per user-day, spread uniformly over working time excluding lunch.
    morning = (lunch_start - day_start).total_seconds()
    working = morning + (day_end - lunch_end).total_seconds()
    n_noise = round(rng.uniform(*templates["noise"]["rate_per_hour"]) * working / 3600)
    for _ in range(n_noise):
        s = rng.uniform(0, working)
        ts = day_start + timedelta(seconds=s if s < morning else s + (lunch_end - lunch_start).total_seconds())
        spec = rng.choice(templates["noise"]["events"])
        target, pii = render(spec["target"], fill_values(placeholders(spec["target"]), day, rng, fake))
        events.append(Event(user_id, ts, spec["app"], spec["action"], target, None, None, pii))

    events.sort(key=lambda e: e.ts)
    return events


def workdays(n: int) -> list[datetime]:
    """n consecutive weekdays starting FIRST_DAY."""
    days, d = [], FIRST_DAY
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def simulate(users: int, days: int, seed: int, templates: dict | None = None) -> list[Event]:
    """Pure in-memory generation (no DB), handy for tests and tuning."""
    templates = templates or load_templates()
    rng = Random(seed)
    fake = Faker()
    fake.seed_instance(rng.getrandbits(32))
    events = []
    for user_id, role in make_users(users, templates["roles_mix"], rng):
        for day in workdays(days):
            events += simulate_day(user_id, role, day, templates, rng, fake)
    return events


def generate(users: int, days: int, seed: int) -> int:
    """Generate everything and bulk-insert (COPY). Returns number of events written.

    One transaction: truncate, COPY events, COPY ground_truth, setval, log the run. Either the whole
    dataset lands or nothing does. Ids are assigned here (not by the sequence) so ground_truth
    can be written in the same pass without a round-trip to learn the ids.
    """
    events = simulate(users, days, seed)
    with connect() as conn:
        conn.execute(f"TRUNCATE events, ground_truth, {', '.join(PIPELINE_TABLES)}")
        with conn.cursor() as cur:
            with cur.copy("COPY events (id, user_id, ts, app, action, target) FROM STDIN") as cp:
                for i, e in enumerate(events, 1):
                    cp.write_row((i, e.user_id, e.ts, e.app, e.action, e.target))
            with cur.copy("COPY ground_truth (event_id, process, run_id, pii) FROM STDIN") as cp:
                for i, e in enumerate(events, 1):
                    cp.write_row((i, e.process, e.run_id, e.pii))
            cur.execute("SELECT setval(pg_get_serial_sequence('events', 'id'), %s)",
                        (max(len(events), 1),))
            cur.execute("INSERT INTO generator_runs (users, days, seed, n_events) VALUES (%s, %s, %s, %s)",
                        (users, days, seed, len(events)))
    return len(events)
