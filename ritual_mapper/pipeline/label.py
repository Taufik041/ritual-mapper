"""Step 5: name each cluster with an LLM, as schema-valid JSON, stable across runs.

Reliability plan:
- Instructor + Pydantic: the reply must parse into ProcessLabel; on a validation error
  (bad JSON, non-snake_case name, score outside 1-5) Instructor re-asks with the error, up to
  max_retries=2.
- Non-determinism is measured, not hidden: LLM_SAMPLES samples at LLM_TEMPERATURE, majority
  vote on the normalised process_name, agreement = votes / N stored with the label.
- Cache: the whole response (all N samples) is stored under
  sha256(prompt_version + model + examples JSON). Same inputs => no API call, same label.
  Changing the prompt version or model invalidates it automatically.
- Privacy: only redacted targets and step names are ever put in the prompt.
- Prompt v2 scores automation_potential with a 5-factor rubric. The LLM gives a verdict and
  reason for the four factors that need judgment; "exceptions" is measured from the cluster's
  step skip/repeat rates, and the score is computed in code. A first v2 draft let the LLM do
  all of it: it rounded 4.5 down against the rule and called a 32% repeat rate "few repeats".

Backends (LLM_BACKEND): "openai" talks to any OpenAI-compatible endpoint, so OpenAI and
Ollama differ only in .env (LLM_BASE_URL, LLM_MODEL, LLM_MODE). "mock" is a deterministic
offline labeller for CI and for running without a key.
"""
import hashlib
import json
import math
import re
from collections import Counter
from typing import Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from ritual_mapper.config import settings
from ritual_mapper.pipeline.cluster import sample_cluster


class Step(BaseModel):
    app: str
    action: str
    description: str = Field(description="What the person is doing, in plain words")


class ProcessLabel(BaseModel):
    process_name: str = Field(description="Short snake_case name, e.g. invoice_approval",
                              pattern=r"^[a-z][a-z0-9_]*$")
    steps: list[Step] = Field(min_length=2)
    automation_potential: int = Field(ge=1, le=5)
    rationale: str


Verdict = Literal["for", "mixed", "against"]


class Factor(BaseModel):
    verdict: Verdict = Field(description='"for" automation, "against", or "mixed"')
    reason: str = Field(description="One short clause citing the evidence")


class ProcessAssessment(BaseModel):
    """What the LLM returns under prompt v2: name, steps and a verdict on the four factors that
    need judgment. The score itself is computed in code (score_label), never generated."""
    process_name: str = Field(description="Short snake_case name, e.g. invoice_approval",
                              pattern=r"^[a-z][a-z0-9_]*$")
    steps: list[Step] = Field(min_length=2)
    repetitiveness: Factor
    decision: Factor
    data: Factor
    systems: Factor


SYSTEM_V1 = """\
You are a process-mining analyst. You get example sessions of desktop activity that were \
clustered together because they look alike. Each session is an ordered list of steps \
"app:action" with the step's target text; personal data in targets is already replaced \
by <PERSON>, <EMAIL>, <ID> or <PHONE>.

Identify the ONE business process these sessions share.
- Ignore incidental steps that appear in only some sessions (chat, newsletters, meetings): \
they are interruptions, not process steps.
- process_name: short snake_case name of the business task (e.g. purchase_order_creation), \
not a list of apps.
- steps: the typical steps in order, each with app, action and a plain-English description.
- automation_potential: 1 = needs human judgement throughout, 5 = fully rule-based and could \
be automated today.
- rationale: one or two sentences justifying the score."""

SYSTEM_V2 = SYSTEM_V1.split("- automation_potential:")[0] + """\
- Then assess how automatable the process is on these four factors. For each, give a verdict \
("for" automation, "against", or "mixed") and one short clause citing the evidence:
  repetitiveness: the same steps every time (for) vs a variable path (against). Use the observed \
step rates: steps present in only a minority of sessions are interruptions, not variation.
  decision: rule-based checks (for) vs human judgment, e.g. reviewing a receipt or deciding \
whether a refund is justified (against).
  data: structured fields and ids (for) vs free text or attachments (against).
  systems: actions available through an API, e.g. Stripe, SAP, Workday, Zendesk (for) vs \
manual UI-only steps (against).
Do not give an overall score; it is computed from your verdicts."""

PROMPTS = {"v1": SYSTEM_V1, "v2": SYSTEM_V2}
RESPONSE_MODELS = {"v1": ProcessLabel, "v2": ProcessAssessment}

CORE_STEP_PRESENCE = 0.5          # a step in at least half the sessions is part of the process
EXCEPTION_MIXED, EXCEPTION_AGAINST = 0.10, 0.30


def exceptions_factor(stats: dict) -> Factor:
    """The one factor that is pure measurement, so code decides it, not the LLM: how often the
    most irregular core step is skipped or repeated across the cluster."""
    core = [s for s in stats["steps"] if s["present"] >= CORE_STEP_PRESENCE]
    worst = max(core, key=lambda s: max(1 - s["present"], s["repeated"]))
    rate = max(1 - worst["present"], worst["repeated"])
    verdict = "for" if rate < EXCEPTION_MIXED else "mixed" if rate <= EXCEPTION_AGAINST else "against"
    return Factor(verdict=verdict, reason=f"most irregular core step {worst['step']} is skipped in "
                                          f"{1 - worst['present']:.0%} and repeated in {worst['repeated']:.0%} "
                                          "of sessions")


def score_label(a: ProcessAssessment, stats: dict) -> ProcessLabel:
    """Rubric arithmetic in code: start at 5, -1 per "against", -0.5 per "mixed", round half up,
    min 1. The rationale lists every factor's verdict and reason, then the arithmetic."""
    factors = {"repetitiveness": a.repetitiveness, "decision": a.decision, "data": a.data,
               "systems": a.systems, "exceptions": exceptions_factor(stats)}
    against = sum(f.verdict == "against" for f in factors.values())
    mixed = sum(f.verdict == "mixed" for f in factors.values())
    raw = 5 - against - 0.5 * mixed
    score = max(1, math.floor(raw + 0.5))
    rationale = "; ".join(f"{name}: {f.verdict}, {f.reason}" for name, f in factors.items())
    rationale += f". Score: 5 - {against} against - {mixed} x 0.5 mixed = {raw:g} -> {score}."
    return ProcessLabel(process_name=a.process_name, steps=a.steps, automation_potential=score,
                        rationale=rationale)


def step_stats(sequences: list[str]) -> dict:
    """Per step: share of the cluster's sessions containing it, and share where it occurs twice
    or more. Computed over the whole cluster, not the 10 examples: the examples are the most
    typical sessions, so they understate how often steps are skipped or repeated."""
    n = len(sequences)
    present, repeated = Counter(), Counter()
    for seq in sequences:
        counts = Counter(seq.split(" > "))
        present.update(counts.keys())
        repeated.update(step for step, c in counts.items() if c > 1)
    steps = sorted(present, key=lambda st: (-present[st], st))
    return {"n_sessions": n, "steps": [{"step": st, "present": round(present[st] / n, 2),
                                        "repeated": round(repeated[st] / n, 2)} for st in steps]}


def build_messages(examples: list[dict], stats: dict | None = None,
                   prompt_version: str | None = None) -> list[dict]:
    lines = ["Example sessions (most typical first):"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"\nSession {i}:")
        for j, (step, target) in enumerate(zip(ex["sequence"].split(" > "), ex["redacted_targets"]), 1):
            lines.append(f"  {j}. {step}" + (f" | {target}" if target else ""))
    if stats:
        lines.append(f"\nObserved step rates across all {stats['n_sessions']} sessions in this cluster "
                     "(present = share of sessions containing the step, repeated = share where it occurs 2+ times):")
        lines += [f"  {s['step']}: present {s['present']:.0%}, repeated {s['repeated']:.0%}" for s in stats["steps"]]
    system = PROMPTS[prompt_version or settings.prompt_version]
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


def prompt_examples(samples: list[dict]) -> list[dict]:
    """What the LLM sees, and what the cache key is built from: no session ids, only content."""
    return [{"sequence": s["sequence"], "redacted_targets": s["redacted_targets"]} for s in samples]


def input_hash(prompt_version: str, model: str, examples: list[dict], stats: dict | None = None) -> str:
    """Everything that goes into the prompt is in the key: version, model, examples, step rates."""
    data = examples if stats is None else {"examples": examples, "step_stats": stats}
    payload = prompt_version + model + json.dumps(data, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_name(name: str) -> str:
    """'Invoice Approval' / 'invoice-approval' / 'invoice_approval' all vote together."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def vote(labels: list[ProcessLabel]) -> tuple[ProcessLabel, float]:
    """Majority on normalised name; ties go to the earliest sample. Returns (label, agreement)."""
    names = [normalize_name(lab.process_name) for lab in labels]
    winner, votes = Counter(names).most_common(1)[0]
    chosen = labels[names.index(winner)].model_copy(update={"process_name": winner})
    return chosen, votes / len(labels)


def mock_label(examples: list[dict]) -> ProcessLabel:
    """Deterministic stand-in: name from the medoid's first and last action. No network."""
    steps = examples[0]["sequence"].split(" > ")
    first, last = steps[0].split(":")[1], steps[-1].split(":")[1]
    return ProcessLabel(
        process_name=normalize_name(f"{first}_to_{last}"),
        steps=[Step(app=s.split(":")[0], action=s.split(":")[1], description=s) for s in steps],
        automation_potential=min(5, max(1, len(set(steps)) - 1)),
        rationale="mock labeller: derived from the most typical session, no LLM involved",
    )


API_CALLS = 0      # completion requests sent this process, retries included (cost visibility)


def _count_call(*_args, **_kwargs) -> None:
    global API_CALLS
    API_CALLS += 1


def openai_client():
    import instructor
    from openai import OpenAI
    client = OpenAI(base_url=settings.llm_base_url,
                    api_key=settings.llm_api_key or settings.openai_api_key)
    client = instructor.from_openai(client, mode=instructor.Mode[settings.llm_mode.upper()])
    client.on("completion:kwargs", _count_call)   # fires once per attempt, so retries count too
    return client


def sample_labels(examples: list[dict], backend: str, n: int, stats: dict | None = None) -> list[ProcessLabel]:
    if backend == "mock":
        return [mock_label(examples) for _ in range(n)]
    if backend == "openai":
        client, messages = openai_client(), build_messages(examples, stats)
        response_model = RESPONSE_MODELS[settings.prompt_version]
        out = [client.chat.completions.create(model=settings.llm_model, response_model=response_model,
                                              messages=messages, temperature=settings.llm_temperature,
                                              max_retries=2)
               for _ in range(n)]
        return [score_label(a, stats) if isinstance(a, ProcessAssessment) else a for a in out]
    raise ValueError(f"unknown LLM_BACKEND {backend!r} (use 'mock' or 'openai')")


def model_name(backend: str) -> str:
    return "mock" if backend == "mock" else settings.llm_model


def label_cluster(conn: psycopg.Connection, samples: list[dict], backend: str,
                  n_samples: int, stats: dict | None = None) -> tuple[ProcessLabel, float, str]:
    """Label one cluster from its representative sessions, via the cache when possible.
    Returns (label, agreement, input_hash)."""
    examples = prompt_examples(samples)
    key = input_hash(settings.prompt_version, model_name(backend), examples, stats)
    hit = conn.execute("SELECT response FROM llm_cache WHERE input_hash = %s", (key,)).fetchone()
    if hit:
        labels = [ProcessLabel.model_validate(d) for d in hit[0]]
    else:
        labels = sample_labels(examples, backend, n_samples, stats)
        conn.execute("INSERT INTO llm_cache (input_hash, response) VALUES (%s, %s)",
                     (key, Jsonb([lab.model_dump() for lab in labels])))
    label, agreement = vote(labels)
    return label, agreement, key


def label_all(conn: psycopg.Connection, backend: str | None = None,
              n_samples: int | None = None) -> tuple[int, int]:
    """Label every cluster except -1.
    Returns (clusters labelled incl. cache hits, API calls made; 0 when everything was cached)."""
    global API_CALLS
    API_CALLS = 0
    backend, n_samples = backend or settings.llm_backend, n_samples or settings.llm_samples
    conn.execute("TRUNCATE cluster_labels")
    cluster_ids = [r[0] for r in conn.execute(
        "SELECT DISTINCT cluster_id FROM session_clusters WHERE cluster_id <> -1 ORDER BY 1")]
    for cid in cluster_ids:
        stats = None
        if settings.prompt_version != "v1":
            sequences = [r[0] for r in conn.execute(
                "SELECT sequence FROM sessions JOIN session_clusters USING (session_id) WHERE cluster_id = %s",
                (cid,))]
            stats = step_stats(sequences)
        label, agreement, key = label_cluster(conn, sample_cluster(conn, cid), backend, n_samples, stats)
        conn.execute("""
            INSERT INTO cluster_labels (cluster_id, process_name, steps, automation_potential,
                                        rationale, agreement, model, prompt_version, input_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (cid, label.process_name, Jsonb([s.model_dump() for s in label.steps]),
             label.automation_potential, label.rationale, agreement, model_name(backend),
             settings.prompt_version, key))
        conn.commit()      # commit per cluster: a failure mid-way keeps cache + finished labels
    return len(cluster_ids), API_CALLS
