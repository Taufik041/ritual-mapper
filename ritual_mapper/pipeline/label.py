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

Backends (LLM_BACKEND): "openai" talks to any OpenAI-compatible endpoint, so OpenAI and
Ollama differ only in .env (LLM_BASE_URL, LLM_MODEL, LLM_MODE). "mock" is a deterministic
offline labeller for CI and for running without a key.
"""
import hashlib
import json
import re
from collections import Counter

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


def build_messages(examples: list[dict]) -> list[dict]:
    lines = ["Example sessions (most typical first):"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"\nSession {i}:")
        for j, (step, target) in enumerate(zip(ex["sequence"].split(" > "), ex["redacted_targets"]), 1):
            lines.append(f"  {j}. {step}" + (f" | {target}" if target else ""))
    return [{"role": "system", "content": SYSTEM_V1}, {"role": "user", "content": "\n".join(lines)}]


def prompt_examples(samples: list[dict]) -> list[dict]:
    """What the LLM sees, and what the cache key is built from: no session ids, only content."""
    return [{"sequence": s["sequence"], "redacted_targets": s["redacted_targets"]} for s in samples]


def input_hash(prompt_version: str, model: str, examples: list[dict]) -> str:
    payload = prompt_version + model + json.dumps(examples, sort_keys=True)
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


def sample_labels(examples: list[dict], backend: str, n: int) -> list[ProcessLabel]:
    if backend == "mock":
        return [mock_label(examples) for _ in range(n)]
    if backend == "openai":
        client, messages = openai_client(), build_messages(examples)
        return [client.chat.completions.create(model=settings.llm_model, response_model=ProcessLabel,
                                               messages=messages, temperature=settings.llm_temperature,
                                               max_retries=2)
                for _ in range(n)]
    raise ValueError(f"unknown LLM_BACKEND {backend!r} (use 'mock' or 'openai')")


def model_name(backend: str) -> str:
    return "mock" if backend == "mock" else settings.llm_model


def label_cluster(conn: psycopg.Connection, samples: list[dict], backend: str,
                  n_samples: int) -> tuple[ProcessLabel, float, str]:
    """Label one cluster from its representative sessions, via the cache when possible.
    Returns (label, agreement, input_hash)."""
    examples = prompt_examples(samples)
    key = input_hash(settings.prompt_version, model_name(backend), examples)
    hit = conn.execute("SELECT response FROM llm_cache WHERE input_hash = %s", (key,)).fetchone()
    if hit:
        labels = [ProcessLabel.model_validate(d) for d in hit[0]]
    else:
        labels = sample_labels(examples, backend, n_samples)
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
        label, agreement, key = label_cluster(conn, sample_cluster(conn, cid), backend, n_samples)
        conn.execute("""
            INSERT INTO cluster_labels (cluster_id, process_name, steps, automation_potential,
                                        rationale, agreement, model, prompt_version, input_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (cid, label.process_name, Jsonb([s.model_dump() for s in label.steps]),
             label.automation_potential, label.rationale, agreement, model_name(backend),
             settings.prompt_version, key))
        conn.commit()      # commit per cluster: a failure mid-way keeps cache + finished labels
    return len(cluster_ids), API_CALLS
