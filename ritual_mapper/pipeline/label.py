"""Step 5: name each cluster with an LLM, as schema-valid JSON, stable across runs.

Reliability plan: Instructor + Pydantic validation with retry, temperature 0,
N samples per cluster with majority vote on process_name (agreement stored),
cache keyed on hash(prompt_version + model + sample sessions).
"""
from pydantic import BaseModel, Field


class Step(BaseModel):
    app: str
    action: str
    description: str = Field(description="What the person is doing, in plain words")


class ProcessLabel(BaseModel):
    process_name: str = Field(description="Short snake_case name, e.g. invoice_approval")
    steps: list[Step] = Field(min_length=2)
    automation_potential: int = Field(ge=1, le=5)
    rationale: str


PROMPT_V1 = """\
TODO: system + user prompt. Input = 10 redacted example sessions from one cluster.
Ask for the process they share, its typical steps in order, and how automatable it is (1-5).
"""


def label_cluster(cluster_id: int, samples: list[dict], provider: str, n_samples: int) -> ProcessLabel:
    raise NotImplementedError


def label_all() -> int:
    """Label every cluster except -1. Returns clusters labelled (cache hits included)."""
    raise NotImplementedError
