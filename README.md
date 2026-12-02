# ritual-mapper

Discover the repeated back-office processes ("rituals") hidden in raw desktop activity logs.
A small, honest version of the pipeline behind process-mining products: events in,
named processes out, with evals that prove the processes found are the ones that are really there.

```
synthetic generator ──► events (Postgres)
  fake employees running          │
  known processes + noise         ▼
                         1. sessionize   (SQL window functions)
                                  ▼
                         2. redact       (strip PII before anything leaves the box)
                                  ▼
                         3. embed        (local sentence-transformers → pgvector)
                                  ▼
                         4. cluster      (HDBSCAN, no k to pick)
                                  ▼
                         5. label        (LLM + Pydantic schema + validate/retry)
                                  ▼
                         6. evaluate     (vs generator ground truth) ──► reports/
```

## Decisions (v1, 24-hour build)

| Area | Choice | Why |
| --- | --- | --- |
| Language | Python 3.12, `uv` | Fastest for me; matches the role |
| Store | Postgres 16 + pgvector (Docker) | Their nice-to-have; one store for events, vectors, results |
| Interface | CLI (`typer`) + a Markdown report | No UI in 24 h; the report is the demo |
| Sessions | Idle gap of 10 min per user | Generator puts ≥15 min between process runs most of the time |
| What gets embedded | The session's activity sequence as text, ids stripped (`outlook:open_email > sap:search_vendor > ...`) | Sequence shape is what defines a process |
| Embeddings | `all-MiniLM-L6-v2`, 384 dims, local | Runs on-device, free, fast |
| Clustering | `sklearn.cluster.HDBSCAN` | Unknown number of processes; marks noise as -1 |
| LLM labelling | Instructor + Pydantic, provider from env (API or local Ollama) | Schema-valid output with automatic retry |
| Non-determinism | temperature 0, 3 samples per cluster, majority vote on name, cache by input hash | Stable labels, measurable agreement |
| PII | Regex redaction (emails, phones, invoice/employee ids, known names) | Presidio is the v2 upgrade |
| Ground truth | Separate `ground_truth` table the pipeline never reads | Prevents leakage into evals |
| Evals | Adjusted Rand Index, cluster purity, process coverage, label match (LLM-as-judge), label agreement | One number per failure mode |
| CI | GitHub Actions runs generator + pipeline on a small seed, fails if ARI drops below threshold | Prompt/code changes can't silently regress |

## Known v1 limitation (on purpose)

v1 assumes one session ≈ one process run. Real users interleave tasks, so a session can hold
two processes plus noise. The eval reports how often that assumption breaks; v2 segments sessions
into cases (directly-follows graph + change-point on app switches).

## Run

```bash
cp .env.example .env
docker compose up -d
uv sync
uv run rm init-db
uv run rm generate --users 50 --days 10 --seed 42
uv run rm pipeline            # sessionize → redact → embed → cluster → label
uv run rm evaluate            # writes reports/<timestamp>.md
```

## Status

Skeleton only. See TODOs in each module.
