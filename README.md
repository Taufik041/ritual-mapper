# ritual-mapper

Discover the repeated back-office processes ("rituals") hidden in raw desktop activity logs.
A small, honest version of the pipeline behind process-mining products: events in,
named processes out, with evals that prove the processes found are the ones that are really there.

```
synthetic generator ──► events (Postgres)          ground_truth (answer key, eval-only)
  fake employees running          │
  known processes + noise         ▼
                         1. sessionize   (SQL gaps-and-islands)
                                  ▼
                         2. redact       (strip PII before anything leaves the box)
                                  ▼
                         3. embed        (TF-IDF over step n-grams → pgvector)
                                  ▼
                         4. cluster      (HDBSCAN + variant merge)
                                  ▼
                         5. label        (LLM + Pydantic schema + retry, N-sample vote, cache)
                                  ▼
                         6. evaluate     (vs generator ground truth) ──► reports/
```

## Decisions

| Area | Choice | Why |
| --- | --- | --- |
| Language | Python 3.12, `uv` | Fastest for me; matches the role |
| Store | Postgres 16 + pgvector (Docker) | One store for events, vectors, results, LLM cache |
| Interface | CLI (`typer`) + a Markdown report | The report is the demo |
| Synthetic data | Seeded generator, one `random.Random` threaded everywhere | Same seed ⇒ byte-identical data ⇒ reproducible evals and CI gate |
| Sessions | Idle gap of 10 min per user, SQL window functions | Generator puts 15–60 min between runs most of the time |
| What gets embedded | The session's `app:action` sequence, targets never included | Sequence shape is what defines a process; targets hold ids/PII |
| Embeddings | TF-IDF over step tokens, uni+bigrams, sublinear tf, L2 (`EMBED_BACKEND=ngram`); `all-MiniLM-L6-v2` optional (`sbert`) | Bigrams capture order; deterministic, no download, every dimension explainable |
| Clustering | `sklearn.cluster.HDBSCAN` (min_samples=1) + merge clusters with centroid cosine ≥ 0.5 + attach outliers at cosine ≥ 0.5 | Unknown number of processes; marks noise -1; the merge rolls variants up into processes (see below) |
| LLM labelling | Instructor + Pydantic over any OpenAI-compatible API (OpenAI or Ollama, `.env` only); offline `mock` for CI | Schema-valid output with automatic retry on validation errors |
| Non-determinism | temperature 0.3, 3 samples per cluster, majority vote on normalised name, agreement stored, whole response cached by `sha256(prompt_version + model + examples)` | Stable labels, measurable agreement, no repeat API spend |
| PII | Regex redaction (emails, phones, INV/EMP/CLM/T-/ch_ ids, greedy capitalised-bigram names) | Over-redaction is cheap, a leak is not; Presidio is the v2 upgrade |
| Ground truth | Separate `ground_truth` table (incl. planted PII) that only `evals/` reads | Prevents leakage into the pipeline; makes PII leakage measurable |
| Evals | ARI, purity, coverage, label match (token-prefix heuristic), label agreement, mixed-session rate, PII leak rate, noise share | One number per failure mode |
| CI | GitHub Actions: pytest, then a seeded 10-user run with the mock labeller; `ritual evaluate` exits 1 if ARI < `MIN_ARI` | Prompt/code changes can't silently regress |

## Results

50 users × 10 working days, seed 42, `EMBED_BACKEND=ngram`, `LLM_BACKEND=openai` (`gpt-4.1-mini`,
3 samples at temperature 0.3, prompt v2):
17,275 events → 6,299 sessions → 1,908 with ≥ 3 events → 6 clusters.

| Metric | Value |
| --- | --- |
| ARI (clusterable sessions) | **0.921** |
| ARI (all sessions) | 0.844 |
| Purity | 0.984 |
| Coverage | **5/5** |
| PII leak rate | **0.0** (0 of 3,329 planted strings) |
| Mixed-session rate | 0.128 |
| Noise share (clusterable sessions left -1) | 0.029 |
| Label match | **1.0** (5 of 5 planted processes named correctly) |
| Label agreement | 0.94 (samples disagreed on the name for one cluster) |
| LLM API calls | 18 per new prompt version or dataset, **0** on a rerun (cache) |

Labels produced by the LLM, next to the process the generator actually planted:

| Cluster | Sessions | LLM label | Planted process | Automation |
| --- | --- | --- | --- | --- |
| 0 | 534 | `expense_claim_approval` | `expense_claim_review` | 3/5 |
| 1 | 444 | `invoice_approval` | `invoice_approval` | 4/5 |
| 2 | 313 | `customer_refund_handling` | `customer_refund` | 5/5 |
| 3 | 310 | `daily_work_communication_and_information_check` | noise (chat, newsletters, meetings) | 1/5 |
| 4 | 188 | `monthly_revenue_report_generation` | `monthly_report_export` | 4/5 |
| 5 | 63 | `new_employee_onboarding` | `employee_onboarding` | 4/5 |

The six clusters are the five planted processes (purity 0.94–1.00) plus one cluster of
chat/email/meeting activity, which the LLM scores 1/5. It's reported, not hidden. The LLM
returns each process's steps in the planted order with sensible descriptions.

**How the automation score is computed (prompt v2).** It's a rubric, not a guess:
- The LLM gives a verdict (for / mixed / against) plus a one-line reason for four factors:
  repetitiveness, decision type, data, and systems/API availability.
- The fifth factor, exceptions, is measured: the skip/repeat rate of the most irregular core
  step across the whole cluster (<10% for, 10–30% mixed, >30% against).
- Code computes the score: 5 − 1 per against − 0.5 per mixed, rounded half up.
- The rationale on every card lists all five verdicts and the arithmetic.

Example: expense claims score 3 because receipt review is a human decision and
`view_receipt` is repeated in 32% of sessions.

With prompt v1 every real process scored 4/5. The first v2 draft let the LLM do the
arithmetic too: it rounded 4.5 down on four processes and called a 32% repeat rate "few
repeats", so I moved the counting into code.

Score caveats:
- The refund "decision" verdict is borderline. Its samples split between rule-based (5) and
  judgment (4), it scores 5 on seed 42 and 4 on seed 7, and on seed 7 the three samples gave
  three different names (agreement 0.33).
- The vote is on the name only, so the stored score is the first winning sample's score.
  Taking the median score across the winning samples would be steadier.
- Noise events share tokens with process steps (e.g. `outlook:open_email`), which inflates
  some repeat rates. On invoices the exceptions reason cites the wrong step, although the
  verdict stays the same.

The `mock` labeller (`first_to_last_action` names, label match 0.0) exists only so CI runs
offline and deterministically. Clustering metrics are identical under both backends.

CI-sized run (10 users × 3 days, seeds 1–3): ARI 0.77–0.82, coverage 3/5. The two rarest
processes don't reach `MIN_CLUSTER_SIZE=15` sessions in 30 user-days.

### Validation

Tuned on seed 42, validated on unseen seed 7, with no settings changed:

| Dataset | Events | Clusterable sessions | ARI | Purity | Coverage | Label match | Label agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed 42 (tuning) | 17,275 | 1,908 | 0.921 | 0.984 | 5/5 | 1.0 | 0.94 |
| seed 7 (held out) | 17,394 | 1,954 | 0.928 | 0.985 | 5/5 | 1.0 | 0.83 |

The held-out numbers match, so the clustering threshold (picked on seed 42) isn't fitted to
that one dataset. Both seeds come from the same generator, so this shows the method generalises
across samples, not to different data. See Known limits.

## What broke and what I changed

1. **Noise merged runs into one session.** At the original 3–10 noise events/hour, noise
   bridged the 15–60 min gaps: 18.1% of run sessions held more than one run and 88% contained
   noise. At 1–3/hour: 12.8% mixed (the floor set by `p_back_to_back = 0.15`: setting it to 0
   gives 2.6%, measured at 2–5/hour) and 55% contain noise. Lower noise didn't reduce mixing further.
2. **HDBSCAN found 41 variants, not 5 processes.** Raw HDBSCAN (`min_cluster_size=8`) gave
   41 small, pure clusters, 44% of clusterable sessions as noise, ARI 0.10. Cause: many
   sessions have *identical* sequences, so each exact variant (step skipped, step repeated) is
   an extremely dense blob that HDBSCAN selects as its own cluster, and runs with an
   interleaved noise event fall outside every blob. Changing the TF-IDF settings (min_df, no
   idf, unigrams) didn't fix it (best ARI 0.33).
   The fix: `min_samples=1`, `min_cluster_size=15`, then merge clusters whose centroids are
   ≥ 0.5 cosine-similar and attach -1 sessions to the nearest centroid at ≥ 0.5.
   Neither step alone gets ARI above 0.5; both together give 0.92. HDBSCAN's
   `cluster_selection_epsilon` is meant for exactly this but crashes in sklearn 1.9.1 on
   numpy 2 (`TypeError: only 0-dimensional arrays…`).
   Honesty note: the threshold was chosen while looking at ARI. Results are stable for
   0.4–0.6 (ARI 0.84–0.95, always 5/5 coverage), so it's a broad plateau rather than a
   tuned spike. A real deployment would set it from a labelled sample.
3. **Pipeline functions take a connection.** Tests run inside a transaction that's rolled
   back, so `pytest` never touches the generated dataset.

## Known v1 limitation (on purpose)

v1 assumes one session ≈ one process run. Real users interleave tasks, so a session can hold
two processes plus noise. The eval reports how often that assumption breaks (12.8% here);
v2 segments sessions into cases (directly-follows graph + change-point on app switches).

## Run

```bash
cp .env.example .env
docker compose up -d
uv sync                        # add --group sbert for the sentence-transformers backend
uv run ritual init-db
uv run ritual generate --users 50 --days 10 --seed 42
uv run ritual pipeline             # sessionize → redact → embed → cluster → label
uv run ritual evaluate             # writes reports/<timestamp>.md, exits 1 if ARI < MIN_ARI
uv run ritual site                 # writes site/index.html (static results page, all numbers from the DB)
uv run pytest
```

To label with a real LLM, set `LLM_BACKEND=openai` plus either the OpenAI or the Ollama
block in `.env` (see `.env.example`). No code changes needed.
