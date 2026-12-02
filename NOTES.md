# Study notes

One section per module: how it works, the key decision, and the interview question you're
most likely to get, with an answer. The last section lists every judgement call I made where
the spec was ambiguous.

---

## generator/simulate.py

- `generate()` creates **one** `random.Random(seed)`, seeds Faker from it, and passes both down:
  users → days → runs → steps. Run ids are `UUID(int=rng.getrandbits(128))`, not `uuid4()`.
- Roles by largest remainder (exact counts: 50 users → 20 finance / 13 hr / 17 ops), then shuffled.
- A day = shuffled list of runs placed one after another with a 15–60 min gap (0–2 min with
  p=0.15). A run that overlaps lunch is shifted to start after lunch; one that would end after
  18:30 is dropped. Noise is sprinkled uniformly over working time excluding lunch.
- Placeholders are filled once per run, so every step mentions the same invoice/person.
  The PII values used in each target go into `ground_truth.pii`, which is what makes PII
  leakage *measurable* later.
- All events go in with two COPYs inside one transaction, then `setval` so the sequence
  continues after our hand-assigned ids.
- **Key decision:** determinism. Same seed ⇒ same SHA-256 of the dataset (checked).
- **Q: "Why build a synthetic generator instead of using real data?"**
  A: Process discovery has no labels in the wild. Planting known processes gives me ground
  truth, so I can measure ARI, coverage and PII leakage instead of eyeballing clusters. The
  knobs (skip/repeat, noise, back-to-back runs) let me reproduce specific failure modes on
  purpose, like the noise-bridging one I found and fixed.

## sql/sessionize.sql + pipeline/sessionize.py

- Gaps-and-islands: `LAG(ts)` per user ordered by `(ts, id)` → flag 1 when gap > N min →
  running `SUM` of flags = per-user session number → `DENSE_RANK` over `(user_id, number)` =
  global session id. Then `sessions` is a `GROUP BY` with an ordered `string_agg`.
- `id` as a tie-breaker gives duplicate timestamps a stable order (tested).
- Sessions crossing midnight just work, because we never group by date (tested).
- It resets all downstream tables first, because new sessions make old embeddings/labels stale.
- **Key decision:** do it in SQL. It's a set-based window problem, and the data never leaves Postgres.
- **Q: "Why does `SUM(is_new) OVER (...)` give you a session number?"**
  A: Each event carries a 1 if it starts a session, else 0. The running total up to an event is
  the number of session starts seen so far, so every event in the same island gets the same
  value, and it goes up by one at each boundary.

## pipeline/redact.py

- Ordered regex rules: email → ids (`[A-Z]{1,4}-\d{4,}`, `ch_` + 14 alnum) → phone →
  person names (2+ consecutive capitalised tokens, allowing `O'Neil`, `Mary-Kate`, `Dr.`).
- Order matters: emails before names (local parts), ids before phones (digit runs).
- Output is a JSON list aligned with the session's steps, stored in `sessions.redacted_targets`.
  The LLM only ever sees this.
- Result: 0 of 3,329 planted PII strings survive. A test also checks this on freshly generated data.
- **Key decision:** greedy name rule; over-redaction is accepted (vendor names, "Welcome Jane Doe").
- **Q: "Regex for names? That can't be robust."**
  A: Agreed. It works here because the cost is asymmetric: a false positive replaces a
  vendor name with `<PERSON>`, which clustering never looks at, while a false negative sends
  PII to a third-party API. In production I'd use Presidio/NER plus allow-lists, and keep
  `pii_leak_rate` as the regression metric. That's why the generator records planted PII.

## pipeline/embed.py

- `ngram` (default): `TfidfVectorizer` with a tokenizer that splits on `" > "`, so a token is a
  step like `sap:open_invoice`. `ngram_range=(1,2)` adds step pairs, which encode order;
  `sublinear_tf` dampens repeated steps; L2-normalised. 259 dims on the 50-user set.
- `sbert`: all-MiniLM-L6-v2 on the sequence text. It's an optional dependency group because it
  pulls in torch. **Not run in this build** (torch is ~2 GB).
- Vectors go to `session_embeddings` as a dimensionless `vector`, so either backend fits.
- **Key decision:** n-grams over a sentence model. Steps are already discrete symbols, so a
  language model adds little and costs determinism and explainability.
- **Q: "Why not just use an embedding model?"**
  A: The vocabulary is a closed set of app:action tokens, so TF-IDF n-grams *are* the right
  features: every dimension is a step or step pair I can point to. A sentence model would help
  when the same step has different names across tools ("approve_invoice" vs "invoice approve"),
  and the backend switch exists for that case.

## pipeline/cluster.py

- Only sessions with ≥ 3 events are clustered; the rest are -1 by rule.
- `HDBSCAN(min_cluster_size=15, min_samples=1)` on unit vectors (Euclidean on unit vectors
  ranks pairs the same as cosine).
- Then two post-steps with one threshold (0.5 cosine): `merge_similar` joins clusters whose
  centroids are close (variants → process), and `attach_outliers` gives -1 sessions their
  nearest cluster if close enough. `by_size` renumbers clusters biggest-first.
- `sample_cluster` returns the k sessions nearest the centroid (most typical first) for the LLM.
- **Key decision / what broke:** raw HDBSCAN produced 41 pure micro-clusters (ARI 0.10).
  Identical sequences are zero-distance duplicates, so each exact variant became its own dense
  cluster, and runs with one interleaved noise event fell out as -1. Merge + attach: ARI 0.92.
- **Q: "Isn't the merge step just k-means by another name / aren't you overfitting?"**
  A: HDBSCAN still decides *where* the dense groups are and how many there are. The merge only
  rolls up groups whose average step profiles mostly overlap, which is what
  `cluster_selection_epsilon` does natively (it crashes in this sklearn/numpy combo). I picked
  0.5 while looking at ARI, which is a mild form of tuning on the test set, so I checked the
  plateau: 0.4–0.6 all give ARI 0.84–0.95 and 5/5 coverage. The ablation shows both steps are
  needed (merge-only 0.45, attach-only 0.50).

## pipeline/label.py

- For each cluster: take 10 representative sessions → build prompt (system rules + numbered
  steps with redacted targets) → hash `prompt_version + model + examples JSON` → cache hit?
  Otherwise call the backend N=3 times.
- `openai` backend: `instructor.from_openai(OpenAI(base_url, api_key), mode=Mode[LLM_MODE])`,
  `response_model=ProcessLabel`, `max_retries=2`. OpenAI = `tools` mode; Ollama = `json` mode +
  `LLM_BASE_URL=http://host:11434/v1`. It's `.env` only.
- `ProcessLabel` enforces snake_case (regex pattern), ≥ 2 steps, and a score of 1–5. A
  violation makes Instructor re-ask with the error. Verified against a local stub server: an
  invalid first reply produces exactly one retry.
- Majority vote on the normalised name; agreement = votes/N is stored. The whole N-sample
  response is cached, so a rerun is free and gives the same answer.
- `mock` backend: names the cluster `<first action>_to_<last action>` of the medoid, so it's
  deterministic and offline. That's for CI only.
- Real run (`gpt-4.1-mini`, seed 42, prompt v1): 18 calls, 0 on rerun, label match 1.0,
  agreement 1.0, but every real process scored automation 4/5.
- Prompt v2 = automation rubric. The LLM gives a verdict (for/mixed/against) plus a reason for
  repetitiveness, decision, data and systems. Code measures exceptions (most irregular core
  step's skip/repeat rate across the whole cluster: <10% for, 10-30% mixed, >30% against) and
  computes the score: 5 - 1 per against - 0.5 per mixed, round half up, min 1.
  Result: expense 3, invoice 4, refund 5, report 4, onboarding 4, chat/noise cluster 1.
  Why split it: the first v2 draft let the LLM do everything. It rounded 4.5 *down* on four
  processes and called a 32% repeat rate "few repeats". LLMs judge, code counts.
  Known artifact: noise events share tokens with process steps (`outlook:open_email`,
  `slack:send_message`), which inflates some repeat rates. Verdicts are unaffected here, but
  for invoices the cited step is wrong.
- **Q: "How is the automation score not just the LLM's opinion?"**
  A: The LLM only gives verdicts on the factors that need judgment, each with a cited reason.
  Exceptions are measured from the data, and the score is arithmetic in code, so any score can
  be traced back to five verdicts. Rationales always cite all five because code writes them.
- **Q: "How do you handle LLM non-determinism?"**
  A: I measure it instead of hiding it: 3 samples at temperature 0.3, majority vote, and
  agreement is a metric in the report. Low agreement flags an ambiguous cluster for a human.
  Then I cache by input hash, so the same cluster never gets re-rolled; changing prompt
  version or model changes the key and invalidates the cache automatically.

## evals/metrics.py + evals/report.py

- Session truth = majority `ground_truth.process` of its events (NULL → "noise"). This is the
  only code that reads `ground_truth`.
- ARI on clusterable sessions (headline; 0.921) and on all sessions (0.844, reported too).
  Purity over clusters ≠ -1 (0.984). Coverage: planted processes that are the majority of a
  cluster with purity ≥ 0.5 (5/5). Label match: ≥ half the truth-name tokens' 4-char prefixes
  appear in the label. Mixed-session rate, PII leak rate, noise share.
- Every run is stored in `eval_runs` (config + metrics), so results can be compared over time.
- The report shows a metrics table, one section per process (size, median duration, automation
  score, agreement, matched truth, steps), and three failure examples.
- `ritual evaluate` exits 1 if ARI < MIN_ARI, which is what makes it a CI gate.
- **Q: "Why ARI and not accuracy?"**
  A: Cluster ids are arbitrary. Cluster 3 isn't "invoice_approval", so there's nothing to
  compare one-to-one. ARI compares *pairings*: do two sessions that belong together end up
  together? It's corrected for chance, so random clustering scores ≈ 0. Purity and coverage
  are next to it because ARI alone hides which failure you have (too many clusters vs mixed ones).

## CI (.github/workflows/ci.yml)

- pgvector service → `uv sync` → `ritual init-db` → `pytest` → seeded 10-user × 3-day run with
  `LLM_BACKEND=mock`, `EMBED_BACKEND=ngram` → `ritual evaluate` (the gate). The report is uploaded
  as an artifact.
- Locally under Python 3.12: 38 tests pass, ARI 0.82 (gate 0.6).
- **Q: "What does this CI actually protect against?"**
  A: Any change to the generator, sessionizer, redaction, embedding or clustering that lowers
  clustering quality below the threshold fails the build, because the data is seeded and the
  mock labeller makes the run deterministic. Label quality isn't gated in CI (no key there),
  so for prompt changes I'd run `ritual evaluate` with the real backend and compare
  `label_match`/`label_agreement` in `eval_runs`.

---

## Judgement calls where the spec was ambiguous

- **Noise rate**: set to [1, 3]/hour as suggested. The 50-user run has 17,275 events, a bit
  under the "~20–50k" target ([2, 5] gives 23k with the same 12.7% mixing but 74% of run
  sessions containing noise). I chose cleaner sessions over raw volume.
- **Day scheduling**: the first run also gets a gap after day_start. A dropped run (would end
  after day_end) doesn't advance the cursor, so a later shorter run may still fit. A run "ends"
  at its last event (the last step's `secs` is unused). Noise count = round(rate × 8 working h).
- **Calendar**: fixed start Monday 2026-01-05 UTC, weekdays only. `{month}` = previous month.
- **PII in noise**: noise target `dm {person_name}` is filled and its PII recorded too.
- **ARI population**: clusterable sessions (n_events ≥ MIN_SESSION_EVENTS) is the gated
  number; all-sessions ARI is reported next to it.
- **mixed_session_rate** denominator: sessions containing ≥ 1 process run.
- **noise_share**: clusterable sessions left at -1 (not the share of noise events).
- **pii_leak_rate**: a planted string counts as leaked if it appears anywhere in its session's
  redacted targets.
- **Truth ties**: Postgres `mode()` breaks ties alphabetically.
- **Cluster tuning**: `min_cluster_size` default 8 → 15; added `CLUSTER_MERGE_SIM` (0.5);
  `min_samples=1` hardcoded. See the cluster section for why.
- **Labelling**: the noise-like chat cluster is labelled like any other; the pipeline can't
  know it's noise. `--skip-label` was removed (use `LLM_BACKEND=mock`).
- **Mock automation score** = number of distinct steps − 1, clamped to 1–5 (arbitrary; mock only).
- **llm_cache** is never truncated by the pipeline (it should survive reruns); `eval_runs`
  keeps history.
- **Ollama API key**: OpenAI's client needs a non-empty key, so `.env.example` sets
  `LLM_API_KEY=ollama`.
- **Failure examples** in the report: the first matching session by id, so reports are reproducible.
- **Tests and the DB**: tests TRUNCATE inside a transaction and roll back, so the dataset survives.
