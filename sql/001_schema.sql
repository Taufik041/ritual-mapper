CREATE EXTENSION IF NOT EXISTS vector;

-- Raw activity, as an on-device agent would emit it.
CREATE TABLE IF NOT EXISTS events (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT        NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    app         TEXT        NOT NULL,          -- outlook, sap, excel, chrome, slack ...
    action      TEXT        NOT NULL,          -- open_email, search_vendor, edit_row ...
    target      TEXT,                          -- raw, may contain PII
    payload     JSONB       NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_user_ts ON events (user_id, ts);

-- Answer key written only by the generator. The pipeline never reads this table.
CREATE TABLE IF NOT EXISTS ground_truth (
    event_id    BIGINT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    process     TEXT,                          -- NULL = noise event
    run_id      UUID,                          -- one execution of a process
    pii         TEXT[] NOT NULL DEFAULT '{}'   -- PII strings planted in this event's target (redaction eval)
);

-- Which dataset is loaded (written by the generator), so evals can record the seed they ran on.
CREATE TABLE IF NOT EXISTS generator_runs (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    users       INT    NOT NULL,
    days        INT    NOT NULL,
    seed        BIGINT NOT NULL,
    n_events    INT    NOT NULL
);

-- 1. sessionize
CREATE TABLE IF NOT EXISTS event_sessions (
    event_id    BIGINT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    session_id  BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id  BIGINT PRIMARY KEY,
    user_id     TEXT        NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL,
    ended_at    TIMESTAMPTZ NOT NULL,
    n_events    INT         NOT NULL,
    sequence    TEXT        NOT NULL,          -- "outlook:open_email > sap:search_vendor > ..."
    redacted_targets JSONB  NOT NULL DEFAULT '[]'   -- 2. redact
);

-- 3. embed
CREATE TABLE IF NOT EXISTS session_embeddings (
    session_id  BIGINT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    embedding   vector NOT NULL                -- no fixed dim: ngram and sbert backends differ
);
-- No HNSW index: clustering loads every vector into memory, nothing does ANN search.

-- 4. cluster
CREATE TABLE IF NOT EXISTS session_clusters (
    session_id  BIGINT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    cluster_id  INT NOT NULL                   -- -1 = noise
);

-- 5. label
CREATE TABLE IF NOT EXISTS cluster_labels (
    cluster_id            INT PRIMARY KEY,
    process_name          TEXT  NOT NULL,
    steps                 JSONB NOT NULL,
    automation_potential  INT   NOT NULL CHECK (automation_potential BETWEEN 1 AND 5),
    rationale             TEXT,
    agreement             REAL,                -- share of samples that agreed on the name
    model                 TEXT  NOT NULL,
    prompt_version        TEXT  NOT NULL,
    input_hash            TEXT  NOT NULL       -- cache key
);

-- LLM response cache: same prompt + model + examples => same answer, no API call.
CREATE TABLE IF NOT EXISTS llm_cache (
    input_hash  TEXT PRIMARY KEY,
    response    JSONB NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- 6. evaluate
CREATE TABLE IF NOT EXISTS eval_runs (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    config      JSONB NOT NULL,
    metrics     JSONB NOT NULL
);
