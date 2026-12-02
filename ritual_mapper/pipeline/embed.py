"""Step 3: embed each session's activity sequence locally and store in pgvector.

Two backends, picked by EMBED_BACKEND:

- "ngram" (default): TF-IDF over step tokens ("sap:open_invoice") with unigrams + bigrams.
  A process is defined by *which* steps happen and in *what order*; bigrams
  ("sap:search_vendor > sap:open_invoice") capture the order. Deterministic, instant,
  no model download, and every dimension is explainable (it's a step or step pair).
  sublinear_tf dampens repeated steps (rework) so a repeat doesn't dominate.
- "sbert": all-MiniLM-L6-v2 on the sequence text. Generic semantic similarity; useful when
  step names vary across tools ("approve_invoice" vs "invoice_approve"), but slower and opaque.

Both return L2-normalised vectors, so Euclidean distance in clustering ranks pairs the same
way cosine distance would.
"""
import numpy as np
import psycopg
from sklearn.feature_extraction.text import TfidfVectorizer

STEP_SEP = " > "


def split_steps(sequence: str) -> list[str]:
    return sequence.split(STEP_SEP)


def embed_ngram(sequences: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(tokenizer=split_steps, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), sublinear_tf=True, norm="l2")
    return vec.fit_transform(sequences).toarray().astype(np.float32)


def embed_sbert(sequences: list[str], model_name: str, batch_size: int) -> np.ndarray:
    # optional dependency group "sbert"
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(sequences, batch_size=batch_size, normalize_embeddings=True).astype(np.float32)


def embed_sessions(conn: psycopg.Connection, backend: str, model_name: str,
                   batch_size: int = 256) -> tuple[int, int]:
    """Encode sessions.sequence (normalized) and upsert into session_embeddings.
    Returns (rows, dimensions)."""
    rows = conn.execute("SELECT session_id, sequence FROM sessions ORDER BY session_id").fetchall()
    ids, seqs = [r[0] for r in rows], [r[1] for r in rows]
    if backend == "ngram":
        X = embed_ngram(seqs)
    elif backend == "sbert":
        X = embed_sbert(seqs, model_name, batch_size)
    else:
        raise ValueError(f"unknown EMBED_BACKEND {backend!r} (use 'ngram' or 'sbert')")
    conn.execute("TRUNCATE session_embeddings")
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO session_embeddings (session_id, embedding) VALUES (%s, %s)",
                        list(zip(ids, X)))
    return len(ids), X.shape[1]
