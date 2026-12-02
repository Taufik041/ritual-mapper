"""Step 4: group similar sessions with HDBSCAN (cluster -1 = noise).

Why HDBSCAN: we don't know how many processes exist (no k to pick, unlike k-means), clusters
can have different densities (a daily process vs a monthly one), and it labels outliers -1
instead of forcing every stray session into a process. min_cluster_size reads as a business
rule: "a variant must happen at least N times to count".

Sessions with fewer than MIN_SESSION_EVENTS events (a lone Slack message) are not a process
by definition; they go straight to -1 so they can't pull clusters around.

What broke and the fix: raw HDBSCAN on this data gives ~40 tiny, pure clusters (ARI 0.10).
Many sessions have *identical* sequences, so each exact variant (step skipped, step repeated)
is an extremely dense blob and HDBSCAN picks those blobs as clusters. Sessions with an
interleaved noise event sit a bit further out and become -1. Two small, explainable steps on
top fix both, using one threshold (CLUSTER_MERGE_SIM, cosine):
  1. merge clusters whose centroids are >= threshold similar (variants -> process), which is
     what HDBSCAN's cluster_selection_epsilon is for (it crashes in sklearn 1.9 / numpy 2 here);
  2. attach each -1 session to its nearest centroid if it is >= threshold similar.
min_samples=1 makes HDBSCAN itself less eager to call points noise.
"""
import numpy as np
import psycopg
from sklearn.cluster import HDBSCAN

MIN_SAMPLES = 1


def load_vectors(conn: psycopg.Connection, where: str = "TRUE", params=()) -> tuple[list[int], np.ndarray]:
    rows = conn.execute(f"""
        SELECT s.session_id, e.embedding FROM sessions s
        JOIN session_embeddings e USING (session_id)
        WHERE {where} ORDER BY s.session_id""", params).fetchall()
    return [r[0] for r in rows], np.array([r[1].to_numpy() for r in rows], dtype=np.float32)


def centroids(X: np.ndarray, labels: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Unit-length mean vector per cluster (excluding -1), so dot product = cosine similarity."""
    ks = sorted(set(labels.tolist()) - {-1})
    C = np.array([X[labels == k].mean(axis=0) for k in ks]).reshape(len(ks), X.shape[1])
    return ks, C / np.linalg.norm(C, axis=1, keepdims=True)


def merge_similar(X: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Repeatedly merge the most similar pair of clusters until no pair reaches threshold."""
    labels = labels.copy()
    while True:
        ks, C = centroids(X, labels)
        if len(ks) < 2:
            return labels
        sim = C @ C.T
        np.fill_diagonal(sim, -1)
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        if sim[i, j] < threshold:
            return labels
        labels[labels == ks[j]] = ks[i]


def attach_outliers(X: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Give each -1 point its nearest cluster when similarity >= threshold; others stay -1."""
    labels = labels.copy()
    ks, C = centroids(X, labels)
    out = np.where(labels == -1)[0]
    if not ks or not len(out):
        return labels
    sim = X[out] @ C.T
    ok = sim.max(axis=1) >= threshold
    labels[out[ok]] = np.array(ks)[sim.argmax(axis=1)[ok]]
    return labels


def by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters 0..k-1, biggest first, so cluster ids are stable and readable."""
    ks, counts = np.unique(labels[labels != -1], return_counts=True)
    order = ks[np.argsort(-counts, kind="stable")]
    mapping = {int(k): i for i, k in enumerate(order)} | {-1: -1}
    return np.array([mapping[int(k)] for k in labels])


def cluster_sessions(conn: psycopg.Connection, min_cluster_size: int,
                     min_session_events: int = 3, merge_sim: float = 0.5) -> dict[int, int]:
    """Read embeddings, run sklearn HDBSCAN (cosine via normalized vectors), write session_clusters.
    Returns {cluster_id: size}.
    """
    ids, X = load_vectors(conn, "s.n_events >= %s", (min_session_events,))
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=MIN_SAMPLES, copy=True).fit_predict(X)
    labels = by_size(attach_outliers(X, merge_similar(X, labels, merge_sim), merge_sim))
    conn.execute("TRUNCATE session_clusters")
    conn.execute("INSERT INTO session_clusters SELECT session_id, -1 FROM sessions")
    with conn.cursor() as cur:
        cur.executemany("UPDATE session_clusters SET cluster_id = %s WHERE session_id = %s",
                        [(int(c), sid) for sid, c in zip(ids, labels) if c != -1])
    return dict(conn.execute(
        "SELECT cluster_id, count(*) FROM session_clusters GROUP BY 1 ORDER BY 1").fetchall())


def sample_cluster(conn: psycopg.Connection, cluster_id: int, k: int = 10) -> list[dict]:
    """Pick k representative sessions (closest to the centroid) with their redacted targets.

    Closest-to-centroid gives the LLM the most *typical* runs, not the odd ones; the first
    element is the medoid. Returns dicts ordered by distance.
    """
    ids, X = load_vectors(conn, "s.session_id IN (SELECT session_id FROM session_clusters WHERE cluster_id = %s)",
                          (cluster_id,))
    dist = np.linalg.norm(X - X.mean(axis=0), axis=1)
    nearest = [ids[i] for i in np.argsort(dist, kind="stable")[:k]]
    rows = {r[0]: r for r in conn.execute(
        "SELECT session_id, sequence, redacted_targets, n_events FROM sessions WHERE session_id = ANY(%s)",
        (nearest,))}
    return [dict(zip(("session_id", "sequence", "redacted_targets", "n_events"), rows[sid])) for sid in nearest]
