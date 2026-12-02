"""Step 6: score discovered processes against the generator's ground truth.

Each session's true label = majority ground_truth.process of its events (NULL -> "noise").
This module is the ONLY code that reads ground_truth; the pipeline never does.

| Metric              | Question it answers                                              |
| ------------------- | ---------------------------------------------------------------- |
| ari                 | Do clusters match true processes overall? (adjusted_rand_score)  |
| purity              | Is each cluster mostly one process?                              |
| coverage            | How many of the 5 planted processes got their own cluster?       |
| label_match         | Does the label's name describe the matched process? (heuristic)  |
| label_agreement     | How often did the N samples agree? (non-determinism)             |
| mixed_session_rate  | Share of sessions holding >1 run (the v1 one-run-per-session gap)|
| pii_leak_rate       | Share of planted PII strings that survived redaction             |
| noise_share         | Share of clusterable sessions HDBSCAN left as -1                 |

Population: ARI, purity and noise_share are computed over sessions with
n_events >= MIN_SESSION_EVENTS, i.e. the sessions the clusterer actually saw, so the number
measures clustering. ari_all_sessions also scores the ~4k one- and two-event sessions that
are -1 by rule; it is lower, because noise-truth sessions end up split between that rule's -1
and the chat/email cluster HDBSCAN finds. Reported alongside for transparency.
"""
from collections import Counter, defaultdict

import psycopg
from psycopg.types.json import Jsonb
from sklearn.metrics import adjusted_rand_score

from ritual_mapper.config import settings

# ---------- pure metric functions (dicts in, numbers out; unit-tested) ----------

def ari(truth: dict[int, str], clusters: dict[int, int]) -> float:
    ids = sorted(clusters)
    return float(adjusted_rand_score([truth[i] for i in ids], [clusters[i] for i in ids]))


def cluster_majorities(truth: dict[int, str], clusters: dict[int, int]) -> dict[int, tuple[str, float, int]]:
    """{cluster_id: (majority truth, purity, size)} for clusters != -1."""
    members = defaultdict(list)
    for sid, c in clusters.items():
        if c != -1:
            members[c].append(truth[sid])
    out = {}
    for c, labels in members.items():
        top, n = Counter(labels).most_common(1)[0]
        out[c] = (top, n / len(labels), len(labels))
    return out


def purity(truth: dict[int, str], clusters: dict[int, int]) -> float:
    """Share of clustered sessions whose truth equals their cluster's majority (clusters != -1)."""
    maj = cluster_majorities(truth, clusters)
    total = sum(size for _, _, size in maj.values())
    return sum(p * size for _, p, size in maj.values()) / total if total else 0.0


def coverage(truth: dict[int, str], clusters: dict[int, int], planted: set[str]) -> tuple[int, int]:
    """Planted processes that are the majority of some cluster with purity >= 0.5."""
    found = {t for t, p, _ in cluster_majorities(truth, clusters).values() if p >= 0.5}
    return len(found & planted), len(planted)


def name_matches(label: str, truth: str) -> bool:
    """>= half the truth-name tokens have their 4-char prefix among the label's token prefixes.
    'approve_vendor_invoices' matches 'invoice_approval' (invo, appr); crude but transparent."""
    label_prefixes = {t[:4] for t in label.split("_") if t}
    truth_tokens = [t for t in truth.split("_") if t]
    return sum(t[:4] in label_prefixes for t in truth_tokens) / len(truth_tokens) >= 0.5


def label_match(cluster_labels: dict[int, str], cluster_to_truth: dict[int, str]) -> float:
    """Share of clusters matched to a planted process whose label name matches it."""
    pairs = [(cluster_labels[c], t) for c, t in cluster_to_truth.items() if t != "noise" and c in cluster_labels]
    return sum(name_matches(lab, t) for lab, t in pairs) / len(pairs) if pairs else 0.0


# ---------- loaders (the only place ground_truth is read) ----------

def session_truth(conn: psycopg.Connection) -> dict[int, str]:
    return dict(conn.execute("""
        SELECT es.session_id, mode() WITHIN GROUP (ORDER BY coalesce(g.process, 'noise'))
        FROM event_sessions es JOIN ground_truth g USING (event_id)
        GROUP BY es.session_id""").fetchall())


def mixed_session_rate(conn: psycopg.Connection) -> float:
    """Among sessions containing at least one process run, the share containing more than one."""
    return float(conn.execute("""
        SELECT avg((n > 1)::int) FROM (
            SELECT count(DISTINCT g.run_id) n FROM event_sessions es JOIN ground_truth g USING (event_id)
            GROUP BY es.session_id HAVING count(g.run_id) > 0) x""").fetchone()[0] or 0)


def pii_leak_rate(conn: psycopg.Connection) -> tuple[float, int]:
    """Planted PII strings that still appear in their session's redacted targets. Returns (rate, planted)."""
    redacted = {sid: " ".join(t for t in targets if t) for sid, targets in
                conn.execute("SELECT session_id, redacted_targets FROM sessions")}
    planted = conn.execute("""
        SELECT es.session_id, p FROM ground_truth g JOIN event_sessions es USING (event_id), unnest(g.pii) p
    """).fetchall()
    leaks = sum(p in redacted[sid] for sid, p in planted)
    return (leaks / len(planted) if planted else 0.0), len(planted)


def run_all(conn: psycopg.Connection) -> dict:
    """Compute everything, store in eval_runs, return the metrics dict (plus per-cluster detail)."""
    truth = session_truth(conn)
    all_clusters = dict(conn.execute("SELECT session_id, cluster_id FROM session_clusters").fetchall())
    eligible = {sid for (sid,) in conn.execute(
        "SELECT session_id FROM sessions WHERE n_events >= %s", (settings.min_session_events,))}
    clusters = {sid: c for sid, c in all_clusters.items() if sid in eligible}
    planted = {p for (p,) in conn.execute("SELECT DISTINCT process FROM ground_truth WHERE process IS NOT NULL")}
    labels = dict(conn.execute("SELECT cluster_id, process_name FROM cluster_labels").fetchall())
    majorities = cluster_majorities(truth, clusters)
    found, total = coverage(truth, clusters, planted)
    agreement = conn.execute("SELECT avg(agreement) FROM cluster_labels").fetchone()[0]
    leak, n_planted = pii_leak_rate(conn)

    metrics = {
        "ari": round(ari(truth, clusters), 4),
        "ari_all_sessions": round(ari(truth, all_clusters), 4),
        "purity": round(purity(truth, clusters), 4),
        "coverage": f"{found}/{total}",
        "label_match": round(label_match(labels, {c: m[0] for c, m in majorities.items()}), 4),
        "label_agreement": round(float(agreement or 0), 4),
        "mixed_session_rate": round(mixed_session_rate(conn), 4),
        "pii_leak_rate": round(leak, 4),
        "noise_share": round(sum(c == -1 for c in clusters.values()) / len(clusters), 4) if clusters else 0.0,
        "n_sessions": len(all_clusters),
        "n_clusterable_sessions": len(clusters),
        "n_clusters": len(majorities),
        "n_planted_pii": n_planted,
    }
    config = settings.model_dump(exclude={"database_url", "llm_api_key", "openai_api_key"})
    dataset = conn.execute(
        "SELECT users, days, seed, n_events FROM generator_runs ORDER BY id DESC LIMIT 1").fetchone()
    if dataset:
        config["dataset"] = dict(zip(("users", "days", "seed", "n_events"), dataset))
    conn.execute("INSERT INTO eval_runs (config, metrics) VALUES (%s, %s)", (Jsonb(config), Jsonb(metrics)))
    conn.commit()
    return metrics | {"_clusters": majorities, "_truth": truth, "_session_clusters": clusters}


ORIGINAL_MIN_CLUSTER_SIZE = 8   # the v1 default, before the clustering fix


def raw_hdbscan_baseline(conn: psycopg.Connection) -> dict:
    """Re-run plain HDBSCAN (v1 settings, no merge/attach) on the current embeddings, so the
    'what broke' story is computed from the data instead of quoted from memory."""
    from sklearn.cluster import HDBSCAN

    from ritual_mapper.pipeline.cluster import load_vectors

    ids, X = load_vectors(conn, "s.n_events >= %s", (settings.min_session_events,))
    labels = HDBSCAN(min_cluster_size=ORIGINAL_MIN_CLUSTER_SIZE, copy=True).fit_predict(X)
    clusters = dict(zip(ids, labels.tolist()))
    return {"min_cluster_size": ORIGINAL_MIN_CLUSTER_SIZE,
            "n_clusters": len(set(labels.tolist()) - {-1}),
            "noise_share": round(float((labels == -1).mean()), 4),
            "ari": round(ari(session_truth(conn), clusters), 4)}
