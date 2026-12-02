"""Render reports/<timestamp>.md: metrics table, one section per discovered process
(name, steps, size, automation score, median duration, matched ground truth), and failure examples.

The report is the demo: everything a reviewer needs to judge the run is on one page, and the
failure examples keep it honest about what v1 gets wrong.
"""
from datetime import datetime
from pathlib import Path

import psycopg

from ritual_mapper.config import settings

REPORTS = Path(__file__).resolve().parents[2] / "reports"

MEANING = {
    "ari": "agreement of clusters with true processes (1 = perfect, 0 = random); clusterable sessions",
    "ari_all_sessions": "same, including 1-2 event sessions that are -1 by rule",
    "purity": "share of clustered sessions matching their cluster's majority process",
    "coverage": "planted processes that own a cluster (purity >= 0.5)",
    "label_match": "share of matched clusters whose label name matches the true process",
    "label_agreement": "mean share of LLM samples agreeing on the name",
    "mixed_session_rate": "sessions holding >1 process run (v1 assumes 1)",
    "pii_leak_rate": "planted PII strings surviving redaction",
    "noise_share": "clusterable sessions left unclustered (-1)",
}


PROCESS_FIELDS = ("cluster_id", "process_name", "steps", "automation_potential", "rationale",
                  "agreement", "model", "size", "median_seconds")


def process_summaries(conn: psycopg.Connection) -> list[dict]:
    """One dict per labelled cluster, biggest first. Shared by the report and the static site."""
    rows = conn.execute("""
        SELECT l.cluster_id, l.process_name, l.steps, l.automation_potential, l.rationale, l.agreement,
               l.model, count(*) AS size,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM s.ended_at - s.started_at))
        FROM cluster_labels l
        JOIN session_clusters c USING (cluster_id)
        JOIN sessions s USING (session_id)
        GROUP BY l.cluster_id ORDER BY size DESC""").fetchall()
    return [dict(zip(PROCESS_FIELDS, r)) for r in rows]


def _processes(conn: psycopg.Connection, majorities: dict) -> list[str]:
    out = []
    for p in process_summaries(conn):
        cid, name, steps, auto, rationale, agreement, model, size, median_s = (p[f] for f in PROCESS_FIELDS)
        truth, pur, _ = majorities.get(cid, ("?", 0, 0))
        out += [f"### {name}  (cluster {cid})", "",
                f"- **Sessions:** {size}",
                f"- **Median duration:** {median_s / 60:.1f} min",
                f"- **Automation potential:** {auto}/5 - {rationale}",
                f"- **Label agreement:** {agreement:.2f} ({model})",
                f"- **Matched ground truth:** `{truth}` (purity {pur:.2f})",
                "", "Steps:", ""]
        out += [f"{i}. `{s['app']}:{s['action']}` - {s['description']}" for i, s in enumerate(steps, 1)]
        out.append("")
    return out


def _failures(conn: psycopg.Connection, m: dict) -> list[str]:
    """One example of each failure mode, first by session id so reports are reproducible."""
    truth, clusters, majorities = m["_truth"], m["_session_clusters"], m["_clusters"]
    mixed = {sid for (sid,) in conn.execute("""
        SELECT es.session_id FROM event_sessions es JOIN ground_truth g USING (event_id)
        GROUP BY 1 HAVING count(DISTINCT g.run_id) > 1""")}
    picks = [
        ("Mixed session (two runs in one session)",
         next((s for s in sorted(clusters) if s in mixed and clusters[s] != -1), None)),
        ("Real process run left unclustered (-1)",
         next((s for s in sorted(clusters) if clusters[s] == -1 and truth[s] != "noise"), None)),
        ("Session in the wrong cluster",
         next((s for s in sorted(clusters) if clusters[s] != -1 and s not in mixed
               and truth[s] != majorities[clusters[s]][0]), None)),
    ]
    out = []
    for title, sid in picks:
        out += [f"### {title}", ""]
        if sid is None:
            out += ["_None found._", ""]
            continue
        seq, = conn.execute("SELECT sequence FROM sessions WHERE session_id = %s", (sid,)).fetchone()
        runs = conn.execute("""
            SELECT string_agg(coalesce(g.process, 'noise'), ' > ' ORDER BY e.ts, e.id)
            FROM event_sessions es JOIN events e ON e.id = es.event_id JOIN ground_truth g ON g.event_id = e.id
            WHERE es.session_id = %s""", (sid,)).fetchone()[0]
        c = clusters[sid]
        out += [f"- Session {sid}, truth `{truth[sid]}`, cluster {c}"
                + (f" (majority `{majorities[c][0]}`)" if c != -1 else ""),
                f"- Steps: `{seq}`", f"- Per-event truth: `{runs}`", ""]
    return out


def write_report(metrics: dict, conn: psycopg.Connection) -> str:
    """Returns the report path."""
    now = datetime.now()
    lines = [f"# ritual-mapper report - {now:%Y-%m-%d %H:%M}", "",
             f"Embedding `{settings.embed_backend}`, labeller `{settings.llm_backend}`"
             + (f" (`{settings.llm_model}`)" if settings.llm_backend != "mock" else "")
             + f", session gap {settings.session_gap_minutes} min, min_cluster_size {settings.min_cluster_size}, "
             f"merge similarity {settings.cluster_merge_sim}. "
             f"{metrics['n_sessions']} sessions, {metrics['n_clusterable_sessions']} with "
             f">= {settings.min_session_events} events, {metrics['n_clusters']} clusters.", "",
             "## Metrics", "", "| Metric | Value | Meaning |", "| --- | --- | --- |"]
    lines += [f"| {k} | {metrics[k]} | {v} |" for k, v in MEANING.items()]
    lines += ["", f"Gate: ARI >= {settings.min_ari} -> **{'PASS' if metrics['ari'] >= settings.min_ari else 'FAIL'}**",
              "", "## Discovered processes", ""]
    lines += _processes(conn, metrics["_clusters"])
    lines += ["## Example failures", ""]
    lines += _failures(conn, metrics)
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{now:%Y%m%d-%H%M%S}.md"
    path.write_text("\n".join(lines))
    return str(path)
