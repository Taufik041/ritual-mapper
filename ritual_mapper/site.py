"""`ritual site`: render the latest DB state as one self-contained static page (site/index.html).

Why static: the page is a portfolio artifact. One HTML file with inline CSS, no JS and no
external requests deploys anywhere (Vercel, GitHub Pages, a USB stick) and can't break.
Every number on it is read from Postgres at build time; nothing is typed in by hand.
Privacy: targets are shown only after redact(), so the public page carries no planted PII.
"""
import re
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path

import psycopg

from ritual_mapper.evals.metrics import raw_hdbscan_baseline
from ritual_mapper.evals.report import process_summaries
from ritual_mapper.pipeline.redact import redact

OUT = Path(__file__).resolve().parents[1] / "site" / "index.html"
AUTHOR = "Taufik Khan"
PALETTE = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#db2777", "#0891b2", "#65a30d", "#dc2626"]

CSS = """
:root{--bg:#fff;--fg:#1f2328;--muted:#656d76;--line:#d0d7de;--card:#f6f8fa;--accent:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#8d96a0;--line:#30363d;--card:#161b22;--accent:#58a6ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:1.9rem;margin:0 0 4px}h2{font-size:1.3rem;margin:48px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:1.05rem;margin:0 0 6px}
p{margin:8px 0}.muted{color:var(--muted)}a{color:var(--accent)}
code{font:0.88em ui-monospace,SFMono-Regular,Menlo,monospace}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.93rem}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;border-top:4px solid var(--c)}
.card ol{margin:6px 0 8px;padding-left:20px;font-size:.9rem}.stats{font-size:.88rem;color:var(--muted)}
.timeline{font-size:.86rem;border-left:2px solid var(--line);margin:12px 0;padding-left:12px}
.ev{display:grid;grid-template-columns:3.4em 1fr;column-gap:8px;padding:2px 0}.ev.gap{margin-top:12px}
.ev .step{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ev .target{grid-column:2;color:var(--muted);font-size:.82rem;overflow-wrap:anywhere}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--c);margin-right:6px}
.tag{display:inline-block;font-size:.78rem;padding:1px 8px;border-radius:10px;color:#fff;background:var(--c)}
.tag.none{background:transparent;color:var(--muted);border:1px solid var(--line)}
.rubric{margin:8px 0 0;font-size:.84rem;border-top:1px solid var(--line);padding-top:8px}
.rubric div{margin:3px 0}.rubric b{font-weight:600}.rubric .score{margin-top:6px;color:var(--muted)}
.v-for{color:#059669}.v-mixed{color:#b45309}.v-against{color:#dc2626}
@media (prefers-color-scheme:dark){.v-for{color:#3fb950}.v-mixed{color:#d29922}.v-against{color:#f85149}}
.found li{margin:4px 0}
"""


def repo_url() -> str | None:
    """GitHub URL from the git remote, so the page links to wherever the code actually lives."""
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                             check=True, cwd=OUT.parents[1]).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.split(":", 1)[1]
    return url.removesuffix(".git")


def latest_evals(conn: psycopg.Connection) -> list[tuple[dict, dict]]:
    """Latest eval run per seed, for datasets the same size as the one currently loaded.
    The loaded dataset's seed comes first."""
    current = conn.execute("SELECT users, days, seed FROM generator_runs ORDER BY id DESC LIMIT 1").fetchone()
    if not current:
        return []
    rows = conn.execute("""
        SELECT DISTINCT ON (config->'dataset'->>'seed') config, metrics FROM eval_runs
        WHERE (config->'dataset'->>'users')::int = %s AND (config->'dataset'->>'days')::int = %s
        ORDER BY config->'dataset'->>'seed', id DESC""", current[:2]).fetchall()
    return sorted(rows, key=lambda r: r[0]["dataset"]["seed"] != current[2])


def showcase_day(conn: psycopg.Connection) -> tuple[str, str] | None:
    """The user-day touching the most distinct processes (ties: fewest events, then id/date)."""
    row = conn.execute("""
        SELECT s.user_id, s.started_at::date::text FROM sessions s JOIN session_clusters c USING (session_id)
        GROUP BY 1, 2
        ORDER BY count(DISTINCT c.cluster_id) FILTER (WHERE c.cluster_id <> -1) DESC, sum(s.n_events), 1, 2
        LIMIT 1""").fetchone()
    return tuple(row) if row else None


def section_before_after(conn: psycopg.Connection, names: dict[int, str], colors: dict[int, str]) -> str:
    day = showcase_day(conn)
    if not day:
        return ""
    user, date = day
    events = conn.execute("""
        SELECT to_char(e.ts, 'HH24:MI'), e.app, e.action, e.target, es.session_id, c.cluster_id
        FROM events e JOIN event_sessions es ON es.event_id = e.id
        JOIN session_clusters c USING (session_id)
        WHERE e.user_id = %s AND e.ts::date = %s ORDER BY e.ts, e.id""", (user, date)).fetchall()
    rows, prev_session = [], None
    for t, app, action, target, sid, cid in events:
        color = colors.get(cid, "var(--line)")
        shown = redact(target)
        rows.append(f'<div class="ev{" gap" if prev_session not in (None, sid) else ""}">'
                    f'<span class="muted">{t}</span><span class="step"><span class="dot" style="--c:{color}">'
                    f'</span><code>{escape(app)}:{escape(action)}</code></span>'
                    + (f'<span class="target">{escape(shown)}</span>' if shown else "") + '</div>')
        prev_session = sid
    found = conn.execute("""
        SELECT c.cluster_id, to_char(min(s.started_at), 'HH24:MI'), to_char(max(s.ended_at), 'HH24:MI'), s.n_events
        FROM sessions s JOIN session_clusters c USING (session_id)
        WHERE s.user_id = %s AND s.started_at::date = %s AND c.cluster_id <> -1
        GROUP BY s.session_id, c.cluster_id, s.n_events ORDER BY 2""", (user, date)).fetchall()
    items = "".join(f'<li><span class="tag" style="--c:{colors[cid]}">{breakable(names.get(cid, f"cluster {cid}"))}</span> '
                    f'<span class="muted">{a}–{b}, {n} events</span></li>' for cid, a, b, n in found)
    n_left = sum(1 for e in events if e[5] == -1)
    return f"""
<h2>Before → after</h2>
<p><b>Before:</b> {escape(user)}'s raw activity on {date}: {len(events)} events, as an on-device agent
would log them (targets shown redacted). Gaps separate sessions.</p>
<div class="timeline">{"".join(rows)}</div>
<p><b>After:</b> the processes found in that day.</p>
<ul class="found">{items}</ul>
<p class="muted">{n_left} of {len(events)} events belong to no process (chat, newsletters, meetings, short sessions).</p>"""


RUBRIC_RE = re.compile(r"(repetitiveness|decision|data|systems|exceptions): (for|mixed|against), ")


def breakable(name: str) -> str:
    """Escape a snake_case name and let it wrap only at underscores."""
    return escape(name).replace("_", "_<wbr>")


def rubric_html(rationale: str) -> str:
    """Render a v2 rationale ("factor: verdict, reason; ... . Score: ...", written by
    label.score_label) as one row per factor. Anything else (v1, mock) stays a paragraph."""
    body, _, score = rationale.rpartition(". Score: ")
    parts = RUBRIC_RE.split(body)[1:]          # [factor, verdict, reason, factor, verdict, reason, ...]
    if not score or len(parts) != 15:
        return f'<p class="stats">{escape(rationale)}</p>'
    rows = "".join(f'<div><b>{f}</b> <span class="v-{v}">{v}</span> · {escape(r.strip().rstrip(";.").strip())}</div>'
                   for f, v, r in zip(parts[0::3], parts[1::3], parts[2::3]))
    return f'<div class="rubric">{rows}<div class="score">Score: {escape(score.rstrip("."))}</div></div>'


def section_processes(procs: list[dict], colors: dict[int, str]) -> str:
    cards = []
    for p in procs:
        steps = "".join(f"<li><code>{escape(s['app'])}:{escape(s['action'])}</code> "
                        # the mock labeller repeats the step as its description; skip the echo
                        + (escape(s["description"]) if s["description"] != f"{s['app']}:{s['action']}" else "")
                        + "</li>" for s in p["steps"])
        cards.append(f"""<div class="card" style="--c:{colors[p['cluster_id']]}">
<h3>{breakable(p['process_name'])}</h3>
<div class="stats">{p['size']} sessions · median {p['median_seconds'] / 60:.1f} min ·
automation {p['automation_potential']}/5 · agreement {p['agreement']:.2f}</div>
<ol>{steps}</ol>{rubric_html(p['rationale'])}</div>""")
    model = escape(procs[0]["model"]) if procs else "?"
    return f"""
<h2>Discovered processes</h2>
<p class="muted">Named by <code>{model}</code> from the 10 most typical sessions of each cluster
(redacted data only).</p>
<div class="cards">{"".join(cards)}</div>"""


METRIC_ROWS = [("ari", "ARI"), ("purity", "Purity"), ("coverage", "Coverage"),
               ("label_match", "Label match"), ("label_agreement", "Label agreement"),
               ("mixed_session_rate", "Mixed-session rate"), ("pii_leak_rate", "PII leak rate"),
               ("noise_share", "Left unclustered"), ("n_clusterable_sessions", "Clusterable sessions")]


def section_metrics(evals: list[tuple[dict, dict]]) -> str:
    if not evals:
        return ""
    head = "".join(f"<th>seed {c['dataset']['seed']}{' (main)' if i == 0 else ' (held out)'}</th>"
                   for i, (c, _) in enumerate(evals))
    body = "".join(f"<tr><td>{label}</td>" + "".join(f'<td class="num">{m.get(key, "–")}</td>' for _, m in evals)
                   + "</tr>" for key, label in METRIC_ROWS)
    body += "<tr><td>Labeller</td>" + "".join(
        f'<td class="num">{escape(c["llm_model"] if c["llm_backend"] != "mock" else "mock")}</td>'
        for c, _ in evals) + "</tr>"
    cfg, m = evals[0]
    config = {"dataset": f"{cfg['dataset']['users']} users × {cfg['dataset']['days']} days, "
                         f"{cfg['dataset']['n_events']} events",
              "session gap": f"{cfg['session_gap_minutes']} min", "embedding": cfg["embed_backend"],
              "min session events": cfg["min_session_events"], "min cluster size": cfg["min_cluster_size"],
              "merge / attach similarity": cfg["cluster_merge_sim"],
              "LLM": f"{cfg['llm_backend']} · {cfg['llm_samples']} samples · T={cfg['llm_temperature']} · "
                     f"prompt {cfg['prompt_version']}"}
    cfg_rows = "".join(f"<tr><td>{k}</td><td><code>{escape(str(v))}</code></td></tr>" for k, v in config.items())
    return f"""
<h2>Evaluation against ground truth</h2>
<p>The generator plants known processes and writes a hidden answer key that only the evaluator reads.
Settings were chosen on the main dataset; the held-out seed was never looked at while tuning.
PII leak rate: <b>{m['pii_leak_rate']}</b> ({m['n_planted_pii']} planted PII strings checked).</p>
<div class="table"><table><tr><th>Metric</th>{head}</tr>{body}</table></div>
<h3 style="margin-top:20px">Run config</h3>
<div class="table"><table>{cfg_rows}</table></div>"""


def section_story(base: dict, m: dict, cfg: dict) -> str:
    return f"""
<h2>What broke and how I fixed it</h2>
<p>Plain HDBSCAN (min_cluster_size {base['min_cluster_size']}) on this exact data finds
<b>{base['n_clusters']} clusters</b>, leaves <b>{base['noise_share']:.0%}</b> of sessions unclustered and
scores <b>ARI {base['ari']}</b>. Many sessions have identical step sequences, so every exact variant
of a process (a step skipped, a step repeated) forms its own dense blob, and runs with one interleaved
chat message fall outside all of them.</p>
<p>The fix is two small steps after HDBSCAN, using one threshold ({cfg['cluster_merge_sim']} cosine):
merge clusters whose centroids are that similar (variants → process), then attach unclustered sessions
to the nearest centroid if they are that similar. Result: <b>{m['n_clusters']} clusters</b>,
<b>{m['noise_share']:.0%}</b> unclustered, <b>ARI {m['ari']}</b>, coverage <b>{m['coverage']}</b>.</p>"""


def section_limits(m: dict, cfg: dict) -> str:
    return f"""
<h2>Known limits</h2>
<ul>
<li><b>Synthetic data.</b> The processes, noise and timing come from my own generator. Real desktop
logs are messier, and held-out seeds come from the same generator, so they test stability, not realism.</li>
<li><b>One run per session.</b> Sessions are split on idle gaps and assumed to hold one process run;
{m['mixed_session_rate']:.1%} of sessions actually hold more than one. v2 would segment sessions into cases.</li>
<li><b>Threshold chosen on seed {cfg['dataset']['seed']}.</b> The merge threshold ({cfg['cluster_merge_sim']}) was
picked while looking at that seed's ARI; the held-out seed checks that it isn't overfitted to it.</li>
</ul>"""


def build(conn: psycopg.Connection) -> str:
    procs = process_summaries(conn)
    colors = {p["cluster_id"]: PALETTE[i % len(PALETTE)] for i, p in enumerate(procs)}
    names = {p["cluster_id"]: p["process_name"] for p in procs}
    evals = latest_evals(conn)
    if not evals:
        raise SystemExit("no eval runs for the loaded dataset: run `ritual evaluate` first")
    cfg, m = evals[0]
    url = repo_url()
    link = f' · <a href="{escape(url)}">GitHub</a>' if url else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ritual-mapper</title>
<meta name="description" content="Discovering repeated back-office processes from desktop activity logs">
<style>{CSS}</style></head>
<body><main>
<h1>ritual-mapper</h1>
<p>Finds the repeated back-office processes hidden in raw desktop activity logs, names them with an
LLM, and proves the result against ground truth.</p>
<p class="muted">Built by {AUTHOR}{link}</p>
{section_before_after(conn, names, colors)}
{section_processes(procs, colors)}
{section_metrics(evals)}
{section_story(raw_hdbscan_baseline(conn), m, cfg)}
{section_limits(m, cfg)}
<p class="muted" style="margin-top:48px">Generated {datetime.now():%Y-%m-%d %H:%M} from the pipeline database.</p>
</main></body></html>
"""


def write_site(conn: psycopg.Connection, out: Path = OUT) -> Path:
    out.parent.mkdir(exist_ok=True)
    out.write_text(build(conn))
    return out
