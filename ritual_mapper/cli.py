"""Entry point: `uv run ritual <command>`."""
import typer

from ritual_mapper.db import init_db as _init_db

app = typer.Typer(help="ritual-mapper: find repeated processes in activity logs")


@app.command("init-db")
def init_db() -> None:
    """Create tables and the pgvector extension."""
    _init_db()


@app.command()
def generate(users: int = 50, days: int = 10, seed: int = 42) -> None:
    """Write synthetic events + ground truth."""
    from ritual_mapper.generator.simulate import generate as _generate
    n = _generate(users, days, seed)
    typer.echo(f"wrote {n} events ({users} users x {days} days, seed {seed})")


@app.command()
def pipeline() -> None:
    """Run sessionize → redact → embed → cluster → label.

    One connection, one commit per step: a failure leaves earlier steps' output in place."""
    from ritual_mapper.config import settings
    from ritual_mapper.db import connect
    from ritual_mapper.pipeline.cluster import cluster_sessions
    from ritual_mapper.pipeline.embed import embed_sessions
    from ritual_mapper.pipeline.label import label_all
    from ritual_mapper.pipeline.redact import redact_sessions
    from ritual_mapper.pipeline.sessionize import sessionize

    with connect() as conn:
        n = sessionize(conn, settings.session_gap_minutes)
        conn.commit()
        typer.echo(f"sessionize: {n} sessions (gap {settings.session_gap_minutes} min)")
        n = redact_sessions(conn)
        conn.commit()
        typer.echo(f"redact: {n} sessions")
        n, dim = embed_sessions(conn, settings.embed_backend, settings.embed_model)
        conn.commit()
        typer.echo(f"embed: {n} sessions, {dim} dims ({settings.embed_backend})")
        sizes = cluster_sessions(conn, settings.min_cluster_size, settings.min_session_events,
                                 settings.cluster_merge_sim)
        conn.commit()
        typer.echo(f"cluster: {len(sizes) - (-1 in sizes)} clusters, sizes {sizes}")
        n, calls = label_all(conn)
        typer.echo(f"label: {n} clusters ({settings.llm_backend}, {settings.llm_samples} samples, "
                   f"{calls} API calls)")


@app.command()
def evaluate() -> None:
    """Score the pipeline against ground truth and write reports/<timestamp>.md.
    Exits 1 if ARI < MIN_ARI, which makes this command the CI gate."""
    from ritual_mapper.config import settings
    from ritual_mapper.db import connect
    from ritual_mapper.evals.metrics import run_all
    from ritual_mapper.evals.report import write_report

    with connect() as conn:
        metrics = run_all(conn)
        path = write_report(metrics, conn)
    for k, v in metrics.items():
        if not k.startswith("_"):
            typer.echo(f"{k:24} {v}")
    typer.echo(f"report: {path}")
    if metrics["ari"] < settings.min_ari:
        typer.echo(f"FAIL: ARI {metrics['ari']} < MIN_ARI {settings.min_ari}", err=True)
        raise typer.Exit(1)


@app.command()
def site() -> None:
    """Write site/index.html, a self-contained results page built from the latest DB state."""
    from ritual_mapper.db import connect
    from ritual_mapper.site import write_site

    with connect() as conn:
        typer.echo(f"site: {write_site(conn)}")


if __name__ == "__main__":
    app()
