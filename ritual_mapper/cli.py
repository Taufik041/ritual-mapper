"""Entry point: `uv run rm <command>`."""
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
def pipeline(skip_label: bool = False) -> None:
    """Run sessionize → redact → embed → cluster → label."""
    raise NotImplementedError


@app.command()
def evaluate() -> None:
    """Score the pipeline against ground truth and write reports/<timestamp>.md."""
    raise NotImplementedError


if __name__ == "__main__":
    app()
