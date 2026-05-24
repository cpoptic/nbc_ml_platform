"""ml — the NBC ML Platform CLI.

Entry point declared in pyproject.toml: `ml = "mlplatform.cli.main:app"`.

Subcommands:
    ml train      — submit a training run
    ml status     — query run status from Metaflow metadata service
    ml logs       — stream / replay logs for a run
    ml dataset    — generate / list / inspect datasets in MinIO
    ml infra      — manage local Docker Compose stack (MinIO, Metaflow, Grafana, ...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from mlplatform import __version__

console = Console()
err_console = Console(stderr=True, style="bold red")

app = typer.Typer(
    name="ml",
    help="NBC ML Platform CLI — distributed training, datasets, infra.",
    no_args_is_help=True,
    add_completion=False,
)

dataset_app = typer.Typer(help="Dataset commands (generate, list, inspect, preprocess).", no_args_is_help=True)
infra_app = typer.Typer(help="Local infra commands (up, down, status).", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(infra_app, name="infra")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"ml version {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Optional[bool] = typer.Option(  # noqa: UP007
        None, "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
) -> None:
    """Root callback — global flags only."""


# ---------------------------------------------------------------------------
# ml train
# ---------------------------------------------------------------------------
@app.command()
def train(
    experiment: Path = typer.Option(..., "--experiment", "-e", exists=True, help="Path to experiment YAML."),
    infra: Optional[Path] = typer.Option(  # noqa: UP007
        None, "--infra", "-i", help="Path to infra YAML. Falls back to active profile in ~/.mlplatform/config.yaml."
    ),
    gpus: Optional[int] = typer.Option(None, "--gpus", help="Override gpus_per_node from infra config."),  # noqa: UP007
    nodes: Optional[int] = typer.Option(None, "--nodes", help="Override num_nodes from infra config."),  # noqa: UP007
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve config and print JobSpec; do not submit."),
) -> None:
    """Submit a training run."""
    from mlplatform.core.config import build_job_spec
    from mlplatform.core.backends import resolve_backend

    overrides: dict = {}
    if gpus is not None:
        overrides["distributed.gpus_per_node"] = gpus
    if nodes is not None:
        overrides["distributed.num_nodes"] = nodes

    job_spec = build_job_spec(
        experiment_path=experiment,
        infra_path=infra,
        overrides=overrides,
    )

    if dry_run:
        console.print("[bold cyan]Resolved JobSpec:[/bold cyan]")
        console.print_json(job_spec.model_dump_json(indent=2))
        raise typer.Exit()

    backend = resolve_backend(job_spec.infra)
    console.print(f"[bold cyan]Submitting via backend:[/bold cyan] {backend.__class__.__name__}")
    job_id = backend.submit(job_spec)
    console.print(f"[bold green]Submitted:[/bold green] job_id={job_id}")
    console.print(f"Stream logs:  ml logs --job-id {job_id}")
    console.print(f"Check status: ml status --job-id {job_id}")


# ---------------------------------------------------------------------------
# ml status
# ---------------------------------------------------------------------------
@app.command()
def status(
    job_id: Optional[str] = typer.Option(None, "--job-id", help="Job id. Defaults to most recent run."),  # noqa: UP007
) -> None:
    """Query run status from the Metaflow metadata service."""
    from mlplatform.cli.commands_status import show_status

    show_status(job_id)


# ---------------------------------------------------------------------------
# ml logs
# ---------------------------------------------------------------------------
@app.command()
def logs(
    job_id: Optional[str] = typer.Option(None, "--job-id", help="Job id. Defaults to most recent run."),  # noqa: UP007
    follow: bool = typer.Option(False, "--follow", "-f", help="Stream logs as they arrive."),
) -> None:
    """Stream or replay logs for a run."""
    from mlplatform.cli.commands_status import show_logs

    show_logs(job_id, follow=follow)


# ---------------------------------------------------------------------------
# ml dataset
# ---------------------------------------------------------------------------
@dataset_app.command("generate")
def dataset_generate(
    name: str = typer.Option(..., "--name", help="Dataset name (becomes the S3 prefix)."),
    samples: int = typer.Option(1000, "--samples", help="Number of point cloud samples."),
    points: int = typer.Option(2048, "--points", help="Points per sample."),
    num_classes: int = typer.Option(5, "--num-classes", help="Number of class labels."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
) -> None:
    """Generate a synthetic LiDAR dataset and upload to MinIO."""
    from mlplatform.data.generate import generate_synthetic_lidar

    manifest = generate_synthetic_lidar(
        name=name, num_samples=samples, points_per_sample=points, num_classes=num_classes, seed=seed
    )
    console.print(f"[bold green]Generated dataset:[/bold green] {manifest.name} v{manifest.version}")
    console.print(f"  Location: {manifest.s3_prefix}")
    console.print(f"  Samples:  {manifest.num_samples}  ×  {manifest.points_per_sample} points")


@dataset_app.command("preprocess")
def dataset_preprocess(
    source: str = typer.Option(..., "--source", help="Source dataset name."),
    config: Path = typer.Option(..., "--config", "-c", exists=True, help="Preprocessing config YAML."),
    output: str = typer.Option(..., "--output", help="Output dataset name."),
) -> None:
    """Run a preprocessing pipeline to produce a new versioned dataset. (Stubbed in Phase 1.)"""
    err_console.print(
        "[yellow]preprocess is stubbed in Phase 1.[/yellow] "
        "Real implementation lands in Phase 5 (geospatial data platform)."
    )
    console.print(f"  source: {source}")
    console.print(f"  config: {config}")
    console.print(f"  output: {output}")


@dataset_app.command("list")
def dataset_list() -> None:
    """List datasets in MinIO."""
    from mlplatform.data.generate import list_datasets

    datasets = list_datasets()
    if not datasets:
        console.print("[yellow]No datasets found.[/yellow] Try: ml dataset generate --name nyc_v1")
        return
    for m in datasets:
        console.print(f"  [cyan]{m.name}[/cyan]  v{m.version}  samples={m.num_samples}  ({m.s3_prefix})")


@dataset_app.command("inspect")
def dataset_inspect(name: str = typer.Option(..., "--name", help="Dataset name.")) -> None:
    """Show full manifest for a dataset."""
    from mlplatform.data.generate import load_manifest

    manifest = load_manifest(name)
    console.print_json(manifest.model_dump_json(indent=2))


# ---------------------------------------------------------------------------
# ml infra
# ---------------------------------------------------------------------------
@infra_app.command("up")
def infra_up(
    detach: bool = typer.Option(True, "--detach/--no-detach", help="Run in background."),
) -> None:
    """Start the local Docker Compose stack."""
    from mlplatform.cli.commands_infra import compose_up

    compose_up(detach=detach)


@infra_app.command("down")
def infra_down(
    volumes: bool = typer.Option(False, "--volumes", "-v", help="Also remove volumes (DESTROYS data)."),
) -> None:
    """Stop the local Docker Compose stack."""
    from mlplatform.cli.commands_infra import compose_down

    compose_down(volumes=volumes)


@infra_app.command("status")
def infra_status() -> None:
    """Show health of the local Docker Compose stack."""
    from mlplatform.cli.commands_infra import compose_status

    compose_status()


if __name__ == "__main__":
    app()
