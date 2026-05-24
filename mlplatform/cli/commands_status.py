"""Implementation for `ml status` and `ml logs`.

Queries the Metaflow metadata service (or local metadata store) for the most
recent run or a specific run id. Falls back gracefully when the service is
unreachable so the command is useful even mid-development.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from rich.console import Console
from rich.table import Table

console = Console()
err_console = Console(stderr=True, style="bold red")


def _client():
    """Lazy import — metaflow is heavy and we want CLI startup to stay snappy."""
    # Honor METAFLOW_SERVICE_URL if set; the docker-compose stack publishes the
    # metadata service on http://localhost:8080.
    os.environ.setdefault("METAFLOW_DEFAULT_METADATA", "service")
    os.environ.setdefault("METAFLOW_SERVICE_URL", "http://localhost:8080")
    from metaflow import Flow, Run

    return Flow, Run


def _resolve_run(job_id: Optional[str]):
    Flow, Run = _client()
    if job_id:
        return Run(job_id)
    flow = Flow("TrainingFlow")
    return flow.latest_run


def show_status(job_id: Optional[str]) -> None:
    try:
        run = _resolve_run(job_id)
    except Exception as e:
        err_console.print(f"Could not reach Metaflow metadata service: {e}")
        raise SystemExit(1) from e

    table = Table(title=f"Run {run.pathspec}")
    table.add_column("field", style="cyan")
    table.add_column("value")
    table.add_row("id", str(run.id))
    table.add_row("status", "SUCCESS" if run.successful else ("RUNNING" if not run.finished else "FAILED"))
    table.add_row("created_at", str(run.created_at))
    if run.finished:
        table.add_row("finished_at", str(run.finished_at))
    table.add_row("tags", ", ".join(sorted(run.tags)) or "—")
    console.print(table)

    steps_table = Table(title="Steps")
    steps_table.add_column("step", style="cyan")
    steps_table.add_column("status")
    steps_table.add_column("tasks")
    for step in run:
        steps_table.add_row(step.id, "✓" if step.finished else "…", str(sum(1 for _ in step)))
    console.print(steps_table)


def show_logs(job_id: Optional[str], follow: bool = False) -> None:
    try:
        run = _resolve_run(job_id)
    except Exception as e:
        err_console.print(f"Could not reach Metaflow metadata service: {e}")
        raise SystemExit(1) from e

    def _dump() -> None:
        for step in run:
            console.rule(f"step: {step.id}")
            for task in step:
                for log_line in task.stdout.splitlines() if task.stdout else []:
                    console.print(log_line)

    _dump()
    while follow and not run.finished:
        time.sleep(2)
        _dump()
