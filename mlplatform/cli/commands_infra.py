"""Implementation for `ml infra {up,down,status}` — thin wrapper around `docker compose`."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from rich.console import Console

console = Console()
err_console = Console(stderr=True, style="bold red")

# Repo-root-relative path. mlplatform/cli/commands_infra.py → parents[2] = repo root.
COMPOSE_FILE = Path(__file__).resolve().parents[2] / "infra" / "docker-compose.yml"


def _require_docker() -> None:
    if shutil.which("docker") is None:
        err_console.print("docker is not on PATH. Install Docker Desktop and retry.")
        raise SystemExit(1)
    if not COMPOSE_FILE.exists():
        err_console.print(f"Compose file not found: {COMPOSE_FILE}")
        raise SystemExit(1)


def _compose(*args: str) -> int:
    cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), *args]
    console.print(f"[dim]$ {' '.join(cmd)}[/dim]")
    return subprocess.call(cmd)


def compose_up(detach: bool = True) -> None:
    _require_docker()
    args = ["up"]
    if detach:
        args.append("-d")
    rc = _compose(*args)
    if rc != 0:
        raise SystemExit(rc)
    console.print("\n[bold green]Stack endpoints:[/bold green]")
    console.print("  MinIO console     http://localhost:9001  (minioadmin / minioadmin)")
    console.print("  Metaflow service  http://localhost:8080")
    console.print("  Prometheus        http://localhost:9090")
    console.print("  Pushgateway       http://localhost:9091")
    console.print("  Grafana           http://localhost:3000  (admin / admin)")


def compose_down(volumes: bool = False) -> None:
    _require_docker()
    args = ["down"]
    if volumes:
        args.append("-v")
    rc = _compose(*args)
    if rc != 0:
        raise SystemExit(rc)


def compose_status() -> None:
    _require_docker()
    rc = _compose("ps")
    if rc != 0:
        raise SystemExit(rc)
