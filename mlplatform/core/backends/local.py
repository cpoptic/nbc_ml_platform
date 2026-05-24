"""LocalBackend — runs the Metaflow training flow as a subprocess on this host.

Submitting a job means:
  1. Serialize JobSpec to a temp JSON file the flow can read
  2. Spawn `python -m mlplatform.flows.training_flow run --job-spec <path>`
  3. Track the PID and capture stdout/stderr to a per-job log file
  4. Return the job id (same as JobSpec.job_id)

`status()` and `logs()` read the per-job state/log file. This keeps the local
backend dependency-free — no extra services needed beyond what's already in
the Compose stack.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from mlplatform.core.backends.base import JobStatus
from mlplatform.core.job_spec import JobSpec

JOB_ROOT = Path.home() / ".mlplatform" / "jobs"


class LocalBackend:
    name = "local"

    def __init__(self) -> None:
        JOB_ROOT.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────── submit ────────────────────────────
    def submit(self, job_spec: JobSpec) -> str:
        job_dir = JOB_ROOT / job_spec.job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        spec_path = job_dir / "job_spec.json"
        spec_path.write_text(job_spec.model_dump_json(indent=2))

        log_path = job_dir / "stdout.log"
        status_path = job_dir / "status.json"

        env = os.environ.copy()
        env["MLPLATFORM_JOB_SPEC"] = str(spec_path)
        env["MLPLATFORM_JOB_ID"] = job_spec.job_id
        # Metaflow service config — picked up by Metaflow client + flow runs
        env["METAFLOW_DEFAULT_METADATA"] = "service"
        env["METAFLOW_SERVICE_URL"] = job_spec.infra.metaflow.service_url
        env["METAFLOW_DEFAULT_DATASTORE"] = job_spec.infra.metaflow.default_datastore
        env["METAFLOW_DATASTORE_SYSROOT_S3"] = job_spec.infra.metaflow.datastore_root
        env["METAFLOW_S3_ENDPOINT_URL"] = job_spec.infra.s3.endpoint_url
        env["MLPLATFORM_S3_ENDPOINT_URL"] = job_spec.infra.s3.endpoint_url
        env["AWS_ACCESS_KEY_ID"] = job_spec.infra.s3.access_key
        env["AWS_SECRET_ACCESS_KEY"] = job_spec.infra.s3.secret_key
        env["AWS_DEFAULT_REGION"] = job_spec.infra.s3.region
        env["WANDB_RUN_ID"] = job_spec.job_id

        cmd = [
            sys.executable,
            "-m",
            "mlplatform.flows.training_flow",
            "--no-pylint",
            "run",
            "--job-spec-path",
            str(spec_path),
        ]

        log_file = log_path.open("w", buffering=1)
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        self._write_status(
            status_path,
            JobStatus(
                job_id=job_spec.job_id,
                state="RUNNING",
                started_at=datetime.now(timezone.utc),
                detail=f"pid={proc.pid}",
            ),
            pid=proc.pid,
        )

        return job_spec.job_id

    # ──────────────────────────── status ────────────────────────────
    def status(self, job_id: str) -> JobStatus:
        status_path = JOB_ROOT / job_id / "status.json"
        if not status_path.exists():
            return JobStatus(job_id=job_id, state="UNKNOWN", detail="no status file")

        raw = json.loads(status_path.read_text())
        state = raw["state"]
        pid = raw.get("pid")

        # Refresh RUNNING → SUCCEEDED/FAILED by checking the pid
        if state == "RUNNING" and pid:
            if not _pid_alive(pid):
                exit_code_path = JOB_ROOT / job_id / "exit_code"
                if exit_code_path.exists():
                    rc = int(exit_code_path.read_text().strip())
                else:
                    rc = 0  # best effort — pid gone, assume success
                new_state = "SUCCEEDED" if rc == 0 else "FAILED"
                status = JobStatus(
                    job_id=job_id,
                    state=new_state,
                    started_at=_iso(raw.get("started_at")),
                    finished_at=datetime.now(timezone.utc),
                    detail=f"exit={rc}",
                )
                self._write_status(status_path, status, pid=pid)
                return status

        return JobStatus(
            job_id=job_id,
            state=state,
            started_at=_iso(raw.get("started_at")),
            finished_at=_iso(raw.get("finished_at")),
            detail=raw.get("detail"),
        )

    # ──────────────────────────── logs ────────────────────────────
    def logs(self, job_id: str) -> Iterator[str]:
        log_path = JOB_ROOT / job_id / "stdout.log"
        if not log_path.exists():
            yield f"(no logs yet for {job_id})"
            return
        with log_path.open() as f:
            for line in f:
                yield line.rstrip("\n")

    # ──────────────────────────── helpers ────────────────────────────
    @staticmethod
    def _write_status(path: Path, status: JobStatus, pid: int | None = None) -> None:
        payload = asdict(status)
        for k in ("started_at", "finished_at"):
            v = payload.get(k)
            if isinstance(v, datetime):
                payload[k] = v.isoformat()
        if pid is not None:
            payload["pid"] = pid
        path.write_text(json.dumps(payload, indent=2))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


# Suppress unused-import warning — signal kept for future SIGTERM hooks
_ = signal
_ = time
