"""ExecutionBackend protocol — the pluggable seam (AD-003).

Every backend (local, ssh, kubernetes) implements the same three methods.
Switching environments is a config change, not a code rewrite. The Metaflow
DAG and CLI never reference any specific backend.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from mlplatform.core.job_spec import JobSpec

JobState = Literal["PENDING", "RUNNING", "SUCCEEDED", "FAILED", "UNKNOWN"]


@dataclass
class JobStatus:
    job_id: str
    state: JobState
    started_at: datetime | None = None
    finished_at: datetime | None = None
    detail: str | None = None


@runtime_checkable
class ExecutionBackend(Protocol):
    """Contract every backend implements."""

    name: str

    def submit(self, job_spec: JobSpec) -> str:
        """Submit a job. Returns a backend-scoped job id."""
        ...

    def status(self, job_id: str) -> JobStatus:
        """Return current job status."""
        ...

    def logs(self, job_id: str) -> Iterator[str]:
        """Yield log lines for the job (streams while running)."""
        ...


def resolve_backend(infra) -> ExecutionBackend:  # noqa: ANN001 (avoid circular import at top)
    """Factory: pick a backend from infra.backend."""
    from mlplatform.core.job_spec import InfraConfig

    assert isinstance(infra, InfraConfig)

    if infra.backend == "local":
        from mlplatform.core.backends.local import LocalBackend

        return LocalBackend()
    if infra.backend == "ssh":
        raise NotImplementedError("SSHBackend lands in Phase 2.")
    if infra.backend == "kubernetes":
        raise NotImplementedError("KubernetesBackend lands in Phase 3.")
    raise ValueError(f"Unknown backend: {infra.backend}")
