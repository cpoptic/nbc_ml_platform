"""Metaflow DAG for training runs.

Steps:
    start    → load + validate JobSpec
    prepare  → verify dataset exists in MinIO
    train    → launch torchrun (DDP) via subprocess; stream logs
    evaluate → load best checkpoint, compute holdout metrics (placeholder)
    register → record run lineage + artifact URIs as Metaflow artifacts
    end      → summarize

Invocation (typically by LocalBackend):
    python -m mlplatform.flows.training_flow run --job-spec-path /tmp/spec.json

The flow itself is backend-agnostic: it always shells out to torchrun. When
SSHBackend (Phase 2) and KubernetesBackend (Phase 3) land, they replace the
*launcher* of this flow — the flow's internal shape stays the same.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from metaflow import FlowSpec, Parameter, current, step

from mlplatform.core.job_spec import JobSpec


class TrainingFlow(FlowSpec):
    """Orchestrates a training run end-to-end."""

    job_spec_path = Parameter(
        "job-spec-path",
        help="Path to serialized JobSpec JSON.",
        required=True,
    )

    @step
    def start(self) -> None:
        spec_path = Path(str(self.job_spec_path))
        if not spec_path.exists():
            raise FileNotFoundError(f"JobSpec not found at {spec_path}")
        self.job_spec_json = spec_path.read_text()
        self.job_spec = JobSpec.model_validate_json(self.job_spec_json)
        self.job_id = self.job_spec.job_id
        print(f"[start] job_id={self.job_id} experiment={self.job_spec.experiment.name}")
        self.next(self.prepare)

    @step
    def prepare(self) -> None:
        """Verify the referenced dataset exists; surface friendly error if not."""
        from mlplatform.data.generate import load_manifest

        ds_name = self.job_spec.experiment.dataset.name
        try:
            manifest = load_manifest(ds_name)
        except FileNotFoundError as e:
            raise RuntimeError(
                f"Dataset '{ds_name}' not found. Generate it first: "
                f"ml dataset generate --name {ds_name}"
            ) from e
        self.dataset_manifest = manifest.model_dump()
        print(
            f"[prepare] dataset={manifest.name} v{manifest.version} "
            f"samples={manifest.num_samples}"
        )
        self.next(self.train)

    @step
    def train(self) -> None:
        """Launch torchrun (DDP) as a child process. Inherits env (MinIO/W&B creds)."""
        nproc = max(1, int(self.job_spec.infra.distributed.gpus_per_node) or 2)
        # On CPU we still simulate 2 workers to exercise DDP wiring.
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            "--standalone",
            "-m",
            "mlplatform.training.train",
            "--job-spec-path",
            str(self.job_spec_path),
        ]
        print(f"[train] launching: {' '.join(cmd)}")
        env = os.environ.copy()
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"torchrun exited with code {rc}")
        self.torchrun_exit_code = rc
        self.world_size = nproc
        self.next(self.evaluate)

    @step
    def evaluate(self) -> None:
        """Placeholder evaluation — Phase 4 will load latest checkpoint + score on val split."""
        # Record where the final checkpoint should be
        self.final_checkpoint_uri = (
            f"{self.job_spec.infra.checkpointing.checkpoint_uri.rstrip('/')}/{self.job_id}/"
        )
        self.eval_metrics = {"eval_accuracy_placeholder": 0.0}
        print(f"[evaluate] placeholder. checkpoint dir: {self.final_checkpoint_uri}")
        self.next(self.register)

    @step
    def register(self) -> None:
        """Record run lineage as Metaflow artifacts (joinable via metadata service)."""
        self.run_url = (
            f"http://localhost:8080/flows/{current.flow_name}/runs/{current.run_id}"
        )
        self.summary = {
            "job_id": self.job_id,
            "experiment": self.job_spec.experiment.name,
            "dataset": self.job_spec.experiment.dataset.name,
            "world_size": self.world_size,
            "checkpoint_uri": self.final_checkpoint_uri,
            "run_url": self.run_url,
        }
        print(f"[register] {self.summary}")
        self.next(self.end)

    @step
    def end(self) -> None:
        print(f"[end] {current.flow_name}/{current.run_id} → SUCCESS")
        for k, v in self.summary.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    TrainingFlow()
