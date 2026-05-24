"""Typed configuration models for the ML Platform.

Three config domains, owned by different personas (see AD-006/AD-007 in the PRD):

    ExperimentConfig — owned by data scientists  (what to train)
    InfraConfig      — owned by MLOps engineers   (how/where to execute)
    JobSpec          — composed from both         (a single submittable unit)

These are pydantic v2 models. They are validated as soon as configs are loaded,
which means typos and missing fields surface at the CLI, not three steps deep
into a Metaflow flow.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Experiment-side models (data-scientist owned)
# ---------------------------------------------------------------------------
class DatasetRef(BaseModel):
    """Reference to a versioned dataset in the platform's data catalog."""

    name: str = Field(..., description="Dataset name as registered in MinIO.")
    split: Literal["train", "val", "test"] = "train"
    prefetch_workers: int = 4
    cache_strategy: Literal["none", "memory", "disk"] = "memory"
    shuffle: bool = True


class TrainingConfig(BaseModel):
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 1e-3
    optimizer: Literal["adam", "adamw", "sgd"] = "adamw"
    scheduler: Literal["none", "cosine", "step"] = "cosine"
    weight_decay: float = 0.01
    log_interval_steps: int = 10
    eval_interval_steps: int = 100


class WandbConfig(BaseModel):
    mode: Literal["online", "offline", "disabled"] = "online"
    project: str = "mlplatform"
    entity: Optional[str] = None  # noqa: UP007


class PrometheusConfig(BaseModel):
    pushgateway_url: str = "http://localhost:9091"
    push_interval_seconds: int = 10
    job_name: str = "training"


class DashboardsConfig(BaseModel):
    primary_metric: str = "train_loss"
    alert_on: list[dict[str, Any]] = Field(default_factory=list)


class ObservabilityConfig(BaseModel):
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    prometheus: PrometheusConfig = Field(default_factory=PrometheusConfig)
    dashboards: DashboardsConfig = Field(default_factory=DashboardsConfig)
    log_gpu_metrics: bool = True
    metrics_interval_seconds: int = 10


class ExperimentConfig(BaseModel):
    """Owned by data scientists: what to train, on what data."""

    name: str = Field(..., description="Experiment name — used as run group / artifact prefix.")
    dataset: DatasetRef
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)


# ---------------------------------------------------------------------------
# Infra-side models (MLOps-engineer owned)
# ---------------------------------------------------------------------------
class DistributedConfig(BaseModel):
    num_nodes: int = 1
    gpus_per_node: int = 0  # 0 ⇒ CPU only (Phase 1 default on M1)
    backend: Literal["nccl", "gloo"] = "gloo"
    strategy: Literal["ddp", "fsdp"] = "ddp"
    mixed_precision: Literal["no", "fp16", "bf16"] = "no"


class RuntimeConfig(BaseModel):
    docker_image: Optional[str] = None  # noqa: UP007 — Phase 1 runs without Docker
    timeout_minutes: int = 60
    max_retries: int = 0


class CheckpointingConfig(BaseModel):
    enabled: bool = True
    save_interval_steps: int = 100
    checkpoint_uri: str = "s3://ml-checkpoints/"
    keep_last_n: int = 3
    resume_from_latest: bool = False


class S3Config(BaseModel):
    endpoint_url: str = "http://localhost:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    region: str = "us-east-1"


class MetaflowConfig(BaseModel):
    service_url: str = "http://localhost:8080"
    default_datastore: Literal["s3", "local"] = "s3"
    datastore_root: str = "s3://metaflow/"


class InfraConfig(BaseModel):
    """Owned by MLOps: where and how this runs."""

    backend: Literal["local", "ssh", "kubernetes"] = "local"
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    checkpointing: CheckpointingConfig = Field(default_factory=CheckpointingConfig)
    s3: S3Config = Field(default_factory=S3Config)
    metaflow: MetaflowConfig = Field(default_factory=MetaflowConfig)

    # Backend-specific extras (only validated when the matching backend is used)
    ssh_host: Optional[str] = None  # noqa: UP007
    ssh_user: Optional[str] = None  # noqa: UP007
    k8s_cluster: Optional[str] = None  # noqa: UP007
    k8s_namespace: Optional[str] = None  # noqa: UP007

    @model_validator(mode="after")
    def _check_backend_fields(self) -> "InfraConfig":
        if self.backend == "ssh" and not (self.ssh_host and self.ssh_user):
            raise ValueError("backend=ssh requires ssh_host and ssh_user")
        if self.backend == "kubernetes" and not self.k8s_cluster:
            raise ValueError("backend=kubernetes requires k8s_cluster")
        return self


# ---------------------------------------------------------------------------
# Composed submittable unit
# ---------------------------------------------------------------------------
class JobSpec(BaseModel):
    """A fully-resolved, submittable training job."""

    job_id: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("job-%Y%m%dT%H%M%SZ"))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    experiment: ExperimentConfig
    infra: InfraConfig
