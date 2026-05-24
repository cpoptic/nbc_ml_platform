"""Tests for mlplatform.core.job_spec — pydantic model validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mlplatform.core.job_spec import (
    CheckpointingConfig,
    DatasetRef,
    DistributedConfig,
    ExperimentConfig,
    InfraConfig,
    JobSpec,
    ObservabilityConfig,
    PrometheusConfig,
    RuntimeConfig,
    S3Config,
    TrainingConfig,
    WandbConfig,
)


# ---------------------------------------------------------------------------
# DatasetRef
# ---------------------------------------------------------------------------
class TestDatasetRef:
    def test_required_name(self):
        with pytest.raises(ValidationError):
            DatasetRef()  # type: ignore[call-arg]

    def test_defaults(self):
        ref = DatasetRef(name="nyc_v1")
        assert ref.split == "train"
        assert ref.prefetch_workers == 4
        assert ref.cache_strategy == "memory"
        assert ref.shuffle is True

    def test_invalid_split(self):
        with pytest.raises(ValidationError):
            DatasetRef(name="nyc_v1", split="invalid")  # type: ignore[arg-type]

    def test_valid_splits(self):
        for split in ("train", "val", "test"):
            assert DatasetRef(name="nyc_v1", split=split).split == split  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TrainingConfig
# ---------------------------------------------------------------------------
class TestTrainingConfig:
    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.epochs == 5
        assert cfg.batch_size == 32
        assert cfg.learning_rate == pytest.approx(1e-3)
        assert cfg.optimizer == "adamw"
        assert cfg.scheduler == "cosine"

    def test_custom_values(self):
        cfg = TrainingConfig(epochs=10, batch_size=64, learning_rate=0.01)
        assert cfg.epochs == 10
        assert cfg.batch_size == 64
        assert cfg.learning_rate == pytest.approx(0.01)

    def test_invalid_optimizer(self):
        with pytest.raises(ValidationError):
            TrainingConfig(optimizer="rmsprop")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# WandbConfig / PrometheusConfig / ObservabilityConfig
# ---------------------------------------------------------------------------
class TestObservabilityConfig:
    def test_wandb_modes(self):
        for mode in ("online", "offline", "disabled"):
            cfg = WandbConfig(mode=mode)  # type: ignore[arg-type]
            assert cfg.mode == mode

    def test_invalid_wandb_mode(self):
        with pytest.raises(ValidationError):
            WandbConfig(mode="silent")  # type: ignore[arg-type]

    def test_observability_defaults(self):
        obs = ObservabilityConfig()
        assert obs.wandb.mode == "online"
        assert obs.prometheus.pushgateway_url == "http://localhost:9091"
        assert obs.log_gpu_metrics is True

    def test_prometheus_config(self):
        prom = PrometheusConfig(pushgateway_url="http://myhost:9091", push_interval_seconds=30)
        assert prom.push_interval_seconds == 30


# ---------------------------------------------------------------------------
# DistributedConfig
# ---------------------------------------------------------------------------
class TestDistributedConfig:
    def test_defaults_cpu(self):
        cfg = DistributedConfig()
        assert cfg.num_nodes == 1
        assert cfg.gpus_per_node == 0
        assert cfg.backend == "gloo"
        assert cfg.strategy == "ddp"
        assert cfg.mixed_precision == "no"

    def test_gpu_config(self):
        cfg = DistributedConfig(gpus_per_node=8, backend="nccl", mixed_precision="bf16")
        assert cfg.gpus_per_node == 8
        assert cfg.backend == "nccl"
        assert cfg.mixed_precision == "bf16"

    def test_invalid_backend(self):
        with pytest.raises(ValidationError):
            DistributedConfig(backend="mpi")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# InfraConfig
# ---------------------------------------------------------------------------
class TestInfraConfig:
    def test_local_backend_defaults(self):
        cfg = InfraConfig()
        assert cfg.backend == "local"
        assert cfg.distributed.num_nodes == 1

    def test_ssh_backend_requires_host_and_user(self):
        with pytest.raises(ValidationError):
            InfraConfig(backend="ssh")  # missing ssh_host + ssh_user

    def test_ssh_backend_valid(self):
        cfg = InfraConfig(backend="ssh", ssh_host="192.168.1.10", ssh_user="ubuntu")
        assert cfg.backend == "ssh"
        assert cfg.ssh_host == "192.168.1.10"

    def test_kubernetes_backend_requires_cluster(self):
        with pytest.raises(ValidationError):
            InfraConfig(backend="kubernetes")  # missing k8s_cluster

    def test_kubernetes_backend_valid(self):
        cfg = InfraConfig(backend="kubernetes", k8s_cluster="eks-ml", k8s_namespace="ml-training")
        assert cfg.k8s_cluster == "eks-ml"

    def test_s3_defaults(self):
        cfg = InfraConfig()
        assert cfg.s3.endpoint_url == "http://localhost:9000"
        assert cfg.s3.access_key == "minioadmin"

    def test_checkpointing_defaults(self):
        cfg = InfraConfig()
        assert cfg.checkpointing.enabled is True
        assert cfg.checkpointing.keep_last_n == 3
        assert "ml-checkpoints" in cfg.checkpointing.checkpoint_uri


# ---------------------------------------------------------------------------
# ExperimentConfig
# ---------------------------------------------------------------------------
class TestExperimentConfig:
    def test_requires_name_and_dataset(self):
        with pytest.raises(ValidationError):
            ExperimentConfig()  # type: ignore[call-arg]

        with pytest.raises(ValidationError):
            ExperimentConfig(name="test")  # type: ignore[call-arg]

    def test_full_config(self):
        cfg = ExperimentConfig(
            name="lidar_toy",
            dataset=DatasetRef(name="nyc_v1"),
        )
        assert cfg.name == "lidar_toy"
        assert cfg.dataset.name == "nyc_v1"
        assert cfg.training.epochs == 5  # default


# ---------------------------------------------------------------------------
# JobSpec
# ---------------------------------------------------------------------------
class TestJobSpec:
    def test_job_id_auto_generated(self, experiment_config, infra_config):
        spec = JobSpec(experiment=experiment_config, infra=infra_config)
        assert spec.job_id.startswith("job-")

    def test_explicit_job_id(self, experiment_config, infra_config):
        spec = JobSpec(job_id="my-job-42", experiment=experiment_config, infra=infra_config)
        assert spec.job_id == "my-job-42"

    def test_json_roundtrip(self, job_spec: JobSpec):
        as_json = job_spec.model_dump_json()
        restored = JobSpec.model_validate_json(as_json)
        assert restored.job_id == job_spec.job_id
        assert restored.experiment.name == job_spec.experiment.name
        assert restored.infra.backend == job_spec.infra.backend

    def test_created_at_is_set(self, experiment_config, infra_config):
        spec = JobSpec(experiment=experiment_config, infra=infra_config)
        assert spec.created_at is not None
