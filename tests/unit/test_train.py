"""Tests for mlplatform.training.train — single-process CPU training loop.

We run in single-process mode (no DDP) by not setting LOCAL_RANK/RANK/WORLD_SIZE
env vars and using gloo backend with world_size=1. All S3 and metrics calls are
mocked so this test has no network/Docker requirements.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mlplatform.core.job_spec import (
    CheckpointingConfig,
    DatasetRef,
    DistributedConfig,
    ExperimentConfig,
    InfraConfig,
    JobSpec,
    ObservabilityConfig,
    TrainingConfig,
)


# ---------------------------------------------------------------------------
# Helpers to build a minimal in-memory dataset
# ---------------------------------------------------------------------------
def _make_parquet_bytes(n: int = 20, pts: int = 64, num_classes: int = 5, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    flat = rng.standard_normal((n, pts * 3), dtype=np.float32)
    labels = rng.integers(0, num_classes, size=n, dtype=np.int64)
    table = pa.table({
        "sample_id": pa.array(range(n), type=pa.int64()),
        "points": pa.array(flat.tolist(), type=pa.list_(pa.float32())),
        "label": pa.array(labels.tolist(), type=pa.int64()),
    })
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return buf.getvalue()


def _make_manifest_json(name: str = "nyc_v1", n: int = 20, pts: int = 64) -> bytes:
    import json
    return json.dumps({
        "name": name,
        "version": "1.0.0",
        "s3_prefix": f"s3://ml-datasets/{name}/",
        "format": "parquet",
        "num_samples": n,
        "points_per_sample": pts,
        "features": ["x", "y", "z"],
        "num_classes": 5,
        "created_at": "2026-05-23T00:00:00+00:00",
        "seed": 0,
    }).encode()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def minimal_job_spec(tmp_path: Path) -> JobSpec:
    return JobSpec(
        job_id="train-test-001",
        experiment=ExperimentConfig(
            name="train_test",
            dataset=DatasetRef(name="nyc_v1", prefetch_workers=0),
            training=TrainingConfig(
                epochs=1,
                batch_size=8,
                log_interval_steps=1,
                eval_interval_steps=1000,
            ),
            observability=ObservabilityConfig(),
        ),
        infra=InfraConfig(
            backend="local",
            distributed=DistributedConfig(num_nodes=1, gpus_per_node=0, backend="gloo"),
            checkpointing=CheckpointingConfig(
                enabled=True,
                save_interval_steps=5,
                checkpoint_uri=f"s3://ml-checkpoints/",
                keep_last_n=2,
            ),
        ),
    )


@pytest.fixture()
def mock_s3_with_data():
    """Returns a MemoryS3 pre-loaded with a dataset."""
    from tests.conftest import MemoryS3

    fs = MemoryS3()
    parquet_data = _make_parquet_bytes(n=20, pts=64)
    manifest_data = _make_manifest_json(n=20, pts=64)
    fs._files["ml-datasets/nyc_v1/shard-00000.parquet"] = parquet_data
    fs._files["ml-datasets/nyc_v1/manifest.json"] = manifest_data
    return fs


# ---------------------------------------------------------------------------
# _init_ddp
# ---------------------------------------------------------------------------
class TestInitDdp:
    def test_single_process_defaults(self, monkeypatch):
        """When DDP env vars are absent, should set sensible defaults."""
        for var in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            monkeypatch.delenv(var, raising=False)

        from mlplatform.training.train import _init_ddp

        with patch("torch.distributed.init_process_group"):
            rank, world_size = _init_ddp("gloo")

        assert rank == 0
        assert world_size == 1


# ---------------------------------------------------------------------------
# _save_checkpoint
# ---------------------------------------------------------------------------
class TestSaveCheckpoint:
    def test_saves_state_dict_to_s3(self, minimal_job_spec):
        from mlplatform.training.model import build_model
        from mlplatform.training.train import _save_checkpoint
        from tests.conftest import MemoryS3

        fs = MemoryS3()
        model = build_model(num_classes=5)

        with patch("mlplatform.training.train.get_s3fs", return_value=fs):
            _save_checkpoint(model, step=50, job_spec=minimal_job_spec)

        # The checkpoint should be in the memory FS
        saved_paths = [k for k in fs._files if k.endswith(".pt")]
        assert len(saved_paths) == 1
        assert "train-test-001" in saved_paths[0]
        assert "000050" in saved_paths[0]

        # The saved bytes should be a valid torch checkpoint
        raw = fs._files[saved_paths[0]]
        ckpt = torch.load(io.BytesIO(raw), weights_only=True)
        assert "state_dict" in ckpt
        assert ckpt["step"] == 50


# ---------------------------------------------------------------------------
# train() — full loop
# ---------------------------------------------------------------------------
class TestTrainLoop:
    def test_cpu_single_process_train_completes(self, minimal_job_spec, mock_s3_with_data):
        """Single-process CPU training loop should complete without errors."""
        from mlplatform.training.train import train

        metrics_log_calls: list[dict] = []

        def fake_log(self, metrics_dict, step=None):
            metrics_log_calls.append(dict(metrics_dict))

        with (
            patch("mlplatform.data.generate.get_s3fs", return_value=mock_s3_with_data),
            patch("mlplatform.data.dataset.get_s3fs", return_value=mock_s3_with_data),
            patch("mlplatform.training.train.get_s3fs", return_value=mock_s3_with_data),
            patch("torch.distributed.init_process_group"),
            patch("torch.distributed.destroy_process_group"),
            patch("torch.distributed.is_initialized", return_value=False),
            patch("mlplatform.observability.metrics.MetricsLogger.log", fake_log),
            patch("mlplatform.observability.metrics.MetricsLogger._init_wandb_if_rank0"),
            patch("mlplatform.observability.metrics.MetricsLogger._start_system_metrics_thread"),
            patch("mlplatform.observability.metrics.MetricsLogger.close"),
        ):
            train(minimal_job_spec)

        # Should have logged at least once (log_interval_steps=1)
        assert len(metrics_log_calls) > 0
        # Every log call should have the expected keys
        for call in metrics_log_calls:
            assert "train_loss" in call
            assert "learning_rate" in call

    def test_loss_is_finite(self, minimal_job_spec, mock_s3_with_data):
        losses = []

        def capture_log(self, metrics_dict, step=None):
            if "train_loss" in metrics_dict:
                losses.append(metrics_dict["train_loss"])

        with (
            patch("mlplatform.data.generate.get_s3fs", return_value=mock_s3_with_data),
            patch("mlplatform.data.dataset.get_s3fs", return_value=mock_s3_with_data),
            patch("mlplatform.training.train.get_s3fs", return_value=mock_s3_with_data),
            patch("torch.distributed.init_process_group"),
            patch("torch.distributed.destroy_process_group"),
            patch("torch.distributed.is_initialized", return_value=False),
            patch("mlplatform.observability.metrics.MetricsLogger.log", capture_log),
            patch("mlplatform.observability.metrics.MetricsLogger._init_wandb_if_rank0"),
            patch("mlplatform.observability.metrics.MetricsLogger._start_system_metrics_thread"),
            patch("mlplatform.observability.metrics.MetricsLogger.close"),
        ):
            from mlplatform.training.train import train
            train(minimal_job_spec)

        assert all(torch.isfinite(torch.tensor(l)) for l in losses)
