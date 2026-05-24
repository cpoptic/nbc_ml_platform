"""Shared pytest fixtures for the mlplatform test suite."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mlplatform.core.job_spec import (
    DatasetRef,
    DistributedConfig,
    ExperimentConfig,
    InfraConfig,
    JobSpec,
    ObservabilityConfig,
    TrainingConfig,
)


# ---------------------------------------------------------------------------
# Minimal valid config objects
# ---------------------------------------------------------------------------
@pytest.fixture()
def dataset_ref() -> DatasetRef:
    return DatasetRef(name="nyc_v1", split="train", prefetch_workers=2)


@pytest.fixture()
def experiment_config(dataset_ref: DatasetRef) -> ExperimentConfig:
    return ExperimentConfig(
        name="test_experiment",
        dataset=dataset_ref,
        training=TrainingConfig(epochs=1, batch_size=4, log_interval_steps=1),
        observability=ObservabilityConfig(),
    )


@pytest.fixture()
def infra_config() -> InfraConfig:
    return InfraConfig(
        backend="local",
        distributed=DistributedConfig(num_nodes=1, gpus_per_node=0, backend="gloo"),
    )


@pytest.fixture()
def job_spec(experiment_config: ExperimentConfig, infra_config: InfraConfig) -> JobSpec:
    return JobSpec(job_id="test-job-001", experiment=experiment_config, infra=infra_config)


# ---------------------------------------------------------------------------
# YAML fixtures on disk (used by config loader tests)
# ---------------------------------------------------------------------------
@pytest.fixture()
def experiment_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "experiment.yaml"
    p.write_text(
        textwrap.dedent("""\
            name: yaml_experiment
            dataset:
              name: nyc_v1
              split: train
            training:
              epochs: 2
              batch_size: 8
            observability:
              wandb:
                mode: disabled
        """)
    )
    return p


@pytest.fixture()
def infra_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "infra.yaml"
    p.write_text(
        textwrap.dedent("""\
            backend: local
            distributed:
              num_nodes: 1
              gpus_per_node: 0
              backend: gloo
            s3:
              endpoint_url: http://localhost:9000
              access_key: minioadmin
              secret_key: minioadmin
        """)
    )
    return p


# ---------------------------------------------------------------------------
# Mock S3 filesystem
# ---------------------------------------------------------------------------
class MemoryS3:
    """Tiny in-memory stand-in for s3fs.S3FileSystem used in tests."""

    def __init__(self) -> None:
        self._files: dict[str, bytes] = {}

    def exists(self, path: str) -> bool:
        return path in self._files or any(k.startswith(path.rstrip("/") + "/") for k in self._files)

    def mkdir(self, path: str, **_) -> None:
        pass  # no-op — S3 has no real directories

    def ls(self, path: str) -> list[str]:
        prefix = path.rstrip("/") + "/"
        seen: set[str] = set()
        for k in self._files:
            if k.startswith(prefix):
                rel = k[len(prefix):]
                top = prefix + rel.split("/", 1)[0]
                seen.add(top)
        return sorted(seen)

    def rm(self, path: str, **_) -> None:
        self._files.pop(path, None)

    def open(self, path: str, mode: str = "rb"):
        import io

        if "w" in mode:
            buf = io.BytesIO()
            outer = self

            class _Writer:
                def write(self_, data):
                    buf.write(data)

                def __enter__(self_):
                    return self_

                def __exit__(self_, *_):
                    outer._files[path] = buf.getvalue()

            return _Writer()
        else:
            if path not in self._files:
                raise FileNotFoundError(path)
            return io.BytesIO(self._files[path])


@pytest.fixture()
def mock_s3() -> MemoryS3:
    return MemoryS3()


@pytest.fixture()
def patch_s3(mock_s3: MemoryS3):
    """Patch get_s3fs() everywhere it is called."""
    with patch("mlplatform.core.storage.get_s3fs", return_value=mock_s3), \
         patch("mlplatform.data.generate.get_s3fs", return_value=mock_s3), \
         patch("mlplatform.data.dataset.get_s3fs", return_value=mock_s3):
        yield mock_s3
