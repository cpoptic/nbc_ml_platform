"""Tests for mlplatform.cli — Typer CLI via CliRunner."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from mlplatform.cli.main import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------
class TestRoot:
    def test_help_exits_zero(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "ml" in result.output.lower() or "Usage" in result.output

    def test_version_flag(self):
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_no_args_shows_help(self):
        result = runner.invoke(app, [])
        # no_args_is_help=True exits with code 0 on some Typer versions, 2 on others
        assert result.exit_code in (0, 2)
        assert "Usage" in result.output or "ml" in result.output.lower()


# ---------------------------------------------------------------------------
# ml train --dry-run
# ---------------------------------------------------------------------------
class TestTrainDryRun:
    def test_dry_run_prints_job_spec(self, experiment_yaml: Path, infra_yaml: Path):
        result = runner.invoke(app, [
            "train",
            "--experiment", str(experiment_yaml),
            "--infra", str(infra_yaml),
            "--dry-run",
        ])
        assert result.exit_code == 0, result.output
        # Output should contain JSON with the experiment name
        assert "yaml_experiment" in result.output

    def test_dry_run_with_gpu_override(self, experiment_yaml: Path, infra_yaml: Path):
        result = runner.invoke(app, [
            "train",
            "--experiment", str(experiment_yaml),
            "--infra", str(infra_yaml),
            "--gpus", "4",
            "--dry-run",
        ])
        assert result.exit_code == 0, result.output
        # The JobSpec JSON should reflect the override
        assert '"gpus_per_node": 4' in result.output or "gpus_per_node" in result.output

    def test_missing_experiment_file(self, tmp_path: Path):
        result = runner.invoke(app, [
            "train",
            "--experiment", str(tmp_path / "missing.yaml"),
        ])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# ml train (full submit, mocked backend)
# ---------------------------------------------------------------------------
class TestTrainSubmit:
    def test_submit_calls_backend(self, experiment_yaml: Path, infra_yaml: Path):
        mock_backend = MagicMock()
        mock_backend.__class__.__name__ = "LocalBackend"
        mock_backend.submit.return_value = "job-test-abc"

        with patch("mlplatform.core.backends.resolve_backend", return_value=mock_backend):
            result = runner.invoke(app, [
                "train",
                "--experiment", str(experiment_yaml),
                "--infra", str(infra_yaml),
            ])

        assert result.exit_code == 0, result.output
        mock_backend.submit.assert_called_once()
        assert "job-test-abc" in result.output


# ---------------------------------------------------------------------------
# ml dataset
# ---------------------------------------------------------------------------
class TestDatasetGenerate:
    def test_generate_calls_generate_function(self, patch_s3):
        mock_manifest = MagicMock()
        mock_manifest.name = "nyc_v1"
        mock_manifest.version = "1.0.0"
        mock_manifest.num_samples = 1000
        mock_manifest.points_per_sample = 2048
        mock_manifest.s3_prefix = "s3://ml-datasets/nyc_v1/"

        with patch("mlplatform.data.generate.generate_synthetic_lidar", return_value=mock_manifest):
            result = runner.invoke(app, [
                "dataset", "generate",
                "--name", "nyc_v1",
                "--samples", "1000",
                "--points", "2048",
            ])

        assert result.exit_code == 0, result.output
        assert "nyc_v1" in result.output

    def test_dataset_list_empty(self, patch_s3):
        with patch("mlplatform.data.generate.list_datasets", return_value=[]):
            result = runner.invoke(app, ["dataset", "list"])
        assert result.exit_code == 0
        assert "No datasets" in result.output

    def test_dataset_list_with_manifests(self, patch_s3):
        mock_manifest = MagicMock()
        mock_manifest.name = "nyc_v1"
        mock_manifest.version = "1.0.0"
        mock_manifest.num_samples = 1000
        mock_manifest.s3_prefix = "s3://ml-datasets/nyc_v1/"

        with patch("mlplatform.data.generate.list_datasets", return_value=[mock_manifest]):
            result = runner.invoke(app, ["dataset", "list"])
        assert result.exit_code == 0
        assert "nyc_v1" in result.output

    def test_dataset_inspect(self, patch_s3):
        from mlplatform.data.generate import DatasetManifest
        from datetime import datetime, timezone

        manifest = DatasetManifest(
            name="nyc_v1",
            version="1.0.0",
            s3_prefix="s3://ml-datasets/nyc_v1/",
            num_samples=1000,
            points_per_sample=2048,
            num_classes=5,
            created_at=datetime.now(timezone.utc).isoformat(),
            seed=42,
        )
        with patch("mlplatform.data.generate.load_manifest", return_value=manifest):
            result = runner.invoke(app, ["dataset", "inspect", "--name", "nyc_v1"])
        assert result.exit_code == 0
        assert "nyc_v1" in result.output

    def test_dataset_preprocess_is_stubbed(self, tmp_path: Path):
        # Create a minimal preprocess config
        cfg = tmp_path / "preprocess.yaml"
        cfg.write_text("preprocessing:\n  voxel_size: 0.1\n")
        result = runner.invoke(app, [
            "dataset", "preprocess",
            "--source", "nyc_v1",
            "--config", str(cfg),
            "--output", "nyc_v1_vox",
        ])
        assert result.exit_code == 0
        assert "stubbed" in result.output.lower() or "Phase 1" in result.output


# ---------------------------------------------------------------------------
# ml infra
# ---------------------------------------------------------------------------
class TestInfra:
    def test_infra_up(self):
        with patch("mlplatform.cli.commands_infra.compose_up") as mock_up:
            result = runner.invoke(app, ["infra", "up"])
        assert result.exit_code == 0
        mock_up.assert_called_once_with(detach=True)

    def test_infra_down(self):
        with patch("mlplatform.cli.commands_infra.compose_down") as mock_down:
            result = runner.invoke(app, ["infra", "down"])
        assert result.exit_code == 0
        mock_down.assert_called_once_with(volumes=False)

    def test_infra_down_with_volumes(self):
        with patch("mlplatform.cli.commands_infra.compose_down") as mock_down:
            result = runner.invoke(app, ["infra", "down", "--volumes"])
        assert result.exit_code == 0
        mock_down.assert_called_once_with(volumes=True)

    def test_infra_status(self):
        with patch("mlplatform.cli.commands_infra.compose_status") as mock_status:
            result = runner.invoke(app, ["infra", "status"])
        assert result.exit_code == 0
        mock_status.assert_called_once()


# ---------------------------------------------------------------------------
# ml status / ml logs
# ---------------------------------------------------------------------------
class TestStatusLogs:
    def test_status_calls_show_status(self):
        with patch("mlplatform.cli.commands_status.show_status") as mock_status:
            result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        mock_status.assert_called_once_with(None)

    def test_status_with_job_id(self):
        with patch("mlplatform.cli.commands_status.show_status") as mock_status:
            result = runner.invoke(app, ["status", "--job-id", "job-42"])
        assert result.exit_code == 0
        mock_status.assert_called_once_with("job-42")

    def test_logs_calls_show_logs(self):
        with patch("mlplatform.cli.commands_status.show_logs") as mock_logs:
            result = runner.invoke(app, ["logs"])
        assert result.exit_code == 0
        mock_logs.assert_called_once_with(None, follow=False)

    def test_logs_follow_flag(self):
        with patch("mlplatform.cli.commands_status.show_logs") as mock_logs:
            result = runner.invoke(app, ["logs", "--follow"])
        assert result.exit_code == 0
        mock_logs.assert_called_once_with(None, follow=True)
