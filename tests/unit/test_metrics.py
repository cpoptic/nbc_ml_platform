"""Tests for mlplatform.observability.metrics — MetricsLogger facade."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest

from mlplatform.core.job_spec import ObservabilityConfig, PrometheusConfig, WandbConfig
from mlplatform.observability.metrics import MetricsLogger, _sanitize


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(wandb_mode: str = "disabled", push_url: str = "http://localhost:9091") -> ObservabilityConfig:
    return ObservabilityConfig(
        wandb=WandbConfig(mode=wandb_mode, project="test_project"),
        prometheus=PrometheusConfig(pushgateway_url=push_url, push_interval_seconds=60, job_name="test_job"),
        log_gpu_metrics=False,
        metrics_interval_seconds=9999,  # effectively disable background thread during tests
    )


@pytest.fixture()
def logger_disabled_wandb():
    """Logger with W&B disabled (no network calls) + pushgateway mocked."""
    cfg = _make_config(wandb_mode="disabled")
    with patch("mlplatform.observability.metrics.push_to_gateway"):
        logger = MetricsLogger(
            run_id="test-run-001",
            rank=0,
            observability_config=cfg,
            experiment_name="test_exp",
        )
        yield logger
        logger.close()


# ---------------------------------------------------------------------------
# _sanitize
# ---------------------------------------------------------------------------
class TestSanitize:
    def test_prefix_added(self):
        assert _sanitize("train_loss") == "mlplatform_train_loss"

    def test_special_chars_replaced(self):
        result = _sanitize("val/loss")
        assert "/" not in result
        assert result.startswith("mlplatform_")

    def test_hyphens_replaced(self):
        result = _sanitize("my-metric")
        assert "-" not in result

    def test_alphanumeric_and_underscore_preserved(self):
        result = _sanitize("my_metric_123")
        assert result == "mlplatform_my_metric_123"


# ---------------------------------------------------------------------------
# MetricsLogger construction
# ---------------------------------------------------------------------------
class TestMetricsLoggerConstruction:
    def test_from_config_factory(self):
        cfg = _make_config()
        with patch("mlplatform.observability.metrics.push_to_gateway"):
            logger = MetricsLogger.from_config(cfg, run_id="job-001", rank=0, experiment_name="exp")
        logger.close()
        assert logger.run_id == "job-001"
        assert logger.rank == 0

    def test_wandb_not_initialized_when_disabled(self):
        cfg = _make_config(wandb_mode="disabled")
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init") as mock_wandb:
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.close()
        mock_wandb.assert_not_called()

    def test_wandb_not_initialized_for_non_rank_0(self):
        cfg = _make_config(wandb_mode="online")
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init") as mock_wandb:
            logger = MetricsLogger(run_id="r1", rank=1, observability_config=cfg, experiment_name="e")
            logger.close()
        mock_wandb.assert_not_called()

    def test_wandb_failure_is_swallowed(self):
        """W&B init failure must not propagate — observability must not kill training."""
        cfg = _make_config(wandb_mode="online")
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init", side_effect=RuntimeError("network error")):
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.close()
        # If we reach here, the exception was swallowed — test passes.


# ---------------------------------------------------------------------------
# MetricsLogger.log
# ---------------------------------------------------------------------------
class TestMetricsLoggerLog:
    def test_pushgateway_called_on_log(self):
        cfg = _make_config(wandb_mode="disabled")
        with patch("mlplatform.observability.metrics.push_to_gateway") as mock_push:
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.log({"train_loss": 0.5, "lr": 0.001}, step=10)
            logger.close()
        assert mock_push.call_count >= 1

    def test_wandb_log_called_for_rank0(self):
        cfg = _make_config(wandb_mode="online")
        mock_run = MagicMock()
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init", return_value=mock_run):
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.log({"train_loss": 0.42}, step=5)
            logger.close()
        mock_run.log.assert_called()
        call_args = mock_run.log.call_args_list[0]
        logged = call_args[0][0]
        assert "train_loss" in logged
        assert logged["train_loss"] == pytest.approx(0.42)

    def test_wandb_log_not_called_for_non_rank0(self):
        cfg = _make_config(wandb_mode="online")
        mock_run = MagicMock()
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init", return_value=mock_run):
            logger = MetricsLogger(run_id="r1", rank=1, observability_config=cfg, experiment_name="e")
            logger.log({"train_loss": 0.42}, step=5)
            logger.close()
        mock_run.log.assert_not_called()

    def test_pushgateway_failure_is_swallowed(self):
        cfg = _make_config(wandb_mode="disabled")
        with patch("mlplatform.observability.metrics.push_to_gateway", side_effect=OSError("refused")):
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.log({"train_loss": 0.5}, step=1)
            logger.close()
        # No exception raised — test passes.

    def test_non_numeric_metric_skipped(self, logger_disabled_wandb):
        # Should not raise — non-numeric values are warned and skipped
        logger_disabled_wandb.log({"good": 1.0, "bad": "string_value"}, step=1)

    def test_multiple_metrics_logged(self, logger_disabled_wandb):
        with patch("mlplatform.observability.metrics.push_to_gateway") as mock_push:
            logger_disabled_wandb.log({
                "train_loss": 0.9,
                "val_loss": 1.1,
                "samples_per_second": 250.0,
                "epoch": 1.0,
            }, step=100)
        assert mock_push.called


# ---------------------------------------------------------------------------
# MetricsLogger.close
# ---------------------------------------------------------------------------
class TestMetricsLoggerClose:
    def test_close_calls_wandb_finish(self):
        cfg = _make_config(wandb_mode="online")
        mock_run = MagicMock()
        with patch("mlplatform.observability.metrics.push_to_gateway"), \
             patch("wandb.init", return_value=mock_run):
            logger = MetricsLogger(run_id="r1", rank=0, observability_config=cfg, experiment_name="e")
            logger.close()
        mock_run.finish.assert_called_once()

    def test_close_is_idempotent(self, logger_disabled_wandb):
        logger_disabled_wandb.close()
        logger_disabled_wandb.close()  # second close must not raise
