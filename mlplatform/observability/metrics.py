"""MetricsLogger — unified facade over W&B + Prometheus Pushgateway.

Design (see AD-012):
  * Training code logs metrics in free-form: `metrics.log({"loss": 0.42}, step=42)`.
  * Same call fans out to W&B and a Prometheus registry pushed to the gateway.
  * Always-on platform metrics (memory, samples/sec, GPU when available) are
    auto-attached by a background thread on a configurable interval.
  * Only rank 0 logs to W&B (avoid duplicate runs); all ranks push system
    metrics so per-worker resource use is visible in Grafana.

The logger is intentionally tolerant: failures in any backend are warned and
swallowed so an observability outage never kills a training run.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from contextlib import suppress
from typing import Any

import psutil
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

log = logging.getLogger(__name__)

# Prometheus metric names must match a `[a-zA-Z_:][a-zA-Z0-9_:]*` regex.
# We prefix everything with `mlplatform_` and sanitize the dict keys.
_METRIC_PREFIX = "mlplatform_"


def _sanitize(name: str) -> str:
    return _METRIC_PREFIX + "".join(c if c.isalnum() or c == "_" else "_" for c in name)


class MetricsLogger:
    """Free-form metric logging that fans out to W&B + Prometheus Pushgateway."""

    def __init__(
        self,
        run_id: str,
        rank: int,
        observability_config,  # mlplatform.core.job_spec.ObservabilityConfig
        experiment_name: str,
    ) -> None:
        self.run_id = run_id
        self.rank = rank
        self.cfg = observability_config
        self.experiment_name = experiment_name
        self.hostname = socket.gethostname()
        self._gauges: dict[str, Gauge] = {}
        self._registry = CollectorRegistry()
        self._wandb_run = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sys_thread: threading.Thread | None = None

        self._init_wandb_if_rank0()
        self._start_system_metrics_thread()

    # ──────────────────────────── factory ────────────────────────────
    @classmethod
    def from_config(
        cls,
        observability_config,
        run_id: str,
        rank: int = 0,
        experiment_name: str = "default",
    ) -> "MetricsLogger":
        return cls(run_id=run_id, rank=rank, observability_config=observability_config, experiment_name=experiment_name)

    # ──────────────────────────── public API ────────────────────────────
    def log(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log a batch of free-form metrics. Same call fans to W&B + Prometheus."""
        # W&B (rank-0 only)
        if self._wandb_run is not None:
            with suppress(Exception):
                payload: dict[str, Any] = dict(metrics)
                if step is not None:
                    self._wandb_run.log(payload, step=step)
                else:
                    self._wandb_run.log(payload)

        # Prometheus — every rank
        self._set_gauges(metrics)
        self._push()

    def close(self) -> None:
        self._stop.set()
        if self._sys_thread is not None:
            self._sys_thread.join(timeout=2.0)
        # Final push so terminal values land
        with suppress(Exception):
            self._push()
        if self._wandb_run is not None:
            with suppress(Exception):
                self._wandb_run.finish()

    # ──────────────────────────── W&B ────────────────────────────
    def _init_wandb_if_rank0(self) -> None:
        if self.rank != 0:
            return
        if self.cfg.wandb.mode == "disabled":
            return
        try:
            import wandb

            os.environ.setdefault("WANDB_MODE", self.cfg.wandb.mode)
            init_kwargs: dict[str, Any] = {
                "project": self.cfg.wandb.project,
                "id": self.run_id,
                "name": f"{self.experiment_name}-{self.run_id}",
                "config": {"experiment": self.experiment_name},
                "resume": "allow",
            }
            if self.cfg.wandb.entity:
                init_kwargs["entity"] = self.cfg.wandb.entity
            self._wandb_run = wandb.init(**init_kwargs)
        except Exception as e:
            log.warning("W&B init failed (%s) — continuing without it.", e)
            self._wandb_run = None

    # ──────────────────────────── Prometheus ────────────────────────────
    def _get_gauge(self, name: str) -> Gauge:
        key = _sanitize(name)
        gauge = self._gauges.get(key)
        if gauge is None:
            gauge = Gauge(
                key,
                f"mlplatform metric: {name}",
                labelnames=["run_id", "experiment", "rank", "host"],
                registry=self._registry,
            )
            self._gauges[key] = gauge
        return gauge

    def _set_gauges(self, metrics: dict[str, float]) -> None:
        with self._lock:
            for k, v in metrics.items():
                try:
                    self._get_gauge(k).labels(
                        run_id=self.run_id,
                        experiment=self.experiment_name,
                        rank=str(self.rank),
                        host=self.hostname,
                    ).set(float(v))
                except Exception as e:
                    log.warning("Skipping non-numeric metric %s=%r (%s)", k, v, e)

    def _push(self) -> None:
        try:
            push_to_gateway(
                gateway=self.cfg.prometheus.pushgateway_url,
                job=self.cfg.prometheus.job_name,
                registry=self._registry,
                grouping_key={"run_id": self.run_id, "rank": str(self.rank)},
            )
        except Exception as e:
            log.warning("Pushgateway push failed (%s) — continuing.", e)

    # ──────────────────────────── system metrics ────────────────────────────
    def _start_system_metrics_thread(self) -> None:
        interval = max(1, int(self.cfg.metrics_interval_seconds))

        def _loop() -> None:
            proc = psutil.Process()
            while not self._stop.wait(interval):
                sys_metrics: dict[str, float] = {
                    "process_memory_mb": proc.memory_info().rss / (1024 * 1024),
                    "process_cpu_percent": proc.cpu_percent(interval=None),
                    "system_memory_percent": psutil.virtual_memory().percent,
                }
                # GPU metrics — stubbed on Phase 1 (no nvidia-smi on M1). When
                # nvidia-smi exists we'd shell out; for now report -1 sentinel.
                if self.cfg.log_gpu_metrics:
                    sys_metrics["gpu_utilization_percent"] = -1.0
                    sys_metrics["gpu_memory_mb"] = -1.0
                self._set_gauges(sys_metrics)
                self._push()

        t = threading.Thread(target=_loop, name="metrics-system", daemon=True)
        t.start()
        self._sys_thread = t


# Suppress unused-import warning for time (kept for future timing helpers)
_ = time
