"""Tests for mlplatform.core.backends — Protocol, resolve_backend, LocalBackend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mlplatform.core.backends import ExecutionBackend, JobStatus, LocalBackend, resolve_backend
from mlplatform.core.backends.base import JobState


# ---------------------------------------------------------------------------
# resolve_backend
# ---------------------------------------------------------------------------
class TestResolveBackend:
    def test_local_returns_local_backend(self, infra_config):
        backend = resolve_backend(infra_config)
        assert isinstance(backend, LocalBackend)

    def test_ssh_raises_not_implemented(self, infra_config):
        infra_config.backend = "ssh"
        infra_config.ssh_host = "192.168.1.1"
        infra_config.ssh_user = "ubuntu"
        with pytest.raises(NotImplementedError, match="Phase 2"):
            resolve_backend(infra_config)

    def test_kubernetes_raises_not_implemented(self, infra_config):
        infra_config.backend = "kubernetes"
        infra_config.k8s_cluster = "eks-ml"
        with pytest.raises(NotImplementedError, match="Phase 3"):
            resolve_backend(infra_config)

    def test_unknown_backend_raises_value_error(self, infra_config):
        infra_config.backend = "unknown"  # type: ignore[assignment]
        with pytest.raises((ValueError, NotImplementedError)):
            resolve_backend(infra_config)


# ---------------------------------------------------------------------------
# ExecutionBackend protocol
# ---------------------------------------------------------------------------
class TestExecutionBackendProtocol:
    def test_local_backend_satisfies_protocol(self):
        backend = LocalBackend()
        assert isinstance(backend, ExecutionBackend)

    def test_local_backend_has_name(self):
        assert LocalBackend.name == "local"

    def test_custom_class_satisfies_protocol(self):
        class FakeBackend:
            name = "fake"

            def submit(self, job_spec):
                return "job-id"

            def status(self, job_id):
                return JobStatus(job_id=job_id, state="RUNNING")

            def logs(self, job_id):
                yield "line"

        assert isinstance(FakeBackend(), ExecutionBackend)


# ---------------------------------------------------------------------------
# LocalBackend.submit
# ---------------------------------------------------------------------------
class TestLocalBackendSubmit:
    def test_submit_creates_job_dir_and_spec(self, job_spec, tmp_path):
        backend = LocalBackend()
        # Redirect job root to tmp_path
        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            with patch("subprocess.Popen") as mock_popen:
                mock_proc = MagicMock()
                mock_proc.pid = 12345
                mock_popen.return_value = mock_proc

                job_id = backend.submit(job_spec)

        assert job_id == job_spec.job_id
        spec_file = tmp_path / job_id / "job_spec.json"
        assert spec_file.exists()
        loaded = json.loads(spec_file.read_text())
        assert loaded["job_id"] == job_id

    def test_submit_writes_status_file(self, job_spec, tmp_path):
        backend = LocalBackend()
        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            with patch("subprocess.Popen") as mock_popen:
                mock_proc = MagicMock()
                mock_proc.pid = 99999
                mock_popen.return_value = mock_proc

                backend.submit(job_spec)

        status_file = tmp_path / job_spec.job_id / "status.json"
        assert status_file.exists()
        status_data = json.loads(status_file.read_text())
        assert status_data["state"] == "RUNNING"
        assert status_data["pid"] == 99999

    def test_submit_sets_env_vars(self, job_spec, tmp_path):
        backend = LocalBackend()
        captured_env = {}
        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            with patch("subprocess.Popen") as mock_popen:
                mock_proc = MagicMock()
                mock_proc.pid = 1234
                mock_popen.return_value = mock_proc

                def capture_env(*args, **kwargs):
                    captured_env.update(kwargs.get("env", {}))
                    return mock_proc

                mock_popen.side_effect = capture_env
                backend.submit(job_spec)

        assert "MLPLATFORM_S3_ENDPOINT_URL" in captured_env
        assert "AWS_ACCESS_KEY_ID" in captured_env
        assert "WANDB_RUN_ID" in captured_env
        assert captured_env["WANDB_RUN_ID"] == job_spec.job_id


# ---------------------------------------------------------------------------
# LocalBackend.status
# ---------------------------------------------------------------------------
class TestLocalBackendStatus:
    def _write_status(self, path: Path, state: JobState, pid: int = 0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"state": state, "pid": pid, "started_at": None}))

    def test_unknown_when_no_status_file(self, job_spec, tmp_path):
        backend = LocalBackend()
        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            status = backend.status(job_spec.job_id)
        assert status.state == "UNKNOWN"

    def test_running_for_live_pid(self, job_spec, tmp_path):
        backend = LocalBackend()
        status_path = tmp_path / job_spec.job_id / "status.json"
        self._write_status(status_path, "RUNNING", pid=os.getpid())  # use our own pid — guaranteed alive

        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            status = backend.status(job_spec.job_id)
        assert status.state == "RUNNING"

    def test_succeeded_for_dead_pid(self, job_spec, tmp_path):
        backend = LocalBackend()
        status_path = tmp_path / job_spec.job_id / "status.json"
        self._write_status(status_path, "RUNNING", pid=999999999)  # guaranteed dead

        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            status = backend.status(job_spec.job_id)
        assert status.state == "SUCCEEDED"

    def test_failed_when_exit_code_nonzero(self, job_spec, tmp_path):
        backend = LocalBackend()
        status_path = tmp_path / job_spec.job_id / "status.json"
        self._write_status(status_path, "RUNNING", pid=999999999)
        exit_code_path = tmp_path / job_spec.job_id / "exit_code"
        exit_code_path.write_text("1")

        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            status = backend.status(job_spec.job_id)
        assert status.state == "FAILED"


# ---------------------------------------------------------------------------
# LocalBackend.logs
# ---------------------------------------------------------------------------
class TestLocalBackendLogs:
    def test_yields_lines_from_log_file(self, job_spec, tmp_path):
        backend = LocalBackend()
        log_path = tmp_path / job_spec.job_id / "stdout.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("line one\nline two\nline three\n")

        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            lines = list(backend.logs(job_spec.job_id))

        assert lines == ["line one", "line two", "line three"]

    def test_no_logs_yields_placeholder(self, job_spec, tmp_path):
        backend = LocalBackend()
        with patch("mlplatform.core.backends.local.JOB_ROOT", tmp_path):
            lines = list(backend.logs(job_spec.job_id))
        assert len(lines) == 1
        assert "no logs" in lines[0]


# ---------------------------------------------------------------------------
# JobStatus
# ---------------------------------------------------------------------------
class TestJobStatus:
    def test_fields(self):
        s = JobStatus(job_id="abc", state="RUNNING")
        assert s.job_id == "abc"
        assert s.state == "RUNNING"
        assert s.started_at is None
        assert s.finished_at is None
