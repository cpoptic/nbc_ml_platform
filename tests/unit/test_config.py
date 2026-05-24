"""Tests for mlplatform.core.config — YAML loading, merging, env interpolation."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlplatform.core.config import _deep_merge, _interpolate, _load_yaml, build_job_spec
from mlplatform.core.job_spec import JobSpec


# ---------------------------------------------------------------------------
# _interpolate
# ---------------------------------------------------------------------------
class TestInterpolate:
    def test_plain_string_unchanged(self):
        assert _interpolate("hello") == "hello"

    def test_env_var_present(self, monkeypatch):
        monkeypatch.setenv("MY_VAR", "world")
        assert _interpolate("hello ${MY_VAR}") == "hello world"

    def test_env_var_with_default_missing(self, monkeypatch):
        monkeypatch.delenv("MISSING_VAR", raising=False)
        assert _interpolate("${MISSING_VAR:-fallback}") == "fallback"

    def test_env_var_with_default_present(self, monkeypatch):
        monkeypatch.setenv("PRESENT_VAR", "real")
        assert _interpolate("${PRESENT_VAR:-fallback}") == "real"

    def test_env_var_missing_no_default(self, monkeypatch):
        monkeypatch.delenv("NO_DEFAULT_VAR", raising=False)
        assert _interpolate("${NO_DEFAULT_VAR}") == ""

    def test_dict_recursive(self, monkeypatch):
        monkeypatch.setenv("MY_HOST", "localhost")
        result = _interpolate({"url": "http://${MY_HOST}:9000", "port": 9000})
        assert result == {"url": "http://localhost:9000", "port": 9000}

    def test_list_recursive(self, monkeypatch):
        monkeypatch.setenv("MY_VAL", "hello")
        result = _interpolate(["${MY_VAL}", "world"])
        assert result == ["hello", "world"]

    def test_non_string_passthrough(self):
        assert _interpolate(42) == 42
        assert _interpolate(3.14) == pytest.approx(3.14)
        assert _interpolate(True) is True
        assert _interpolate(None) is None


# ---------------------------------------------------------------------------
# _deep_merge
# ---------------------------------------------------------------------------
class TestDeepMerge:
    def test_base_wins_for_missing_keys(self):
        result = _deep_merge({"a": 1, "b": 2}, {"b": 99})
        assert result == {"a": 1, "b": 99}

    def test_nested_merge(self):
        base = {"outer": {"a": 1, "b": 2}}
        override = {"outer": {"b": 99, "c": 3}}
        result = _deep_merge(base, override)
        assert result == {"outer": {"a": 1, "b": 99, "c": 3}}

    def test_does_not_mutate_base(self):
        base = {"a": {"x": 1}}
        _deep_merge(base, {"a": {"y": 2}})
        assert base == {"a": {"x": 1}}

    def test_override_replaces_non_dict_with_dict(self):
        result = _deep_merge({"a": "string"}, {"a": {"nested": True}})
        assert result == {"a": {"nested": True}}


# ---------------------------------------------------------------------------
# _load_yaml
# ---------------------------------------------------------------------------
class TestLoadYaml:
    def test_loads_simple_yaml(self, tmp_path: Path):
        p = tmp_path / "test.yaml"
        p.write_text("key: value\nnumber: 42\n")
        result = _load_yaml(p)
        assert result == {"key": "value", "number": 42}

    def test_interpolates_env_vars(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("TEST_HOST", "minio")
        p = tmp_path / "test.yaml"
        p.write_text("endpoint: http://${TEST_HOST}:9000\n")
        result = _load_yaml(p)
        assert result["endpoint"] == "http://minio:9000"

    def test_raises_for_non_mapping(self, tmp_path: Path):
        p = tmp_path / "test.yaml"
        p.write_text("- item1\n- item2\n")
        with pytest.raises(ValueError, match="mapping"):
            _load_yaml(p)

    def test_empty_yaml_treated_as_empty_dict(self, tmp_path: Path):
        p = tmp_path / "test.yaml"
        p.write_text("")
        result = _load_yaml(p)
        assert result == {}


# ---------------------------------------------------------------------------
# build_job_spec
# ---------------------------------------------------------------------------
class TestBuildJobSpec:
    def test_builds_from_experiment_and_infra(self, experiment_yaml: Path, infra_yaml: Path):
        spec = build_job_spec(experiment_yaml, infra_yaml)
        assert isinstance(spec, JobSpec)
        assert spec.experiment.name == "yaml_experiment"
        assert spec.experiment.training.epochs == 2
        assert spec.infra.backend == "local"

    def test_infra_defaults_when_no_file(self, experiment_yaml: Path):
        """When no infra path and no user profile, should use InfraConfig defaults."""
        # Patch user config to not exist
        import mlplatform.core.config as cfg_module
        orig = cfg_module.USER_CONFIG
        cfg_module.USER_CONFIG = Path("/nonexistent/config.yaml")
        try:
            spec = build_job_spec(experiment_yaml)
            assert spec.infra.backend == "local"
        finally:
            cfg_module.USER_CONFIG = orig

    def test_cli_overrides_applied(self, experiment_yaml: Path, infra_yaml: Path):
        spec = build_job_spec(
            experiment_yaml,
            infra_yaml,
            overrides={"distributed.gpus_per_node": 4, "distributed.num_nodes": 2},
        )
        assert spec.infra.distributed.gpus_per_node == 4
        assert spec.infra.distributed.num_nodes == 2

    def test_experiment_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            build_job_spec(tmp_path / "nonexistent.yaml")

    def test_experiment_missing_required_field(self, tmp_path: Path, infra_yaml: Path):
        p = tmp_path / "bad.yaml"
        p.write_text("name: ok\n# missing dataset\n")
        with pytest.raises(ValidationError):
            build_job_spec(p, infra_yaml)

    def test_user_profile_resolution(self, experiment_yaml: Path, tmp_path: Path):
        profile_path = tmp_path / "mlplatform_config.yaml"
        profile_path.write_text(textwrap.dedent("""\
            active_profile: test
            profiles:
              test:
                backend: local
                distributed:
                  num_nodes: 1
                  gpus_per_node: 0
                  backend: gloo
        """))
        import mlplatform.core.config as cfg_module
        orig = cfg_module.USER_CONFIG
        cfg_module.USER_CONFIG = profile_path
        try:
            spec = build_job_spec(experiment_yaml)
            assert spec.infra.backend == "local"
        finally:
            cfg_module.USER_CONFIG = orig

    def test_missing_active_profile_raises(self, experiment_yaml: Path, tmp_path: Path):
        profile_path = tmp_path / "mlplatform_config.yaml"
        profile_path.write_text(textwrap.dedent("""\
            active_profile: nonexistent
            profiles:
              real: {backend: local}
        """))
        import mlplatform.core.config as cfg_module
        orig = cfg_module.USER_CONFIG
        cfg_module.USER_CONFIG = profile_path
        try:
            with pytest.raises(ValueError, match="nonexistent"):
                build_job_spec(experiment_yaml)
        finally:
            cfg_module.USER_CONFIG = orig
