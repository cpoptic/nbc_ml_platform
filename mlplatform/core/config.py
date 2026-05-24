"""Config loader: YAML → typed models, with deep-merge + env-var interpolation.

Resolution order for the *infra* config:

    1. --infra <path>                       (explicit CLI flag wins)
    2. profile from ~/.mlplatform/config.yaml  (named profile, like kubectl context)
    3. built-in defaults                    (InfraConfig() — i.e. backend=local)

The experiment config is always explicit (--experiment is required).

After loading, CLI flag overrides (e.g. --gpus, --nodes) are applied as
dot-path overrides. This keeps the CLI ergonomic while preserving the
config-file-as-reproducible-artifact principle (AD-006).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from mlplatform.core.job_spec import ExperimentConfig, InfraConfig, JobSpec

USER_CONFIG = Path.home() / ".mlplatform" / "config.yaml"

_ENV_VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


# ---------------------------------------------------------------------------
# YAML loading + env interpolation
# ---------------------------------------------------------------------------
def _interpolate(value: Any) -> Any:
    """Recursively replace ${VAR} and ${VAR:-default} in string values."""
    if isinstance(value, str):

        def _sub(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            return os.environ.get(name, default if default is not None else "")

        return _ENV_VAR_RE.sub(_sub, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a YAML mapping at the top level, got {type(data).__name__}")
    return _interpolate(data)


# ---------------------------------------------------------------------------
# Deep merge + dot-path overrides
# ---------------------------------------------------------------------------
def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_dot_overrides(cfg: dict, overrides: dict[str, Any]) -> dict:
    out = dict(cfg)
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        cursor = out
        for p in parts[:-1]:
            cursor = cursor.setdefault(p, {})
        cursor[parts[-1]] = value
    return out


# ---------------------------------------------------------------------------
# Infra profile resolution
# ---------------------------------------------------------------------------
def _resolve_infra_config(infra_path: Path | None) -> dict[str, Any]:
    if infra_path is not None:
        return _load_yaml(infra_path)

    if USER_CONFIG.exists():
        user_cfg = _load_yaml(USER_CONFIG)
        active = user_cfg.get("active_profile", "local")
        profiles = user_cfg.get("profiles", {})
        if active not in profiles:
            raise ValueError(
                f"Active profile '{active}' not found in {USER_CONFIG}. "
                f"Available: {list(profiles.keys())}"
            )
        return profiles[active]

    return {}  # built-in defaults via InfraConfig()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_job_spec(
    experiment_path: Path,
    infra_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> JobSpec:
    """Compose experiment + infra YAMLs (+ CLI overrides) into a typed JobSpec."""
    experiment_dict = _load_yaml(Path(experiment_path))
    infra_dict = _resolve_infra_config(Path(infra_path) if infra_path else None)

    if overrides:
        # Overrides may target either experiment.* or infra.* — split them.
        infra_overrides = {k: v for k, v in overrides.items() if not k.startswith("experiment.")}
        exp_overrides = {
            k.removeprefix("experiment."): v for k, v in overrides.items() if k.startswith("experiment.")
        }
        infra_dict = _apply_dot_overrides(infra_dict, infra_overrides)
        experiment_dict = _apply_dot_overrides(experiment_dict, exp_overrides)

    experiment = ExperimentConfig.model_validate(experiment_dict)
    infra = InfraConfig.model_validate(infra_dict)
    return JobSpec(experiment=experiment, infra=infra)
