# Session Checkpoint — NBC ML Platform Phase 1

> Last updated: 2026-05-23 | Phase 1 MVP scaffolding complete

---

## Status: Phase 1 Code Complete — Needs Install + Smoke Test

All 33 files created. Package syntax verified (`python3 -m compileall` — zero errors).
The next step is **installing the package and running `ml infra up` + the smoke test**.

---

## Completed Work

### Architecture (via /grill-with-docs grilling session)
12 Architecture Decisions recorded in the PRD at:
`~/.claude/plans/i-m-interviewing-for-an-pure-sutton.md`

Key decisions:
- **AD-003** ExecutionBackend Protocol + config profiles (local → SSH → k8s, no rewrite)
- **AD-004** Metaflow local mode + MinIO from day one (S3-compatible, pivot to real S3 is one config line)
- **AD-006/007** Three config types: `experiment.yaml` (DS-owned) / `infra.yaml` (MLOps-owned) / `preprocessing.yaml` (stub)
- **AD-010** Full Phase 1 stack in Docker Compose (MinIO + Metaflow svc + Prometheus + Pushgateway + Grafana)
- **AD-011** Prometheus Pushgateway for ephemeral job metrics (canonical pattern)
- **AD-012** Free-form MetricsLogger facade (W&B + Pushgateway, no metric schema hardwired)

### Files Created (33 total)

```
mlplatform/
├── __init__.py
├── cli/
│   ├── __init__.py
│   ├── main.py              ← Typer app: train/status/logs/dataset/infra
│   ├── commands_infra.py    ← docker compose wrapper
│   └── commands_status.py   ← Metaflow run query
├── core/
│   ├── __init__.py
│   ├── job_spec.py          ← Pydantic: ExperimentConfig, InfraConfig, JobSpec
│   ├── config.py            ← YAML load + deep-merge + env interpolation
│   └── backends/
│       ├── __init__.py
│       ├── base.py          ← ExecutionBackend Protocol (AD-003)
│       └── local.py         ← LocalBackend: submit/status/logs via subprocess
├── data/
│   ├── __init__.py
│   ├── generate.py          ← Synthetic LiDAR Parquet generator → MinIO
│   └── dataset.py           ← S3-backed PyTorch Dataset
├── flows/
│   ├── __init__.py
│   └── training_flow.py     ← Metaflow DAG: validate→prepare→train→evaluate→register
├── training/
│   ├── __init__.py
│   ├── model.py             ← TinyPointNet (per-point MLP + max-pool + classifier)
│   └── train.py             ← torchrun DDP entry + checkpoint to MinIO
└── observability/
    ├── __init__.py
    └── metrics.py           ← MetricsLogger: free-form .log() → W&B + Pushgateway

configs/
├── experiment/lidar_toy.yaml
├── infra/local.yaml
├── preprocess/lidar_voxel.yaml  (stub)
└── user_profile.example.yaml

infra/
├── docker-compose.yml       ← MinIO + Postgres + Metaflow svc + Prometheus + Pushgateway + Grafana
├── prometheus.yml
└── grafana/
    ├── provisioning/datasources/prometheus.yml
    ├── provisioning/dashboards/default.yml
    └── dashboards/training_overview.json

pyproject.toml               ← declares ml = mlplatform.cli.main:app
README.md
```

---

## Remaining Tasks

### Immediate (to verify Phase 1 is actually working)

1. **Install the package**
   ```bash
   cd ~/github_repos/cpoptic/nbc_mlops_infra
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ml --help          # should print the full command surface
   ```

2. **Boot the stack + run smoke test**
   ```bash
   ml infra up
   ml dataset generate --name nyc_v1
   ml train --experiment configs/experiment/lidar_toy.yaml --dry-run
   ml train --experiment configs/experiment/lidar_toy.yaml
   ```

3. **Verify across five surfaces**
   - W&B: loss curve appears in project `mlplatform-lidar`
   - Grafana `http://localhost:3000` → Training Overview dashboard shows metrics
   - MinIO `http://localhost:9001` → `ml-checkpoints/<job_id>/` has `.pt` files
   - Metaflow `http://localhost:8080/flows/TrainingFlow` shows the run
   - CLI: `ml status` + `ml logs` return useful output

### Known Issues / Things to Watch

- **Metaflow image version**: `netflixoss/metaflow_metadata_service:v2.4.13` — verify this tag exists on Docker Hub; if not, use `latest`.
- **torchrun on M1**: `torch.distributed.run` with `gloo` backend on CPU simulates 2 workers. If it hangs, check MASTER_PORT isn't in use: `lsof -i :29500`.
- **W&B entity**: Set `WANDB_ENTITY=<your-username>` or leave blank in `lidar_toy.yaml`. If W&B auth fails, set `WANDB_MODE=offline` to keep the run going.
- **MinIO credentials**: The `generate.py` and `dataset.py` read `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` from env. The Docker Compose stack sets these to `minioadmin/minioadmin`. When running `ml train` *outside* the compose network, export them:
  ```bash
  export AWS_ACCESS_KEY_ID=minioadmin
  export AWS_SECRET_ACCESS_KEY=minioadmin
  export MLPLATFORM_S3_ENDPOINT=http://localhost:9000
  ```
- **LocalBackend subprocess env**: `local.py` sets `METAFLOW_S3_ENDPOINT_URL` but `train.py` reads `METAFLOW_S3_ENDPOINT_URL`. Check these match when debugging checkpoint saves.

---

## Architecture Decisions Summary

| AD | Decision | Why |
|---|---|---|
| AD-001 | "ML Platform" (not MLOps pipeline/framework) | MLOps is methodology; platform is the artifact |
| AD-002 | Local first (M1), pivot to SSH (RTX 3090) → K8s (EKS) | Cost/risk control; backend abstraction prevents rewrite |
| AD-003 | ExecutionBackend Protocol + `~/.mlplatform/config.yaml` profiles | `kubectl`-context pattern; pivot is a config change |
| AD-004 | Metaflow local mode + MinIO from day one | MinIO → S3 is one endpoint URL change |
| AD-005 | Synthetic LiDAR Parquet (1000 samples × 2048 pts) | Pipeline is the learning target, not the model |
| AD-006 | CLI flags override YAML; `--experiment` + `--infra` composed at submit | Reproducible artifacts; DS never sees infra YAML |
| AD-007 | Three config types: preprocessing / experiment / infra | Preprocessing bakes dataset version; training consumes it |
| AD-008 | Cloud W&B, configurable `mode: online\|offline\|disabled` | NBCU already uses W&B; offline = one config line |
| AD-009 | `mlplatform/` package, `ml` binary (decoupled) | `ml` is generic as a package name; kubectl/kubernetes pattern |
| AD-010 | Full Phase 1 Compose stack (not just MinIO) | Validate wiring across every layer from run one |
| AD-011 | Prometheus Pushgateway (not direct scrape) | Ephemeral jobs can't be scraped reliably |
| AD-012 | Free-form `metrics.log(dict)` + config-driven dashboards | Researchers iterate fast; ops layer declares intent |

---

## Next Phase (Phase 2 — Containerization)

Once Phase 1 smoke test passes:

1. **Dockerfile** for training workload
   - Base: `nvidia/cuda:12.x-cudnn9-runtime-ubuntu22.04` (GPU target)
   - Pin all deps from `pyproject.toml`
   - Entry: `torchrun -m mlplatform.training.train`

2. **SSHBackend** (`mlplatform/core/backends/ssh.py`)
   - Connects to Ubuntu RTX 3090 desktop via paramiko/fabric
   - `submit()` → rsync code, set env, launch torchrun remotely
   - `logs()` → tail remote log file over SSH
   - `status()` → check remote PID / exit code

3. **nccl backend** for real GPU DDP
   - Change `infra.distributed.backend: nccl` in `configs/infra/gpu_desktop.yaml`
   - Add `NCCL_DEBUG=INFO` to env for debugging

4. **GPU metrics** via `nvidia-smi --query-gpu` (replaces `-1.0` stubs in MetricsLogger)

Profile to activate: `active_profile: gpu-desktop` in `~/.mlplatform/config.yaml`

---

## Current Blockers

None that block coding — all blockers are environment setup:
- Docker Desktop must be running before `ml infra up`
- `WANDB_API_KEY` must be set or `WANDB_MODE=offline`
- `pip install -e .` in a Python 3.10+ venv
