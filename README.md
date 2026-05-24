# NBC MLOps Infra — ML Platform (Phase 1)

> Production-shape ML Platform for distributed geospatial/LiDAR model training,
> orchestration, observability, and (later) internal LLM serving.
> Modeled after the MLOps/ML Infrastructure problems at NBCUniversal.

For *why* the architecture looks the way it does, read
`/Users/chrispoptic/.claude/plans/i-m-interviewing-for-an-pure-sutton.md` — the
running PRD + architecture decision log (AD-001 through AD-012).

---

## What Phase 1 gives you

A single command — `ml train` — that runs a toy distributed PyTorch DDP job
end-to-end:

```
CLI (ml train)
    └→ Compose experiment + infra YAMLs → typed JobSpec
        └→ LocalBackend.submit()
            └→ Metaflow DAG (validate → prepare → train → evaluate → register)
                └→ torchrun --nproc_per_node=2 -m mlplatform.training.train
                    ├→ DistributedSampler + DDP over LidarParquetDataset (S3/MinIO)
                    ├→ Checkpoints  → MinIO (s3://ml-checkpoints/)
                    └→ MetricsLogger
                          ├→ W&B   (per-experiment dashboards)
                          └→ Prometheus Pushgateway → Prometheus → Grafana
                              (platform-wide dashboards)
```

You should see the run light up in **five places**:

| Surface       | URL                          |
|---------------|------------------------------|
| W&B           | `https://wandb.ai/<entity>/mlplatform-lidar` |
| Grafana       | `http://localhost:3000` → *Training Overview* |
| MinIO console | `http://localhost:9001` → `ml-checkpoints/<job_id>/` |
| Metaflow svc  | `http://localhost:8080/flows/TrainingFlow` |
| CLI           | `ml status` + `ml logs` |

---

## Prerequisites

- **Docker Desktop** (for the Compose stack)
- **Python 3.10+** with a venv tool (`uv`, `pyenv`, or `python -m venv`)
- A **W&B account** (free) and `WANDB_API_KEY` set — or set `WANDB_MODE=offline`

---

## One-time setup

```bash
# 1. Clone + enter the repo
cd ~/github_repos/cpoptic/nbc_mlops_infra

# 2. Create a venv and install the package + dev deps
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. (Optional) Create your user profile (active backend, S3 creds, etc.)
mkdir -p ~/.mlplatform
cp configs/user_profile.example.yaml ~/.mlplatform/config.yaml

# 4. Log in to W&B (or set WANDB_MODE=offline in your shell)
wandb login
export WANDB_ENTITY=<your-wandb-username>

# 5. Verify the CLI installed
ml --help
```

---

## Boot the local platform stack

```bash
ml infra up
ml infra status        # all services healthy
```

This brings up MinIO, Postgres, the Metaflow metadata service, Prometheus,
Pushgateway, and Grafana (with the *Training Overview* dashboard pre-provisioned).

---

## End-to-end smoke test

```bash
# 1. Generate a synthetic LiDAR dataset → MinIO
ml dataset generate --name nyc_v1 --samples 1000 --points 2048
ml dataset list           # nyc_v1 appears

# 2. Dry-run to inspect the resolved JobSpec
ml train --experiment configs/experiment/lidar_toy.yaml --dry-run

# 3. Run training end-to-end
ml train --experiment configs/experiment/lidar_toy.yaml
#   → prints job_id, then streams torchrun logs

# 4. Inspect the run from the CLI
ml status                  # most recent run
ml logs --follow           # stream stdout

# 5. Verify in the UIs
open http://localhost:3000               # Grafana → Training Overview
open http://localhost:9001               # MinIO   → ml-checkpoints/<job_id>
open http://localhost:8080/flows         # Metaflow metadata service
# W&B: visit wandb.ai → mlplatform-lidar project
```

---

## Repo layout

```
nbc_mlops_infra/
├── mlplatform/                 # Installable Python package (binary: `ml`)
│   ├── cli/                    # Typer CLI
│   ├── core/
│   │   ├── job_spec.py         # ExperimentConfig / InfraConfig / JobSpec
│   │   ├── config.py           # YAML loader, env interpolation, deep-merge
│   │   └── backends/           # ExecutionBackend Protocol + LocalBackend
│   ├── data/                   # Synthetic LiDAR generator + S3-backed Dataset
│   ├── flows/                  # Metaflow DAG (TrainingFlow)
│   ├── training/               # torchrun DDP entry + toy PointNet
│   └── observability/          # MetricsLogger (W&B + Pushgateway façade)
├── configs/
│   ├── experiment/lidar_toy.yaml
│   ├── infra/local.yaml
│   ├── preprocess/lidar_voxel.yaml  (stub — Phase 5)
│   └── user_profile.example.yaml
├── infra/
│   ├── docker-compose.yml      # MinIO + Postgres + Metaflow svc + Prometheus + Pushgateway + Grafana
│   ├── prometheus.yml
│   └── grafana/
│       ├── provisioning/       # Datasource + dashboards provider
│       └── dashboards/         # Training Overview dashboard JSON
└── pyproject.toml              # Declares `ml = mlplatform.cli.main:app`
```

---

## CLI surface

```bash
ml --help

# datasets
ml dataset generate   --name nyc_v1 --samples 1000 --points 2048
ml dataset list
ml dataset inspect    --name nyc_v1
ml dataset preprocess --source nyc_v1 --config configs/preprocess/lidar_voxel.yaml --output nyc_v1_vox0p1
                       # Phase 1: stubbed. Real impl in Phase 5.

# training
ml train --experiment configs/experiment/lidar_toy.yaml [--infra configs/infra/local.yaml] [--gpus N] [--nodes N] [--dry-run]
ml status  [--job-id ID]
ml logs    [--job-id ID] [--follow]

# infra
ml infra up    [--detach/--no-detach]
ml infra down  [--volumes]      # -v destroys MinIO/Postgres data
ml infra status
```

CLI flags override YAML values via dot-paths (e.g. `--gpus 2` → `distributed.gpus_per_node=2`).

---

## What's intentionally out of scope for Phase 1

- Real GPU execution — Phase 2 adds `SSHBackend` (RTX 3090 desktop)
- Dockerized training image — Phase 2
- Kubernetes execution — Phase 3 (kind/minikube → EKS)
- Retries, resume from checkpoint, queueing — Phase 4
- Real LiDAR data + offline preprocessing pipeline — Phase 5
- vLLM internal serving — Phase 6

The architecture (typed `JobSpec`, `ExecutionBackend` Protocol, three-config split)
is designed so each later phase swaps **one component** without rewriting the
platform — see the PRD for trade-off discussion.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ml: command not found` | `pip install -e .` in your active venv; reactivate the venv. |
| `Could not reach Metaflow metadata service` | `ml infra up` and wait ~30s for Postgres + migration to finish. |
| W&B login prompts on every run | `wandb login` once, or `export WANDB_MODE=offline` in your shell. |
| Pushgateway connection refused | `docker compose -f infra/docker-compose.yml ps pushgateway` — restart if down. |
| Dataset not found | `ml dataset list` to see what exists; run `ml dataset generate` first. |
