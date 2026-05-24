# NBC MLOps Infra — ML Platform PRD & Architecture Decision Log

> **Purpose:** Running record of design decisions, trade-offs, and rationale for the Geospatial ML Infrastructure Platform.
> A developer should be able to read this top-to-bottom to understand *what* we built, *why*, and *what we considered but rejected*.

---

## 0. Project Overview

**Repo:** `nbc_mlops_infra`
**Goal:** Build a simplified, production-inspired ML Platform for distributed geospatial/LiDAR model training, orchestration, observability, and internal inference serving.
**Context:** Learning project modeled after the MLOps/ML Infrastructure problems at NBCUniversal — replacing ad hoc single-instance hacks with a robust, centralized ML infra layer.

### What We're Building
This is an **ML Platform** (not a "pipeline" or "framework"). MLOps is the *methodology*; the *artifact* is an ML Platform. It encompasses:
- Workflow orchestration
- Distributed GPU training
- Geospatial/LiDAR data management
- Model-assisted annotation pipelines
- Internal LLM serving
- Developer ergonomics (CLI + Python SDK)

### What We're Not Building
- No-code GUIs or heavy web UI abstractions
- A general-purpose data engineering platform
- A production NBCU deployment (this is a learning/portfolio project)

---

## 1. Phased Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1 | Local execution — CLI → Metaflow → torchrun → W&B → MinIO | 🔲 Planning |
| 2 | Containerization — Dockerize training workloads | 🔲 Planning |
| 3 | Kubernetes execution — replace local with K8s jobs | 🔲 Planning |
| 4 | Reliability — retries, checkpointing, queueing | 🔲 Planning |
| 5 | Geospatial data platform — Parquet/S3, spatial partitioning | 🔲 Planning |
| 6 | Internal LLM serving — vLLM, autoscaling, model registry | 🔲 Planning |

---

## 2. Architecture Decisions

### AD-001: This is an "ML Platform Engineering" role / project

**Decision:** We call this an **ML Platform**, not an MLOps pipeline or framework.
**Rationale:** MLOps is the set of practices; the system we're building is a platform that *implements* those practices. Calling it a platform correctly scopes the ambition: orchestration + compute + data + serving + DX.
**Alternatives considered:** "MLOps framework" (imprecise — MLOps is practices, not a framework), "pipeline" (undersells the scope).

---

### AD-002: Execution Environment Strategy — Local First, Backend-Agnostic

**Decision:** Start fully local (MacBook M1, CPU-only, simulated distributed training), but architect for easy pivot to:
- **Option B:** MacBook + remote Ubuntu desktop with RTX 3090 (SSH-based submission)
- **Option C:** MacBook + AWS EC2 GPU instances (Kubernetes/Batch)

**Hardware available:**
- MacBook Pro M1 2021, 16GB RAM (CLI + orchestration)
- Ubuntu 24.04 desktop, Nvidia RTX 3090 (remote GPU target for Option B)

**Rationale:** The platform logic (CLI, job specs, Metaflow DAG) should never change when pivoting environments. Only the backend config changes. Starting local eliminates AWS cost risk and lets us validate the wiring before adding network/cloud complexity.

**Rejected:** Starting directly with cloud (Option C) — too much cost/complexity risk before the wiring is validated.

---

### AD-003: Pluggable ExecutionBackend Protocol + Config Profiles

**Decision:** Define an `ExecutionBackend` protocol with three methods:
```python
class ExecutionBackend(Protocol):
    def submit(self, job_spec: JobSpec) -> str: ...     # returns job_id
    def status(self, job_id: str) -> JobStatus: ...
    def logs(self, job_id: str) -> Iterator[str]: ...
```

Active backend is selected via a named config profile in `~/.mlplatform/config.yaml`:
```yaml
active_profile: local

profiles:
  local:
    backend: local
  gpu-desktop:
    backend: ssh
    host: 192.168.x.x
    user: yourname
  aws:
    backend: kubernetes
    cluster: eks-ml-cluster
```

**Phase 1 implements:** `LocalBackend` only.
**Phase 2/3 adds:** `SSHBackend`, `KubernetesBackend`.

**Rationale:** Defining the abstraction boundary early costs almost nothing (it's a Python Protocol and a config file) but prevents a full rewrite when pivoting to GPU or cloud. The pattern mirrors familiar tools: `kubectl` contexts, `aws` CLI profiles.

**Alternatives considered:**
- Backend switching inside Metaflow steps via decorators (`@batch`, `@kubernetes`) — cleaner for pure cloud scenarios but Metaflow has no native SSH-to-remote-machine concept, so Option B would require custom logic anyway.
- No abstraction in Phase 1, migrate later — rejected because the migration cost is higher than the upfront abstraction cost.

---

### AD-004: Metaflow in Local Mode with MinIO for Artifact Storage

**Decision:** Run Metaflow in **local mode** (no metadata service) for Phase 1, but wire artifact storage to **MinIO** (running in Docker) from day one — not `~/.metaflow/` local filesystem.

**Rationale:**
- Local mode = zero infrastructure overhead in Phase 1. Focus is on wiring, not ops.
- MinIO is S3-compatible. Pointing Metaflow at MinIO in Phase 1 means pivoting to real AWS S3 in Phase 3 is a single config line change (endpoint URL + credentials), not a data migration or code change.
- The NBCU pain point is exactly the opposite: Metaflow metadata service running on a single manually-managed EC2. We avoid that by designing the storage layer correctly from the start.

**Phase evolution:**
- Phase 1: MinIO in Docker, Metaflow local mode → MinIO
- Phase 3+: Real S3 bucket + optionally add Metaflow metadata service for multi-user run tracking

**Alternatives considered:**
- Pure local filesystem (`~/.metaflow/`) — simpler for Phase 1 but creates a migration problem later. Rejected.
- Start with full Metaflow Service (metadata server + S3) — too much infra overhead for Phase 1. Rejected.

---

### AD-006: CLI Design — Layered Config, Two Files Composed at Submit Time

**Decision:** CLI flags are for high-level intent and quick overrides. All structured config lives in YAML files. Two config files are composed at submit time:

```bash
ml train --experiment configs/lidar_experiment.yaml --infra configs/infra/local.yaml
# infra defaults to active profile in ~/.mlplatform/config.yaml if omitted
```

**Personas and ownership:**
- **Data Scientist / MLE** owns: `experiment.yaml` (dataset ref, training hyperparams, observability)
- **MLOps / Infra Engineer** owns: `infra.yaml` (distributed topology, runtime, checkpointing)

**CLI surface (Phase 1):**
```bash
ml dataset generate   --name nyc_v1 --samples 1000 --points 2048
ml dataset preprocess --source nyc_v1 --config configs/preprocess/lidar_voxel.yaml --output nyc_v1_voxel0p1
ml dataset list
ml dataset inspect    --name nyc_v1

ml train   --experiment configs/lidar_experiment.yaml [--infra configs/infra/local.yaml]
ml status  --job-id <id>
ml logs    --job-id <id>

ml infra up / down / status   # manages local Docker Compose services
```

**Rationale:** Making the separation visible at the CLI level enforces the principle "what to train ≠ how to execute." DS never needs to open an infra file. MLOps can swap infra profiles without touching experiment configs. Mirrors K8s separation of workload spec from node config.

---

### AD-007: Three Config Types — Preprocessing / Experiment / Infra

**Decision:** The platform has three distinct config types:

| Config | Owned by | Controls |
|---|---|---|
| `preprocessing.yaml` | Data Engineer / MLOps | Transformations that produce a versioned dataset artifact |
| `experiment.yaml` | Data Scientist / MLE | Dataset reference, hyperparams, observability settings |
| `infra.yaml` | MLOps Engineer | Distributed topology, runtime, checkpointing, spot/retry |

**Key insight for LiDAR systems:** `voxel_size`, `tile_size`, `num_points_per_sample`, `spatial_partitioning`, `coordinate_system` are *preprocessing parameters*, not training parameters. They live in `preprocessing.yaml` and are baked into the dataset version name (e.g., `nyc_v1_voxel0p1`). The experiment config only references the dataset by name and controls *how to load* it (split, workers, cache strategy) — not *what it contains*.

**Why this matters:** Preprocessing large LiDAR point clouds (1M+ points per scan) is expensive. Doing it offline once and versioning the result means training runs read pre-transformed data. Online voxelization in DataLoader workers would repeat this cost on every run across every worker.

**Alternatives considered:**
- `voxel_size` in `dataset:` section of experiment config (online preprocessing) — repeated cost every run, rejected for production-scale data.
- `voxel_size` as model architecture param — only valid when voxelization is a learned/differentiable layer (e.g., PointPillars), rejected for general case.

---

### AD-005: Phase 1 Training Workload — Synthetic LiDAR Parquet + PointNet-style Model

**Decision:** Use a synthetic LiDAR dataset (random `xyz` float32 arrays) saved as Parquet files in MinIO. Model is a minimal PointNet-style classifier (3D coords → class label).

**Dataset specs:**
- 1,000 samples × 2,048 points × 3 floats (x, y, z) × 4 bytes ≈ 24 MB raw, ~8 MB compressed Parquet
- Fits entirely in RAM, generates in seconds, no external download dependency
- Stored in MinIO bucket: `s3://ml-datasets/nyc_v1/`

**Dataset manifest:** JSON file at `s3://ml-datasets/nyc_v1/manifest.json`:
```json
{
  "name": "nyc_v1",
  "version": "1.0.0",
  "s3_prefix": "s3://ml-datasets/nyc_v1/",
  "format": "parquet",
  "num_samples": 1000,
  "points_per_sample": 2048,
  "features": ["x", "y", "z"],
  "num_classes": 5,
  "created_at": "2026-05-23T..."
}
```

**Rationale:** The model is throwaway — the *pipeline* is what we're learning. Synthetic data means no download dependencies while still exercising the full data path: generate → Parquet → MinIO → manifest → training loop. JSON manifest (not Parquet sidecar, not Metaflow artifact) is human-readable, framework-agnostic, and naturally extends into a proper metadata catalog in Phase 5.

**Alternatives considered:**
- Pure random tensors at runtime — no data platform story, rejected.
- Public dataset (ModelNet10) — real data but adds download dependency, rejected for Phase 1.
- Parquet sidecar manifest — less human-readable, harder to extend, rejected.
- Metaflow artifact manifest — tightly coupled to Metaflow, rejected.

---

## 3. Open Questions (To Resolve in Grilling Session)

- [x] What does the Phase 1 training workload look like? (dummy model + dataset) → AD-005
- [x] CLI command surface and argument design → AD-006, AD-007
- [x] Preprocessing pipeline scope → stubbed in Phase 1, real implementation in Phase 5
- [x] Docker Compose layout for local services → AD-010 (full Phase 1 stack)
- [x] Prometheus collection model → AD-011 (Pushgateway)
- [x] Metaflow metadata service inclusion → included in Phase 1 (per AD-010 full stack)
- [x] Configurable metrics API design → AD-012 (free-form code, config-driven dashboards)
- [x] W&B integration approach → AD-008 (cloud W&B, configurable mode via experiment config)
- [ ] Checkpoint storage format and resume strategy (deferred to Phase 4)
- [x] Project directory / module layout → AD-009

---

### AD-012: Metrics API — Free-Form Logging Code, Config-Driven Dashboards

**Decision:** Training code logs metrics in free-form (no schema declared in code). The `experiment.yaml` `observability:` section declares *intent* (which metrics to highlight, alert on, retain) — not schema. A `MetricsLogger` façade fans the same `log()` call out to W&B and the Prometheus Pushgateway. Always-on platform metrics (GPU util, samples/sec, memory) are auto-attached by the logger; training code doesn't have to think about them.

**Training code pattern:**
```python
from mlplatform.observability import MetricsLogger

metrics = MetricsLogger.from_config(cfg.observability, run_id=run_id)

for step, batch in enumerate(loader):
    loss = train_step(batch)
    metrics.log({"train_loss": loss.item(), "lr": lr}, step=step)
    if step % 100 == 0:
        metrics.log({"val_iou": eval_iou()}, step=step)
```

**Config pattern:**
```yaml
observability:
  wandb:
    mode: online
    project: lidar-training
  prometheus:
    pushgateway_url: http://pushgateway:9091
    push_interval_seconds: 10
  dashboards:
    primary_metric: val_iou
    alert_on:
      - metric: train_loss
        condition: not_decreasing_for_minutes: 30
```

**Rationale:** Researchers iterate fast on what to log; ops layer formalizes what matters. Strict schemas catch typos but slow exploration. Free-form code + config-driven dashboards is how W&B + Grafana actually compose in production.

**Alternatives considered:**
- Strict declaration of every metric in config (Option A) — too rigid for fast iteration. Rejected.
- Pure free-form with no config layer (Option B) — works but doesn't give the platform any handle on what to surface in shared dashboards. Rejected.

---

### AD-011: Prometheus Pushgateway for Ephemeral Training Metrics

**Decision:** Training jobs push metrics to **Prometheus Pushgateway**, which Prometheus then scrapes on a steady cadence. Both W&B and Prometheus receive the same data via a unified `MetricsLogger` API.

**Metrics flow:**
```
Training script
    ├─→ W&B SDK ────────────────→ wandb.ai (per-experiment dashboards)
    └─→ MetricsLogger ─→ Pushgateway ─→ Prometheus ─→ Grafana
                                          (platform-wide dashboards)
```

**Rationale:** Prometheus is pull-based; training jobs are ephemeral. Direct scraping is unreliable for short-lived processes and breaks under distributed (multi-worker) jobs. Pushgateway is the canonical pattern for this exact problem. Backend-agnostic (works for local, SSH, K8s).

**GPU metrics caveat:** DCGM exporter requires NVIDIA GPUs. On Phase 1 (MacBook M1, CPU-simulated), GPU metrics are stubbed or skipped. They light up for real on the Ubuntu RTX 3090 in Phase 2.

**Alternatives considered:**
- Direct Prometheus scrape with service discovery — requires job registration plumbing, breaks for distributed jobs. Rejected.
- OpenTelemetry collector — more flexible long-term but adds maturity risk and a less-stable Python integration than the Prometheus client. Rejected for Phase 1; revisit in Phase 5+.

---

### AD-010: Full Production-Shape Stack in Phase 1 Docker Compose

**Decision:** Phase 1 Docker Compose runs a full production-shape stack locally: MinIO + Prometheus + Grafana + Metaflow metadata service. The MVP target is an **end-to-end** training run that exercises every layer, even with trivial data and a toy model.

**Rationale:** The point of Phase 1 is to validate the *wiring*, not the workload. A toy training run that flows through all the same components a real run would touch — orchestrator, object storage, metrics pipeline, experiment tracking, dashboards — teaches more than running a "real" model with no platform around it.

**Constraint:** Metrics must not be hardwired in the training script. Each experiment can declare custom metrics via `experiment.yaml`; the platform provides a stable API the training code calls into.

---

### AD-009: Project Layout — `mlplatform/` Package, `ml` CLI Binary

**Decision:** Python package name is `mlplatform/`; CLI binary is `ml`. They are decoupled via `pyproject.toml`'s `[project.scripts]` entry.

**Directory layout (Phase 1):**
```
nbc_mlops_infra/
├── mlplatform/                     # Installable Python package
│   ├── cli/main.py                 # Typer entry — ml train | status | logs | infra | dataset
│   ├── core/
│   │   ├── job_spec.py             # JobSpec dataclass (typed config model)
│   │   ├── config.py               # Loads + merges experiment + infra YAMLs
│   │   └── backends/
│   │       ├── base.py             # ExecutionBackend Protocol
│   │       ├── local.py            # Phase 1
│   │       ├── ssh.py              # Phase 2
│   │       └── kubernetes.py       # Phase 3
│   ├── flows/training_flow.py      # Metaflow DAG
│   ├── training/
│   │   ├── train.py                # torchrun DDP entry
│   │   └── model.py                # Toy PointNet-style model
│   └── data/
│       ├── dataset.py              # Manifest loader + PyTorch Dataset
│       └── generate.py             # Synthetic LiDAR Parquet generator
├── configs/
│   ├── experiment/lidar_toy.yaml
│   ├── infra/local.yaml
│   └── preprocess/lidar_voxel.yaml (stubbed Phase 1)
├── infra/docker-compose.yml        # MinIO (+ future Prometheus, Grafana)
├── pyproject.toml
└── README.md
```

**Rationale:**
- `ml` is too generic for a Python package — collides with libraries, hurts greppability, almost certainly taken on PyPI.
- `mlplatform` is descriptive, distinct, future-proof for publishing.
- Binary names and package names are conventionally decoupled in real tools (`kubectl`/`kubernetes`, `aws`/`boto3`, `gh`/`pygithub`).
- Users type `ml` 100x a day; developers write `from mlplatform.X import Y` in code — each gets the right ergonomics.

**Alternatives considered:**
- Flat `ml/` package — short but high collision risk and poor greppability. Rejected.
- `nbc_mlops/` — ties the package to a specific company; bad for a portable learning project. Rejected.

---

### AD-008: W&B Integration — Cloud Mode, Configurable via Experiment Config

**Decision:** Use cloud W&B (wandb.ai) with a personal API key. Mode is configurable in the `observability:` section of `experiment.yaml` so switching to `offline` for air-gapped environments requires no code change.

```yaml
observability:
  wandb:
    mode: online          # online | offline | disabled
    project: lidar-training
    entity: <wandb-username>
  log_gpu_metrics: true
  metrics_interval_seconds: 30
```

**Rationale:** NBCU already uses cloud W&B. Free tier covers personal project needs. Air-gapped/offline mode is a one-line config change — important because NBCU runs isolated off-corporate-network machines.

---

## 4. Technical Stack (Confirmed)

| Layer | Tool | Notes |
|---|---|---|
| CLI | Python + Typer | Commands: `train`, `status`, `logs`, `infra`, `dataset` |
| Orchestration | Metaflow | Service mode w/ local Postgres backend, Phase 1 |
| Distributed training | PyTorch DDP + torchrun | CPU-simulated Phase 1, real GPU Phase 2+ |
| Artifact storage | MinIO (Docker) → S3 | S3-compatible from day one |
| Experiment tracking | Weights & Biases (cloud) | Configurable to offline mode |
| Metrics collection | Prometheus + Pushgateway | Push pattern for ephemeral jobs |
| Dashboards | Grafana | Provisioned datasources + dashboards in code |
| Containerization | Docker | Phase 2 |
| Cluster orchestration | Kubernetes (kind/minikube → EKS) | Phase 3 |

---

## 5. Phase 1 Implementation Plan

**Goal:** End-to-end MVP — `ml train` runs a toy distributed PyTorch DDP job, writes a checkpoint to MinIO, logs to W&B and Grafana, all orchestrated by Metaflow.

**Verification target:** A single command produces visible output in all five places:
1. CLI streams logs to stdout
2. Metaflow service shows the run in its metadata
3. MinIO has a checkpoint and Metaflow artifacts
4. W&B run page shows loss curve
5. Grafana dashboard shows `train_loss` and `samples_per_second`

### Build Order (each step ends in a runnable state)

| # | Step | Verify |
|---|---|---|
| 1 | Scaffold `pyproject.toml`, `mlplatform/` package skeleton, `ml` CLI entry point | `ml --help` prints |
| 2 | `infra/docker-compose.yml` with MinIO + Postgres + Metaflow svc + Prometheus + Pushgateway + Grafana, provisioned Grafana datasources & one dashboard JSON | `ml infra up` brings everything healthy; all UIs reachable on localhost |
| 3 | `mlplatform/core/config.py` — load + merge `experiment.yaml` and `infra.yaml` into a typed `JobSpec` (pydantic) | `ml train --experiment ... --dry-run` prints resolved JobSpec |
| 4 | `mlplatform/core/backends/base.py` Protocol + `local.py` implementation (just runs a subprocess) | Backend selection works from `~/.mlplatform/config.yaml` profile |
| 5 | `mlplatform/data/generate.py` — synthetic LiDAR Parquet generator + JSON manifest writer to MinIO | `ml dataset generate --name nyc_v1` creates manifest + parquet in MinIO |
| 6 | `mlplatform/data/dataset.py` — Manifest loader + PyTorch Dataset reading Parquet from MinIO via s3fs | Unit test reads a sample batch |
| 7 | `mlplatform/training/model.py` — minimal PointNet-style classifier | Forward pass on a random batch returns logits |
| 8 | `mlplatform/observability/metrics.py` — `MetricsLogger` façade (W&B + Pushgateway), auto-attached system metrics | Standalone script logs to both backends |
| 9 | `mlplatform/training/train.py` — torchrun DDP entry: loads dataset, trains N steps, checkpoints to MinIO, logs via MetricsLogger | `torchrun --nproc_per_node=2 train.py` runs CPU-DDP locally |
| 10 | `mlplatform/flows/training_flow.py` — Metaflow DAG: validate → prepare → train (invokes backend) → evaluate → register | `python training_flow.py run` works against Metaflow service |
| 11 | Wire `ml train` to compose configs → JobSpec → LocalBackend → run Metaflow flow → stream logs | `ml train --experiment configs/experiment/lidar_toy.yaml` runs end-to-end |
| 12 | `ml status` and `ml logs` query the Metaflow metadata service | Both commands return useful output for the most recent run |

### Critical Files to Create

- `pyproject.toml` — declares `[project.scripts] ml = "mlplatform.cli.main:app"`
- `mlplatform/cli/main.py` — Typer app with `train`, `status`, `logs`, `infra`, `dataset` subcommands
- `mlplatform/core/job_spec.py` — pydantic models for `ExperimentConfig`, `InfraConfig`, `JobSpec`
- `mlplatform/core/config.py` — YAML loader, deep-merge, env var interpolation
- `mlplatform/core/backends/{base.py, local.py}` — Protocol + LocalBackend
- `mlplatform/flows/training_flow.py` — Metaflow `FlowSpec` with 5 steps
- `mlplatform/training/{train.py, model.py}` — DDP training + toy model
- `mlplatform/data/{generate.py, dataset.py}` — synthetic Parquet + S3-backed PyTorch Dataset
- `mlplatform/observability/metrics.py` — `MetricsLogger` façade
- `infra/docker-compose.yml` + `infra/prometheus.yml` + `infra/grafana/{datasources,dashboards}/*`
- `configs/experiment/lidar_toy.yaml`
- `configs/infra/local.yaml`
- `configs/preprocess/lidar_voxel.yaml` (stub — schema only)
- `~/.mlplatform/config.yaml` template

### Verification (end-to-end smoke test)

```bash
# 1. Spin up the platform
ml infra up
ml infra status                 # all services healthy

# 2. Generate a synthetic dataset
ml dataset generate --name nyc_v1 --samples 1000 --points 2048
ml dataset list                 # nyc_v1 appears with manifest summary

# 3. Run training end-to-end
ml train --experiment configs/experiment/lidar_toy.yaml
# - streams torchrun logs to stdout
# - Metaflow run id printed at the end

# 4. Verify outputs across the stack
#    - W&B:        wandb.ai project shows new run with train_loss curve
#    - Grafana:    http://localhost:3000 → "Training Overview" dashboard shows
#                  train_loss and samples_per_second timeseries
#    - MinIO:      http://localhost:9001 → ml-checkpoints/<run_id>/ contains *.pt
#    - Metaflow:   http://localhost:8080/flows shows the flow + step lineage

ml status                       # most recent run shows SUCCEEDED
ml logs --run-id <id>           # full log replay
```

### Out of Scope for Phase 1 (deferred)

- Real GPU execution (Phase 2 SSHBackend → Ubuntu RTX 3090)
- Dockerized training image (Phase 2)
- Kubernetes execution (Phase 3)
- Retries, checkpoint resume, queueing (Phase 4)
- Real LiDAR data + offline preprocessing pipeline (Phase 5)
- vLLM internal serving (Phase 6)
