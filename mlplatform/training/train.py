"""torchrun-compatible DDP training entry.

Launched by the LocalBackend via:
    torchrun --nproc_per_node=N -m mlplatform.training.train \
        --job-spec-path <path>

Reads the JobSpec from disk (so the launcher can pass a single arg), wires
DistributedDataParallel (gloo backend on CPU for Phase 1), trains the toy
PointNet, and pushes metrics through the MetricsLogger facade.

DDP gotchas covered here so they don't bite later:
  * Use a DistributedSampler so each rank sees disjoint shards
  * Sync only rank-0 wandb logging (handled inside MetricsLogger)
  * Save checkpoints from rank 0 only, then dist.barrier()
"""

from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from mlplatform.core.job_spec import JobSpec
from mlplatform.core.storage import get_s3fs  # module-level so tests can patch
from mlplatform.data.dataset import LidarParquetDataset
from mlplatform.observability.metrics import MetricsLogger
from mlplatform.training.model import build_model


# ---------------------------------------------------------------------------
# DDP setup
# ---------------------------------------------------------------------------
def _init_ddp(backend: str) -> tuple[int, int]:
    """Return (rank, world_size). When LOCAL_RANK is unset, runs single-process."""
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, world_size


def _cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def _save_checkpoint(model: nn.Module, step: int, job_spec: JobSpec) -> None:
    """Save a checkpoint to MinIO. Rank-0 only — call dist.barrier() outside."""
    fs = get_s3fs()

    bucket_uri = job_spec.infra.checkpointing.checkpoint_uri.rstrip("/")
    path = f"{bucket_uri}/{job_spec.job_id}/step-{step:06d}.pt"
    # s3fs expects bucket/path (no s3://)
    fs_path = path.removeprefix("s3://")

    # Ensure parent "directory" exists (S3 doesn't really have dirs)
    bucket = fs_path.split("/", 1)[0]
    if not fs.exists(bucket):
        fs.mkdir(bucket)

    # Save model state_dict (unwrap DDP)
    state = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    buf = io.BytesIO()
    torch.save({"step": step, "state_dict": state}, buf)
    with fs.open(fs_path, "wb") as f:
        f.write(buf.getvalue())


# ---------------------------------------------------------------------------
# Train loop
# ---------------------------------------------------------------------------
def train(job_spec: JobSpec) -> None:
    rank, world_size = _init_ddp(job_spec.infra.distributed.backend)
    is_main = rank == 0

    if is_main:
        print(f"[train] DDP world_size={world_size} backend={job_spec.infra.distributed.backend}")

    # ── data ──
    dataset = LidarParquetDataset(job_spec.experiment.dataset.name, in_memory=True)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=job_spec.experiment.dataset.shuffle)
    loader = DataLoader(
        dataset,
        batch_size=job_spec.experiment.training.batch_size,
        sampler=sampler,
        num_workers=job_spec.experiment.dataset.prefetch_workers,
        pin_memory=False,
        drop_last=False,
    )

    # ── model + optim ──
    model = build_model(num_classes=dataset.manifest.num_classes)
    model = DDP(model) if world_size > 1 else model
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=job_spec.experiment.training.learning_rate,
        weight_decay=job_spec.experiment.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=job_spec.experiment.training.epochs * max(len(loader), 1)
    )
    loss_fn = nn.CrossEntropyLoss()

    # ── metrics ──
    metrics = MetricsLogger.from_config(
        job_spec.experiment.observability,
        run_id=job_spec.job_id,
        rank=rank,
        experiment_name=job_spec.experiment.name,
    )

    # ── loop ──
    global_step = 0
    last_log_time = time.time()
    samples_since_log = 0
    for epoch in range(job_spec.experiment.training.epochs):
        sampler.set_epoch(epoch)
        model.train()
        for points, labels in loader:
            optim.zero_grad()
            logits = model(points)
            loss = loss_fn(logits, labels)
            loss.backward()
            optim.step()
            scheduler.step()

            samples_since_log += points.size(0) * world_size
            global_step += 1

            if global_step % job_spec.experiment.training.log_interval_steps == 0:
                now = time.time()
                dt = max(now - last_log_time, 1e-6)
                sps = samples_since_log / dt
                payload = {
                    "train_loss": float(loss.detach().item()),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "samples_per_second": float(sps),
                    "epoch": float(epoch),
                }
                metrics.log(payload, step=global_step)
                if is_main:
                    print(
                        f"[train] step={global_step} epoch={epoch} "
                        f"loss={payload['train_loss']:.4f} lr={payload['learning_rate']:.5f} "
                        f"sps={payload['samples_per_second']:.1f}"
                    )
                last_log_time = now
                samples_since_log = 0

            if (
                job_spec.infra.checkpointing.enabled
                and is_main
                and global_step % job_spec.infra.checkpointing.save_interval_steps == 0
            ):
                _save_checkpoint(model, global_step, job_spec)
                if world_size > 1:
                    dist.barrier()

    # Final checkpoint on rank 0
    if is_main and job_spec.infra.checkpointing.enabled:
        _save_checkpoint(model, global_step, job_spec)
    if world_size > 1:
        dist.barrier()

    metrics.close()
    _cleanup_ddp()
    if is_main:
        print(f"[train] done. final_step={global_step}")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-spec-path", type=Path, required=True, help="Path to serialized JobSpec JSON.")
    args = parser.parse_args()

    job_spec = JobSpec.model_validate_json(args.job_spec_path.read_text())
    train(job_spec)


if __name__ == "__main__":
    main()
