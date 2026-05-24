"""Synthetic LiDAR dataset generator (Phase 1).

Generates random `xyz` point clouds, writes Parquet files to MinIO, and writes
a JSON manifest alongside. The manifest is the contract between the data
platform and the training code (AD-005). Real LiDAR + offline preprocessing
pipeline arrives in Phase 5.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from mlplatform.core.storage import get_s3fs

DATASET_BUCKET = "ml-datasets"


class DatasetManifest(BaseModel):
    name: str
    version: str = "1.0.0"
    s3_prefix: str
    format: str = "parquet"
    num_samples: int
    points_per_sample: int
    features: list[str] = Field(default_factory=lambda: ["x", "y", "z"])
    num_classes: int
    created_at: str
    seed: int


def _s3():
    return get_s3fs()


def _ensure_bucket(fs, bucket: str) -> None:
    if not fs.exists(bucket):
        fs.mkdir(bucket)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_synthetic_lidar(
    name: str,
    num_samples: int = 1000,
    points_per_sample: int = 2048,
    num_classes: int = 5,
    seed: int = 42,
    shard_size: int = 250,
) -> DatasetManifest:
    """Generate synthetic LiDAR samples in MinIO.

    Each Parquet shard contains up to `shard_size` rows; each row holds one
    sample (point cloud + label). Storing as variable-length nested lists keeps
    schema simple and matches how real LiDAR data is typically laid out.
    """
    fs = _s3()
    _ensure_bucket(fs, DATASET_BUCKET)

    s3_prefix = f"s3://{DATASET_BUCKET}/{name}/"
    rng = np.random.default_rng(seed)

    # Wipe existing shards for this dataset name (idempotent generation)
    if fs.exists(f"{DATASET_BUCKET}/{name}"):
        for path in fs.ls(f"{DATASET_BUCKET}/{name}"):
            fs.rm(path)

    num_shards = (num_samples + shard_size - 1) // shard_size
    written = 0
    for shard_idx in range(num_shards):
        n = min(shard_size, num_samples - written)
        points = rng.standard_normal((n, points_per_sample, 3), dtype=np.float32)
        labels = rng.integers(0, num_classes, size=n, dtype=np.int64)

        # Pyarrow lists-of-lists representation: each row's "points" is
        # flattened [x0,y0,z0,x1,y1,z1,...] of length points_per_sample*3.
        flat = points.reshape(n, points_per_sample * 3)
        table = pa.table(
            {
                "sample_id": pa.array(range(written, written + n), type=pa.int64()),
                "points": pa.array(flat.tolist(), type=pa.list_(pa.float32())),
                "label": pa.array(labels.tolist(), type=pa.int64()),
            }
        )

        shard_uri = f"{DATASET_BUCKET}/{name}/shard-{shard_idx:05d}.parquet"
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="snappy")
        with fs.open(shard_uri, "wb") as f:
            f.write(buf.getvalue())
        written += n

    manifest = DatasetManifest(
        name=name,
        s3_prefix=s3_prefix,
        num_samples=num_samples,
        points_per_sample=points_per_sample,
        num_classes=num_classes,
        created_at=datetime.now(timezone.utc).isoformat(),
        seed=seed,
    )
    with fs.open(f"{DATASET_BUCKET}/{name}/manifest.json", "wb") as f:
        f.write(manifest.model_dump_json(indent=2).encode("utf-8"))

    return manifest


def load_manifest(name: str) -> DatasetManifest:
    fs = _s3()
    path = f"{DATASET_BUCKET}/{name}/manifest.json"
    if not fs.exists(path):
        raise FileNotFoundError(
            f"No manifest at {path}. Try: ml dataset generate --name {name}"
        )
    with fs.open(path, "rb") as f:
        return DatasetManifest.model_validate_json(f.read())


def list_datasets() -> list[DatasetManifest]:
    fs = _s3()
    if not fs.exists(DATASET_BUCKET):
        return []
    out: list[DatasetManifest] = []
    for entry in fs.ls(DATASET_BUCKET):
        # entry looks like "ml-datasets/nyc_v1"
        name = PurePosixPath(entry).name
        manifest_path = f"{entry}/manifest.json"
        if fs.exists(manifest_path):
            with fs.open(manifest_path, "rb") as f:
                out.append(DatasetManifest.model_validate_json(f.read()))
    return sorted(out, key=lambda m: m.name)


def list_shards(name: str) -> list[str]:
    """Return s3:// URIs of Parquet shards for a dataset, in deterministic order."""
    fs = _s3()
    base = f"{DATASET_BUCKET}/{name}"
    shards = [p for p in fs.ls(base) if p.endswith(".parquet")]
    return sorted(f"s3://{p}" for p in shards)


