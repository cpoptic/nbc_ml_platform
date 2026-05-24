"""Tests for mlplatform.data.dataset — S3-backed PyTorch Dataset."""

from __future__ import annotations

import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mlplatform.data.dataset import LidarParquetDataset


def _seed_fs(mock_s3, num_samples: int = 40, pts: int = 64, num_classes: int = 5) -> None:
    """Pre-load a MemoryS3 with manifest + one Parquet shard."""
    rng = np.random.default_rng(0)
    flat = rng.standard_normal((num_samples, pts * 3), dtype=np.float32)
    labels = rng.integers(0, num_classes, size=num_samples, dtype=np.int64)
    table = pa.table({
        "sample_id": pa.array(range(num_samples), type=pa.int64()),
        "points": pa.array(flat.tolist(), type=pa.list_(pa.float32())),
        "label": pa.array(labels.tolist(), type=pa.int64()),
    })
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    mock_s3._files["ml-datasets/nyc_v1/shard-00000.parquet"] = buf.getvalue()

    manifest = {
        "name": "nyc_v1",
        "version": "1.0.0",
        "s3_prefix": "s3://ml-datasets/nyc_v1/",
        "format": "parquet",
        "num_samples": num_samples,
        "points_per_sample": pts,
        "features": ["x", "y", "z"],
        "num_classes": num_classes,
        "created_at": "2026-05-23T00:00:00+00:00",
        "seed": 0,
    }
    mock_s3._files["ml-datasets/nyc_v1/manifest.json"] = json.dumps(manifest).encode()


@pytest.fixture()
def seeded_fs(patch_s3):
    _seed_fs(patch_s3, num_samples=40, pts=64)
    return patch_s3


class TestLidarParquetDataset:
    def test_len_matches_manifest(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        assert len(ds) == 40

    def test_getitem_returns_tensors(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        points, label = ds[0]
        assert isinstance(points, torch.Tensor)
        assert isinstance(label, torch.Tensor)

    def test_points_shape(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        points, _ = ds[0]
        assert points.shape == (64, 3)  # (pts, 3)

    def test_points_dtype_float32(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        points, _ = ds[0]
        assert points.dtype == torch.float32

    def test_label_dtype_int64(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        _, label = ds[0]
        assert label.dtype == torch.long

    def test_label_in_valid_range(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        for i in range(len(ds)):
            _, label = ds[i]
            assert 0 <= label.item() < 5

    def test_indexing_multiple_samples(self, seeded_fs):
        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        p0, l0 = ds[0]
        p1, l1 = ds[1]
        # Consecutive samples should not be identical (with very high probability)
        assert not torch.all(p0 == p1)

    def test_raises_when_no_shards(self, patch_s3):
        # Manifest exists but no parquet files
        manifest = {
            "name": "empty_ds",
            "version": "1.0.0",
            "s3_prefix": "s3://ml-datasets/empty_ds/",
            "format": "parquet",
            "num_samples": 10,
            "points_per_sample": 64,
            "features": ["x", "y", "z"],
            "num_classes": 5,
            "created_at": "2026-05-23T00:00:00+00:00",
            "seed": 0,
        }
        patch_s3._files["ml-datasets/empty_ds/manifest.json"] = json.dumps(manifest).encode()
        with pytest.raises(RuntimeError, match="No Parquet shards"):
            LidarParquetDataset("empty_ds", in_memory=True)

    def test_raises_when_dataset_not_found(self, patch_s3):
        with pytest.raises(FileNotFoundError):
            LidarParquetDataset("nonexistent", in_memory=True)

    def test_dataloader_integration(self, seeded_fs):
        """Check the dataset works inside a torch DataLoader."""
        from torch.utils.data import DataLoader

        ds = LidarParquetDataset("nyc_v1", in_memory=True)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        batch_points, batch_labels = next(iter(loader))
        assert batch_points.shape == (8, 64, 3)
        assert batch_labels.shape == (8,)
