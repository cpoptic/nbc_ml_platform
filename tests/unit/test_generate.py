"""Tests for mlplatform.data.generate — synthetic LiDAR Parquet generator."""

from __future__ import annotations

import io
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from mlplatform.data.generate import (
    DatasetManifest,
    generate_synthetic_lidar,
    list_datasets,
    list_shards,
    load_manifest,
)


class TestGenerateSyntheticLidar:
    def test_returns_manifest(self, patch_s3):
        manifest = generate_synthetic_lidar("nyc_v1", num_samples=10, points_per_sample=32)
        assert isinstance(manifest, DatasetManifest)
        assert manifest.name == "nyc_v1"
        assert manifest.num_samples == 10
        assert manifest.points_per_sample == 32

    def test_manifest_written_to_s3(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=10, points_per_sample=32)
        assert patch_s3.exists("ml-datasets/nyc_v1/manifest.json")

    def test_parquet_shards_written(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=50, points_per_sample=16, shard_size=25)
        shards = [k for k in patch_s3._files if k.endswith(".parquet")]
        assert len(shards) == 2  # ceil(50/25) = 2 shards

    def test_parquet_schema(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=20, points_per_sample=16)
        parquet_paths = [k for k in patch_s3._files if k.endswith(".parquet")]
        raw = patch_s3._files[parquet_paths[0]]
        table = pq.read_table(io.BytesIO(raw))
        assert "sample_id" in table.column_names
        assert "points" in table.column_names
        assert "label" in table.column_names

    def test_points_shape(self, patch_s3):
        pts = 32
        generate_synthetic_lidar("nyc_v1", num_samples=10, points_per_sample=pts)
        parquet_paths = [k for k in patch_s3._files if k.endswith(".parquet")]
        raw = patch_s3._files[parquet_paths[0]]
        table = pq.read_table(io.BytesIO(raw))
        flat = np.array(table.column("points").to_pylist(), dtype=np.float32)
        assert flat.shape[1] == pts * 3  # flat layout: pts × 3 coords

    def test_labels_in_range(self, patch_s3):
        num_classes = 5
        generate_synthetic_lidar("nyc_v1", num_samples=20, points_per_sample=16, num_classes=num_classes)
        parquet_paths = [k for k in patch_s3._files if k.endswith(".parquet")]
        raw = patch_s3._files[parquet_paths[0]]
        table = pq.read_table(io.BytesIO(raw))
        labels = np.array(table.column("label").to_pylist())
        assert np.all(labels >= 0)
        assert np.all(labels < num_classes)

    def test_reproducibility(self, patch_s3):
        generate_synthetic_lidar("a", num_samples=10, points_per_sample=16, seed=42)
        files_a = {k: v for k, v in patch_s3._files.items()}

        # Re-generate with same seed — should overwrite with identical content
        generate_synthetic_lidar("a", num_samples=10, points_per_sample=16, seed=42)
        for k in files_a:
            if k.endswith(".parquet"):
                assert patch_s3._files[k] == files_a[k]

    def test_different_seeds_produce_different_data(self, patch_s3):
        generate_synthetic_lidar("ds1", num_samples=10, points_per_sample=16, seed=1)
        parquet_paths_1 = sorted(k for k in patch_s3._files if "ds1" in k and k.endswith(".parquet"))

        generate_synthetic_lidar("ds2", num_samples=10, points_per_sample=16, seed=2)
        parquet_paths_2 = sorted(k for k in patch_s3._files if "ds2" in k and k.endswith(".parquet"))

        assert patch_s3._files[parquet_paths_1[0]] != patch_s3._files[parquet_paths_2[0]]

    def test_s3_prefix_in_manifest(self, patch_s3):
        manifest = generate_synthetic_lidar("nyc_v1", num_samples=5, points_per_sample=8)
        assert manifest.s3_prefix == "s3://ml-datasets/nyc_v1/"

    def test_features_list(self, patch_s3):
        manifest = generate_synthetic_lidar("nyc_v1", num_samples=5, points_per_sample=8)
        assert manifest.features == ["x", "y", "z"]


class TestLoadManifest:
    def test_loads_existing_manifest(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=10, points_per_sample=16)
        manifest = load_manifest("nyc_v1")
        assert manifest.name == "nyc_v1"
        assert manifest.num_samples == 10

    def test_raises_file_not_found(self, patch_s3):
        with pytest.raises(FileNotFoundError, match="nyc_missing"):
            load_manifest("nyc_missing")


class TestListDatasets:
    def test_empty_when_no_datasets(self, patch_s3):
        # bucket exists but is empty
        assert list_datasets() == []

    def test_returns_all_manifests(self, patch_s3):
        generate_synthetic_lidar("ds_a", num_samples=5, points_per_sample=8)
        generate_synthetic_lidar("ds_b", num_samples=5, points_per_sample=8)
        datasets = list_datasets()
        names = [d.name for d in datasets]
        assert "ds_a" in names
        assert "ds_b" in names

    def test_sorted_by_name(self, patch_s3):
        generate_synthetic_lidar("z_ds", num_samples=5, points_per_sample=8)
        generate_synthetic_lidar("a_ds", num_samples=5, points_per_sample=8)
        datasets = list_datasets()
        names = [d.name for d in datasets]
        assert names == sorted(names)


class TestListShards:
    def test_returns_s3_uris(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=30, points_per_sample=8, shard_size=15)
        shards = list_shards("nyc_v1")
        assert len(shards) == 2
        assert all(s.startswith("s3://") for s in shards)
        assert all(s.endswith(".parquet") for s in shards)

    def test_shards_sorted(self, patch_s3):
        generate_synthetic_lidar("nyc_v1", num_samples=50, points_per_sample=8, shard_size=10)
        shards = list_shards("nyc_v1")
        assert shards == sorted(shards)
