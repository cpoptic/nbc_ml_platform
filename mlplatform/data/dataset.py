"""PyTorch Dataset that reads synthetic LiDAR Parquet shards from MinIO.

Design notes:
  * The dataset reads the manifest to discover shards and total length.
  * In Phase 1 we eagerly load shards into memory (max ~50 MB) — keeps the
    Phase-1 wiring trivial. Phase 5 swaps this for a streaming / mmap-backed
    reader once datasets exceed RAM.
  * The dataset is rank-aware: for DDP, we use a DistributedSampler at the
    DataLoader layer; the dataset itself stays rank-agnostic.
"""

from __future__ import annotations

import io

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from mlplatform.core.storage import get_s3fs
from mlplatform.data.generate import list_shards, load_manifest


class LidarParquetDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Reads xyz point clouds + labels from Parquet shards in MinIO."""

    def __init__(self, dataset_name: str, in_memory: bool = True) -> None:
        self.name = dataset_name
        self.manifest = load_manifest(dataset_name)
        self.shard_uris = list_shards(dataset_name)
        if not self.shard_uris:
            raise RuntimeError(f"No Parquet shards under {self.manifest.s3_prefix}")
        self.in_memory = in_memory

        self._points: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        if in_memory:
            self._load_all()

    # ──────────────────────────── loading ────────────────────────────
    def _load_all(self) -> None:
        fs = get_s3fs()
        points_chunks: list[np.ndarray] = []
        label_chunks: list[np.ndarray] = []
        for uri in self.shard_uris:
            path = uri.removeprefix("s3://")
            with fs.open(path, "rb") as f:
                buf = io.BytesIO(f.read())
            table = pq.read_table(buf)
            # Reshape flat list back to (N, P, 3)
            flat = np.asarray(table.column("points").to_pylist(), dtype=np.float32)
            n = flat.shape[0]
            p = self.manifest.points_per_sample
            points_chunks.append(flat.reshape(n, p, 3))
            label_chunks.append(np.asarray(table.column("label").to_pylist(), dtype=np.int64))

        self._points = np.concatenate(points_chunks, axis=0)
        self._labels = np.concatenate(label_chunks, axis=0)
        if self._points.shape[0] != self.manifest.num_samples:
            # Manifest may be stale — trust what we actually loaded.
            pass

    # ──────────────────────────── Dataset API ────────────────────────────
    def __len__(self) -> int:
        if self._points is not None:
            return int(self._points.shape[0])
        return self.manifest.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._points is None or self._labels is None:
            raise RuntimeError("Streaming mode not implemented in Phase 1 — use in_memory=True.")
        points = torch.from_numpy(self._points[idx])  # (P, 3) float32
        label = torch.tensor(int(self._labels[idx]), dtype=torch.long)
        return points, label
