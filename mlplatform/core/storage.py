"""Shared S3/MinIO client factory.

Single source of truth for how s3fs is configured.
Reads from env vars so the same code works against:
  - MinIO (Phase 1 local):  MLPLATFORM_S3_ENDPOINT_URL=http://localhost:9000
  - AWS S3 (Phase 3+):      unset or MLPLATFORM_S3_ENDPOINT_URL=https://s3.amazonaws.com

Credentials fall back to standard AWS env vars (AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY), which LocalBackend sets before launching subprocesses.
"""

from __future__ import annotations

import os

import s3fs

_DEFAULT_ENDPOINT = "http://localhost:9000"
_DEFAULT_KEY = "minioadmin"
_DEFAULT_SECRET = "minioadmin"


def get_s3fs() -> s3fs.S3FileSystem:
    endpoint = os.environ.get("MLPLATFORM_S3_ENDPOINT_URL", _DEFAULT_ENDPOINT)
    key = os.environ.get("AWS_ACCESS_KEY_ID", _DEFAULT_KEY)
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY", _DEFAULT_SECRET)
    return s3fs.S3FileSystem(
        key=key,
        secret=secret,
        client_kwargs={"endpoint_url": endpoint},
        skip_instance_cache=False,
    )
