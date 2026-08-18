"""
Shared S3 upload/download helper.

Uploads and downloads are OPTIONAL and controlled by an environment
variable, so every script still works fine for local-only runs (e.g. on
your Windows desktop) with zero AWS setup. They only activate when
S3_BUCKET is set.

Local usage (no AWS needed, S3 calls are skipped):
    python src/generate_gl_data.py

With S3 uploads enabled (e.g. inside the Docker container on AWS):
    export S3_BUCKET=your-bucket-name      # Linux/Mac
    set S3_BUCKET=your-bucket-name         # Windows cmd
    python src/generate_gl_data.py

Optional: set S3_PREFIX to namespace uploads within the bucket, e.g.
"credit-risk-project/" (trailing slash). Defaults to no prefix.

AWS credentials are picked up automatically by boto3 from (in order):
env vars, ~/.aws/credentials, or an ECS/EC2 instance role — nothing to
hardcode here.
"""

import os
from pathlib import Path

S3_BUCKET = os.environ.get("S3_BUCKET")  # None means "uploads disabled"
S3_PREFIX = os.environ.get("S3_PREFIX", "")


def _get_s3_client():
    """
    Shared client factory with explicit timeouts and a low retry count.
    Without this, boto3's defaults can leave a call hanging for a long
    time against a slow, unreachable, or misconfigured S3 endpoint —
    a real risk for dashboard.py, which calls download_file() on every
    page load. A few seconds of "S3 unavailable" beats an indefinitely
    frozen dashboard.
    """
    import boto3
    from botocore.config import Config
    config = Config(connect_timeout=5, read_timeout=5, retries={"max_attempts": 2})
    return boto3.client("s3", config=config)


def upload_file(local_path, s3_key: str | None = None):
    """
    Upload a local file to S3, if S3_BUCKET is configured.

    local_path: path to the file on disk (str or Path)
    s3_key: destination key in the bucket. Defaults to the file's own name,
            placed under S3_PREFIX.

    Silently does nothing if S3_BUCKET isn't set, so scripts stay usable
    with no AWS setup at all. Upload failures are caught and logged as a
    warning rather than crashing the pipeline — losing a results file is
    inconvenient, but never worth failing a run that already succeeded
    locally.
    """
    if not S3_BUCKET:
        return  # uploads disabled — local-only run

    local_path = Path(local_path)
    if not local_path.exists():
        print(f"[s3_utils] Skipping upload — file not found: {local_path}")
        return

    if s3_key is None:
        s3_key = f"{S3_PREFIX}{local_path.name}"

    try:
        s3 = _get_s3_client()
        s3.upload_file(str(local_path), S3_BUCKET, s3_key)
        print(f"[s3_utils] Uploaded {local_path} -> s3://{S3_BUCKET}/{s3_key}")
    except Exception as e:
        print(f"[s3_utils] WARNING: upload failed for {local_path}: {e}")


def upload_dir(local_dir, s3_prefix: str | None = None):
    """Upload every file in a local directory (non-recursive) to S3."""
    if not S3_BUCKET:
        return

    local_dir = Path(local_dir)
    if not local_dir.exists():
        print(f"[s3_utils] Skipping upload — directory not found: {local_dir}")
        return

    prefix = s3_prefix if s3_prefix is not None else f"{S3_PREFIX}{local_dir.name}/"
    for file_path in local_dir.iterdir():
        if file_path.is_file():
            upload_file(file_path, s3_key=f"{prefix}{file_path.name}")


def download_file(s3_key: str, local_path) -> bool:
    """
    Download a file from S3 to a local path, if S3_BUCKET is configured.
    Returns True if the download succeeded, False otherwise (S3 disabled,
    key doesn't exist yet, network unreachable, or any other failure) —
    callers should check this and fall back to reading whatever's already
    on local disk, rather than treating a missing S3 object as fatal. This
    matters especially for a freshly-deployed container that hasn't had
    anything logged to S3 yet, and for dashboard.py specifically, which
    calls this on every page load and must not hang if S3 is slow.

    local_path: where to save the file locally (str or Path). Parent
    directories are created automatically if they don't exist.
    """
    if not S3_BUCKET:
        return False

    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        s3 = _get_s3_client()
        s3.download_file(S3_BUCKET, s3_key, str(local_path))
        print(f"[s3_utils] Downloaded s3://{S3_BUCKET}/{s3_key} -> {local_path}")
        return True
    except Exception as e:
        # Common and expected on first run: the object doesn't exist in S3
        # yet (nothing has been logged/uploaded there yet). Not treated as
        # an error worth alarming over — just fall back to local data. The
        # explicit timeouts in _get_s3_client() mean this fails within a
        # few seconds rather than potentially hanging.
        print(f"[s3_utils] Could not download s3://{S3_BUCKET}/{s3_key} ({e}) — using local copy if available.")
        return False



    