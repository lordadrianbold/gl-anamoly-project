# Use a slim Python base image to keep the image small
FROM python:3.11-slim

# System dependencies for compiling ML libraries (scikit-learn/torch
# don't strictly need a compiler, but keeping this consistent with the
# other two projects avoids surprises if a future dependency does)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first so Docker can cache this layer
# (only re-runs if requirements.txt changes, not on every code edit)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Make sure output folders exist even before scripts create files in them
RUN mkdir -p data/raw data/processed results/eda_plots

# NOTE: unlike the credit-risk project, this pipeline needs NO external
# data staging — generate_gl_data.py creates its own synthetic dataset
# at runtime, so there's no entrypoint.sh, no S3 download step, and no
# large file to mount or upload beforehand.

# Optional S3 upload: set at `docker run` time with
#   docker run -e S3_BUCKET=your-bucket-name <image>
# When unset, every script runs exactly as before, local-file-only.
# All uploads are namespaced under gl-anomaly-project/ in the bucket —
# baked directly into each script's s3_key calls (see notes.md for why
# relying on S3_PREFIX alone doesn't work).

# Default: run the full week 1-5 pipeline in order.
# Override this at `docker run` time to run a single script instead, e.g.:
#   docker run <image> python src/model_ensemble_interpret.py
CMD ["sh", "-c", "\
    python src/generate_gl_data.py && \
    python src/explore_gl_data.py && \
    python src/model_isolation_forest.py && \
    python src/model_autoencoder.py && \
    python src/model_ensemble_interpret.py \
"]



