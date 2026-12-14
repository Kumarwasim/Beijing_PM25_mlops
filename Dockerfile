# ==========================================================================
# Practical 11 - Dockerfile: package the PM2.5 prediction API in a container.
# Build:  docker build -t beijing-pm25-api:1.0 .
# Run:    docker run -d --name beijing-pm25-api-container \
#           -p 127.0.0.1:8000:8000 beijing-pm25-api:1.0
# --------------------------------------------------------------------------
# Practical 13 note: the CMD at the bottom is updated to respect Render's
# $PORT environment variable (see the shell-form CMD there). Everything
# else stays the same so local and cloud runs use the identical image.
# ==========================================================================

# Start from a small official Python image.
# Manual example uses 3.12, but its own rule (8.3) says the major.minor
# must match the environment that created the model package - ours is
# Python 3.14 (recorded in models/metadata.json), so we use 3.14-slim.
FROM python:3.14-slim

# Do not create .pyc files; send logs directly to the terminal.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the image.
WORKDIR /app

# Create a non-root user for the application (safer than running as root).
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

# Copy and install the pinned runtime dependencies first (better layer
# caching: this step only re-runs when requirements-docker.txt changes).
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-docker.txt

# Copy only the code and model files needed by the API.
COPY --chown=appuser:appgroup src/__init__.py ./src/__init__.py
COPY --chown=appuser:appgroup src/api.py ./src/api.py
COPY --chown=appuser:appgroup models/ ./models/

# Practical 14 prerequisite (added early so the container actually starts):
# src/api.py creates monitoring/ at import time to write prediction-event
# logs. As the non-root appuser it needs a writable directory to exist.
RUN mkdir -p /app/monitoring \
    && chown -R appuser:appgroup /app/monitoring

# Run the API as a non-root user.
USER appuser

# Document the port used by Uvicorn (EXPOSE alone does not publish it;
# `docker run -p HOST:CONTAINER` does that).
EXPOSE 8000

# Practical 13 update: start Uvicorn on the platform-assigned port.
# Render injects $PORT (default 10000); locally it falls back to 10000,
# or run with -e PORT=8000 to keep the old local mapping. The sh -c form
# is required because JSON-exec form does NOT expand shell variables.
# Binding 0.0.0.0 (all interfaces) is required for Render/Docker to
# route traffic to the process; 127.0.0.1 would listen only on loopback.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-10000}"]
