
# Stage 1: Install Python dependencies
FROM python:3.13-slim-bookworm AS builder

WORKDIR /build

COPY requirements-api.txt .

RUN python -m pip install \
    --no-cache-dir \
    --prefix=/install \
    -r requirements-api.txt


# Stage 2: Production runtime
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MODEL_DIR=/app/models

WORKDIR /app

# OpenMP runtime required by XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY app/ /app/app/
COPY src/ /app/src/

# Initial trained model artifacts
COPY model_seed/ /opt/model_seed/

# Create an unprivileged application user
RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 \
       --gid appuser \
       --create-home \
       --home-dir /home/appuser \
       appuser \
    && mkdir -p /app/models \
    && chown -R appuser:appuser /app /home/appuser

ENV HOME=/home/appuser

USER appuser

EXPOSE 5000

CMD ["python", "app/serve.py"]
