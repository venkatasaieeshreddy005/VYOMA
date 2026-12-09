# syntax=docker/dockerfile:1
# VYOMA - CPU-only, non-root, minimal image. Build:  docker build -t vyoma:1.0.0 .
FROM python:3.11-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv && /opt/venv/bin/pip install -r requirements.txt

FROM python:3.11-slim-bookworm
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    VYOMA_ENV=prod VYOMA_HOST=0.0.0.0 VYOMA_ALLOW_NONLOCAL_BIND=1 VYOMA_PORT=8000 \
    VYOMA_STATE_DIR=/data/state VYOMA_ARTIFACTS_DIR=/data/artifacts
# 0.0.0.0 is only the in-container bind; docker-compose publishes the port on 127.0.0.1 only.
RUN groupadd --system --gid 10001 vyoma \
 && useradd --system --uid 10001 --gid vyoma --home-dir /app --shell /usr/sbin/nologin vyoma \
 && mkdir -p /data/state /data/artifacts && chown -R vyoma:vyoma /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY src ./src
COPY configs ./configs
COPY datasets/metadata ./datasets/metadata
USER vyoma
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status == 200 else 1)"
CMD ["python", "-m", "vyoma.cli", "serve"]
