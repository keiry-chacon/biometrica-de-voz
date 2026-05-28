FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libsndfile1-dev ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --upgrade pip setuptools wheel

RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.4.0" "torchaudio>=2.4.0"

RUN pip install \
    "fastapi[standard]>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "pydantic>=2.9.0" \
    "pydantic-settings>=2.5.0" \
    "python-multipart>=0.0.12" \
    "python-jose[cryptography]>=3.3.0" \
    "cryptography>=43.0.0" \
    "sqlalchemy[asyncio]>=2.0.35" \
    "asyncpg>=0.29.0" \
    "alembic>=1.13.3" \
    "redis>=5.1.0" \
    "onnxruntime>=1.19.0" \
    "speechbrain>=1.0.0" \
    "numpy>=1.26.0" \
    "scikit-learn>=1.5.0" \
    "scipy>=1.14.0" \
    "librosa>=0.10.2" \
    "soundfile>=0.12.1" \
    "webrtcvad-wheels>=2.0.14" \
    "mlflow>=2.16.0" \
    "prometheus-client>=0.21.0" \
    "opentelemetry-api>=1.27.0" \
    "opentelemetry-sdk>=1.27.0" \
    "opentelemetry-instrumentation-fastapi>=0.48b0" \
    "opentelemetry-exporter-otlp-proto-grpc>=1.27.0" \
    "structlog>=24.4.0"

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 libgomp1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 sgcq && useradd --uid 10001 --gid sgcq --shell /sbin/nologin --create-home sgcq

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=sgcq:sgcq app/ ./app/
COPY --chown=sgcq:sgcq pyproject.toml ./

RUN mkdir -p /models_cache && chown sgcq:sgcq /models_cache

USER sgcq
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
