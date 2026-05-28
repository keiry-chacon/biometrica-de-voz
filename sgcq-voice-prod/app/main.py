"""
Punto de entrada FastAPI.

Aspectos:
  - Lifespan: carga modelos al startup, libera al shutdown
  - Middleware: CORS, request_id, structured logging, tracing
  - Métricas: Prometheus
  - OpenAPI: en /docs
"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram
from starlette.middleware.base import BaseHTTPMiddleware

from app.api.admin import admin_router, health_router
from app.api.enrollment import router as enrollment_router
from app.api.verification import router as verification_router
from app.core.config import get_settings
from app.models.registry import ModelRegistry


# ============================================================================
# Logging (structlog -> JSON)
# ============================================================================

def setup_logging() -> None:
    settings = get_settings()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    logging.basicConfig(level=settings.log_level)


# ============================================================================
# Metrics
# ============================================================================

REQUESTS = Counter(
    "sgcq_voice_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
LATENCY = Histogram(
    "sgcq_voice_request_duration_seconds",
    "Request latency",
    ["method", "path"],
)


class TelemetryMiddleware(BaseHTTPMiddleware):
    """request_id, structured log, prom metrics."""

    async def dispatch(self, request: Request, call_next):
        import time

        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        structlog.contextvars.bind_contextvars(request_id=request_id)
        log = structlog.get_logger()

        start = time.time()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("Unhandled error")
            REQUESTS.labels(request.method, request.url.path, 500).inc()
            raise
        finally:
            structlog.contextvars.clear_contextvars()

        elapsed = time.time() - start
        REQUESTS.labels(request.method, request.url.path, response.status_code).inc()
        LATENCY.labels(request.method, request.url.path).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        log.info(
            "request_handled",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=int(elapsed * 1000),
        )
        return response


# ============================================================================
# Lifespan
# ============================================================================

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    log = structlog.get_logger()
    settings = get_settings()
    log.info("startup_begin", env=settings.environment)

    # Cargar modelos
    registry = ModelRegistry()
    registry.load()

    # OpenTelemetry (si está habilitado)
    if settings.tracing_enabled:
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.instrumentation.fastapi import (
                FastAPIInstrumentor,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            resource = Resource.create({"service.name": settings.service_name})
            provider = TracerProvider(resource=resource)
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint))
            )
            trace.set_tracer_provider(provider)
            FastAPIInstrumentor.instrument_app(_app)
        except Exception as e:
            log.warning("tracing_setup_failed", error=str(e))

    log.info("startup_complete")
    try:
        yield
    finally:
        log.info("shutdown")


# ============================================================================
# App
# ============================================================================

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="SGCQ Voice Biometrics API",
        version="1.0.0",
        description=(
            "Production voice authentication for surgical operations management. "
            "Independent of browser. ECAPA-TDNN + AASIST + PLDA + ultrasonic liveness."
        ),
        lifespan=lifespan,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.add_middleware(TelemetryMiddleware)

    app.include_router(enrollment_router)
    app.include_router(verification_router)
    app.include_router(admin_router)
    app.include_router(health_router)

    return app


app = create_app()
