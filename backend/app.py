"""FastAPI application entry point.

Phase 2 provides the application skeleton: configuration, logging, CORS,
request IDs, health check, and static frontend serving. ASR, translation, TTS,
and telemetry endpoints are added in later phases.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__
from backend.config import FRONTEND_DIR, ensure_directories, settings
from backend.logging_utils import configure_logging
from backend.schemas import HealthResponse

STARTED_AT = time.monotonic()
logger = logging.getLogger("nara_hy.app")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging(settings.log_level)
    ensure_directories()

    logger.info("Nara-Hy Studio %s starting", __version__)
    logger.info(
        "Translation backend=%s (preload=%s, context=%d, threads=%d)",
        settings.mt_backend,
        settings.mt_preload,
        settings.mt_context_window,
        settings.resolved_cpu_threads,
    )
    logger.info("Frontend directory: %s", FRONTEND_DIR)

    # Phase 4 will optionally pre-warm Hy-MT3 here when MT_PRELOAD=1.
    try:
        yield
    finally:
        logger.info("Nara-Hy Studio shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nara-Hy Studio",
        version=__version__,
        description="Local Burmese/English speech translator (STT + MT + TTS).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
        allow_credentials=False,
        max_age=600,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        log_level = (
            logging.DEBUG
            if request.url.path in {"/healthz", "/api/system/status"}
            else logging.INFO
        )
        logger.log(
            log_level,
            "%s %s -> %d (%.1f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled error on %s %s [%s]",
            request.method,
            request.url.path,
            request_id,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error. Check the server log for details.",
                "request_id": request_id,
            },
        )

    @app.get("/healthz", response_model=HealthResponse, tags=["system"])
    def healthz() -> HealthResponse:
        return HealthResponse(
            version=__version__,
            uptime_seconds=round(time.monotonic() - STARTED_AT, 1),
        )

    @app.get("/", include_in_schema=False, response_model=None)
    def index() -> FileResponse | HTMLResponse:
        index_path = FRONTEND_DIR / "index.html"
        if index_path.exists():
            return FileResponse(
                index_path,
                media_type="text/html",
                headers={"Cache-Control": "no-store"},
            )
        return HTMLResponse(
            "<!doctype html><html><body>"
            "<h1>Nara-Hy Studio</h1>"
            "<p>Backend is running. The frontend has not been installed yet.</p>"
            "</body></html>",
            status_code=200,
        )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    return app


app = create_app()
