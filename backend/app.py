"""FastAPI application entry point.

Phase 2 provides the application skeleton: configuration, logging, CORS,
request IDs, health check, and static frontend serving. ASR, translation, TTS,
and telemetry endpoints are added in later phases.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__
from backend.config import FRONTEND_DIR, UPLOADS_DIR, ensure_directories, settings
from backend.engines.asr_engine import (
    ASRError,
    ASRExecutionError,
    ASRModelNotReady,
    NaraSarASREngine,
    asr_engine,
)
from backend.engines.audio_utils import (
    AudioError,
    AudioTooLongError,
    AudioUnsupportedError,
    allowed_audio_suffix,
    normalize_to_16k_mono_wav,
    safe_upload_name,
)
from backend.logging_utils import configure_logging
from backend.schemas import ASRResponse, HealthResponse

STARTED_AT = time.monotonic()
logger = logging.getLogger("nara_hy.app")


def get_asr_engine() -> NaraSarASREngine:
    """Dependency hook so tests can replace the ASR engine."""
    return asr_engine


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

    @app.post("/api/asr", response_model=ASRResponse, tags=["asr"])
    async def transcribe_audio(
        file: UploadFile = File(...),
        engine: NaraSarASREngine = Depends(get_asr_engine),
    ) -> ASRResponse:
        """Transcribe an uploaded recording with Nara SAR (CPU)."""
        try:
            allowed_audio_suffix(file.filename)
        except AudioUnsupportedError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:10]
        raw_path = UPLOADS_DIR / f"{job_id}_{safe_upload_name(file.filename)}"
        wav_path = UPLOADS_DIR / f"{job_id}_16k.wav"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        max_bytes = settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with raw_path.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds the {settings.max_upload_mb} MB limit.",
                        )
                    handle.write(chunk)

            if written == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            try:
                await asyncio.to_thread(
                    normalize_to_16k_mono_wav,
                    raw_path,
                    wav_path,
                    settings.max_audio_seconds,
                )
            except AudioTooLongError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except AudioUnsupportedError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc
            except AudioError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            try:
                result = await asyncio.to_thread(engine.transcribe, wav_path)
            except ASRModelNotReady as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except ASRExecutionError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except ASRError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            logger.info(
                "Transcribed %s: %.2fs audio, %d chars",
                raw_path.name,
                result.duration_seconds or 0.0,
                len(result.text),
            )
            return ASRResponse(
                transcript=result.text,
                duration_seconds=result.duration_seconds,
            )
        finally:
            raw_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)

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
