"""FastAPI application entry point.

Provides configuration, logging, CORS, request IDs, health and telemetry
endpoints, ASR, streaming translation, TTS and audio-serving routes, retention
cleanup, and static frontend serving.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psutil
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__, preflight, training_data
from backend.config import (
    FRONTEND_DIR,
    OUTPUTS_DIR,
    ROOT_DIR,
    UPLOADS_DIR,
    ensure_directories,
    settings,
)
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
from backend.engines.gpu_utils import get_gpu_info
from backend.engines.mt_engine import (
    HyMT3Engine,
    MTError,
    MTModelNotReady,
    mt_engine,
)
from backend.engines.tts_engine import (
    TTSEngine,
    TTSError,
    TTSExecutionError,
    TTSModelNotReady,
    cleanup_outputs,
    resolve_voice,
    tts_engine,
)
from backend.engines.voices import NARA_VOICES
from backend.logging_utils import configure_logging
from backend.paths import safe_file
from backend.schemas import (
    ASRResponse,
    HealthResponse,
    ModelStatus,
    StageEditRequest,
    StageEditResponse,
    SystemStatus,
    TranslateRequest,
    TTSRequest,
    TTSResponse,
)

STARTED_AT = time.monotonic()
logger = logging.getLogger("nara_hy.app")
AUDIO_NAME_RE = re.compile(r"^tts_[a-f0-9]{10}\.wav$")


def get_asr_engine() -> NaraSarASREngine:
    """Dependency hook so tests can replace the ASR engine."""
    return asr_engine


def get_mt_engine() -> HyMT3Engine:
    """Dependency hook so tests can replace the translation engine."""
    return mt_engine


def get_tts_engine() -> TTSEngine:
    """Dependency hook so tests can replace the TTS engine."""
    return tts_engine


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _output_cleanup_loop() -> None:
    """Periodically delete generated audio older than the retention window."""
    while True:
        await asyncio.sleep(3600)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                cleanup_outputs, OUTPUTS_DIR, settings.output_retention_hours
            )


def _safe_preload_mt() -> None:
    try:
        backend = mt_engine.load()
        logger.info("Hy-MT3 preloaded: %s", backend)
    except Exception as exc:
        logger.warning("Hy-MT3 preload skipped: %s", exc)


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
    gpu = get_gpu_info()
    if gpu.available:
        logger.info(
            "GPU: %s (%s GB total, %s GB free)",
            gpu.name,
            gpu.vram_total_gb,
            gpu.free_vram_gb,
        )

    with contextlib.suppress(Exception):
        await asyncio.to_thread(
            cleanup_outputs, OUTPUTS_DIR, settings.output_retention_hours
        )
    cleanup_task = asyncio.create_task(_output_cleanup_loop())

    preflight.log_startup_report(
        asr_engine,
        mt_engine,
        tts_engine,
        minimum_free_gb=settings.min_free_disk_gb,
        root=ROOT_DIR,
    )

    if settings.mt_preload:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _safe_preload_mt)

    try:
        yield
    finally:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task
        with contextlib.suppress(Exception):
            mt_engine.unload()
        with contextlib.suppress(Exception):
            tts_engine.unload_gpu_tts()
        logger.info("Nara-Hy Studio shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nara-Hy Studio",
        version=__version__,
        description="Local Burmese/English speech translator (STT + MT + TTS).",
        lifespan=lifespan,
    )

    # One GPU job at a time; created per app so test event loops stay isolated.
    gpu_semaphore = asyncio.Semaphore(1)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_origin_regex=settings.allowed_origin_regex,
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
        # Local app: never let a browser serve stale UI assets after an update.
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        log_level = (
            logging.DEBUG
            if request.url.path in {"/healthz", "/health", "/api/system/status"}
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

    def _liveness() -> HealthResponse:
        return HealthResponse(
            version=__version__,
            uptime_seconds=round(time.monotonic() - STARTED_AT, 1),
        )

    @app.get("/healthz", response_model=HealthResponse, tags=["system"])
    def healthz() -> HealthResponse:
        return _liveness()

    @app.get("/health", response_model=HealthResponse, include_in_schema=False)
    def health_alias() -> HealthResponse:
        """Conventional alias for probes that expect `/health`."""
        return _liveness()

    @app.get("/api/system/status", response_model=SystemStatus, tags=["system"])
    def system_status(
        asr: NaraSarASREngine = Depends(get_asr_engine),
        mt: HyMT3Engine = Depends(get_mt_engine),
        tts: TTSEngine = Depends(get_tts_engine),
    ) -> SystemStatus:
        """RAM/VRAM telemetry plus model readiness flags."""
        memory = psutil.virtual_memory()
        gpu = get_gpu_info()

        return SystemStatus(
            ram_used_gb=round(memory.used / (1024**3), 1),
            ram_total_gb=round(memory.total / (1024**3), 1),
            cpu_threads=settings.resolved_cpu_threads,
            uptime_seconds=round(time.monotonic() - STARTED_AT, 1),
            gpu=gpu,
            models=ModelStatus(
                asr_ready=asr.is_ready(),
                mt_loaded=mt.is_loaded(),
                mt_backend=mt.backend_active or mt.resolve_backend(),
                tts_nara_ready=tts.is_nara_ready(),
                tts_howard_available=tts.is_howard_available(),
            ),
            voices=NARA_VOICES,
            warnings=preflight.collect_warnings(
                asr,
                mt,
                tts,
                minimum_free_gb=settings.min_free_disk_gb,
                root=ROOT_DIR,
            ),
        )

    @app.post("/api/system/preload", tags=["system"])
    async def preload_models(
        mt: HyMT3Engine = Depends(get_mt_engine),
    ) -> dict[str, str]:
        """Warm the translation model on demand (can take a while on first run)."""
        try:
            backend = await asyncio.to_thread(mt.load)
        except MTModelNotReady as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except MTError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"status": "loaded", "backend": backend}

    @app.post("/api/system/unload-gpu", tags=["system"])
    async def unload_gpu(
        mt: HyMT3Engine = Depends(get_mt_engine),
        tts: TTSEngine = Depends(get_tts_engine),
    ) -> dict[str, float | str]:
        """Release translation and Howard GPU memory, and report freed VRAM."""
        before_gpu = get_gpu_info()
        before_free = before_gpu.free_vram_gb if before_gpu.available else 0.0

        await asyncio.to_thread(mt.unload)
        await asyncio.to_thread(tts.unload_gpu_tts)

        after_gpu = get_gpu_info()
        after_free = after_gpu.free_vram_gb if after_gpu.available else 0.0
        freed = max(0.0, round(after_free - before_free, 2))

        logger.info("GPU memory unloaded (freed %.2f GB)", freed)
        return {"status": "unloaded", "freed_gb": freed}

    @app.post(
        "/api/training/stage-edit", response_model=StageEditResponse, tags=["training"]
    )
    def stage_training_edit(payload: StageEditRequest) -> StageEditResponse:
        """Stage a user-saved edit pair for future Myanmar fine-tuning.

        Edits accumulate in ``data/staging/edits.jsonl`` (deduplicated) and
        are reviewed/cleaned by ``scripts/prep_myanmar_data.py`` before use.
        """
        try:
            result = training_data.stage_edit(
                settings.training_data_dir,
                source=payload.source,
                target=payload.target,
                task=payload.task,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        staged_path = result["path"]
        try:
            display_path = str(staged_path.relative_to(ROOT_DIR))
        except ValueError:
            display_path = str(staged_path)
        return StageEditResponse(
            status="staged",
            records=result["records"],
            path=display_path,
        )

    @app.post("/api/translate/stream", tags=["mt"])
    async def translate_text_stream(
        payload: TranslateRequest,
        engine: HyMT3Engine = Depends(get_mt_engine),
    ) -> StreamingResponse:
        """Stream a Hy-MT3 translation as server-sent events."""
        text = payload.text.strip()
        if len(text) > settings.max_text_chars:
            raise HTTPException(
                status_code=413,
                detail=f"Text is too long ({len(text)} chars); the limit is "
                f"{settings.max_text_chars}.",
            )

        async def event_stream() -> AsyncIterator[str]:
            async with gpu_semaphore:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
                stop_event = threading.Event()

                def producer() -> None:
                    try:
                        for token in engine.translate_stream(
                            text, payload.target_lang, stop_event
                        ):
                            if stop_event.is_set():
                                break
                            loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", ""))
                    except MTModelNotReady as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
                    except MTError as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
                    except Exception:  # pragma: no cover - defensive
                        logger.exception("Unexpected translation failure")
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            (
                                "error",
                                "Translation failed unexpectedly. "
                                "Check the server log for details.",
                            ),
                        )

                thread = threading.Thread(
                    target=producer, name="hy-mt3-stream", daemon=True
                )
                thread.start()
                try:
                    while True:
                        kind, value = await queue.get()
                        if kind == "token":
                            yield _sse({"token": value})
                        elif kind == "done":
                            yield _sse({"done": True})
                            break
                        else:
                            logger.warning("Translation error: %s", value)
                            yield _sse({"error": value})
                            break
                finally:
                    stop_event.set()
                    await asyncio.to_thread(thread.join, 10.0)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/asr", response_model=ASRResponse, tags=["asr"])
    async def transcribe_audio(
        request: Request,
        file: UploadFile = File(...),
        stage: bool = Form(False),
        engine: NaraSarASREngine = Depends(get_asr_engine),
    ) -> ASRResponse:
        """Transcribe an uploaded recording with Nara SAR (CPU)."""
        try:
            allowed_audio_suffix(file.filename)
        except AudioUnsupportedError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        max_bytes = settings.max_upload_mb * 1024 * 1024
        declared = request.headers.get("content-length", "").strip()
        # Allow a little room for multipart boundaries/headers on the wire.
        if declared.isdigit() and int(declared) > max_bytes + 64 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds the {settings.max_upload_mb} MB limit.",
            )

        job_id = uuid.uuid4().hex[:10]
        raw_path = UPLOADS_DIR / f"{job_id}_{safe_upload_name(file.filename)}"
        wav_path = UPLOADS_DIR / f"{job_id}_16k.wav"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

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

            if settings.log_transcripts:
                logger.info("Transcribed %s: %r", raw_path.name, result.text[:200])
            else:
                logger.info(
                    "Transcribed %s: %.2fs audio, %d chars",
                    raw_path.name,
                    result.duration_seconds or 0.0,
                    len(result.text),
                )
            # Best-effort: keep a copy of the recording + transcript as
            # future SAR training data. Never fail the transcription for it.
            recording_filename: str | None = None
            if stage and result.text.strip():
                try:
                    staged_path = await asyncio.to_thread(
                        training_data.stage_recording,
                        settings.training_data_dir,
                        "sar",
                        wav_path,
                        source=result.text,
                    )
                    recording_filename = staged_path.name
                except Exception:
                    logger.warning(
                        "Failed to stage recording for training data", exc_info=True
                    )
            return ASRResponse(
                transcript=result.text,
                duration_seconds=result.duration_seconds,
                recording_filename=recording_filename,
            )
        finally:
            raw_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)

    @app.post("/api/tts", response_model=TTSResponse, tags=["tts"])
    async def synthesize_speech(
        payload: TTSRequest,
        engine: TTSEngine = Depends(get_tts_engine),
    ) -> TTSResponse:
        """Synthesize speech with Nara Mini (CPU) or Howard (optional GPU)."""
        text = payload.text.strip()
        if len(text) > settings.max_text_chars:
            raise HTTPException(
                status_code=413,
                detail=f"Text is too long ({len(text)} chars); the limit is "
                f"{settings.max_text_chars}.",
            )

        voice = resolve_voice(payload.voice)
        output_name = f"tts_{uuid.uuid4().hex[:10]}.wav"
        output_path = OUTPUTS_DIR / output_name
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            if payload.engine == "howard-gpu":
                async with gpu_semaphore:
                    result = await asyncio.to_thread(
                        engine.synthesize, text, voice, output_path, payload.engine
                    )
            else:
                result = await asyncio.to_thread(
                    engine.synthesize, text, voice, output_path, payload.engine
                )
        except TTSModelNotReady as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except TTSExecutionError as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except TTSError as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

        logger.info(
            "Synthesized %s with %s/%s (%.2fs)",
            output_name,
            result.engine,
            result.voice,
            result.duration_seconds or 0.0,
        )
        # Best-effort: stage the synthesized audio + text for future STS data.
        if payload.stage:
            try:
                await asyncio.to_thread(
                    training_data.stage_recording,
                    settings.training_data_dir,
                    "sts",
                    output_path,
                    source=text,
                )
            except Exception:
                logger.warning(
                    "Failed to stage TTS audio for training data", exc_info=True
                )
        return TTSResponse(
            audio_url=f"/api/audio/{output_name}",
            voice=result.voice,
            engine=payload.engine,
            duration_seconds=result.duration_seconds,
        )

    @app.get("/api/audio/{filename}", tags=["tts"])
    def get_audio(filename: str) -> FileResponse:
        """Serve a generated TTS WAV with strict name and containment checks."""
        if not AUDIO_NAME_RE.fullmatch(filename):
            raise HTTPException(status_code=404, detail="Audio file not found.")

        path = safe_file(OUTPUTS_DIR, filename)
        if path is None:
            raise HTTPException(status_code=404, detail="Audio file not found.")

        return FileResponse(
            path,
            media_type="audio/wav",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/audio/recordings/{filename}", tags=["recordings"])
    def get_recording(filename: str) -> FileResponse:
        """Serve a staged recording WAV from the training data audio dirs.

        Recordings are stored under ``data/<task>/audio/`` (``myanmar_sar`` and
        ``myanmar_sts``). The endpoint checks both directories and returns the
        file if found.
        """
        # Validate the filename does not contain path separators.
        if "/" in filename or "\\" in filename:
            raise HTTPException(status_code=404, detail="Recording not found.")
        data_dir = settings.training_data_dir
        for directory in (data_dir / "myanmar_sar" / "audio", data_dir / "myanmar_sts" / "audio"):
            path = safe_file(directory, filename)
            if path is not None:
                return FileResponse(
                    path,
                    media_type="audio/wav",
                    headers={"Cache-Control": "private, max-age=3600"},
                )
        raise HTTPException(status_code=404, detail="Recording not found.")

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
