"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranslateRequest(BaseModel):
    """Text translation request for the streaming endpoint."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    target_lang: str = Field(default="English", min_length=1, max_length=64)

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value


class TTSRequest(BaseModel):
    """Speech synthesis request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    voice: str = Field(default="shoon", min_length=1, max_length=64)
    engine: Literal["nara-mini", "howard-gpu"] = "nara-mini"
    # Save the synthesized audio + text to the training staging area.
    stage: bool = False

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value


class ASRResponse(BaseModel):
    """Result of a transcription request."""

    transcript: str
    duration_seconds: float | None = None
    # Staged recording filename (available when stage=True and transcription succeeded)
    recording_filename: str | None = None


class TTSResponse(BaseModel):
    """Result of a speech synthesis request."""

    audio_url: str
    voice: str
    engine: Literal["nara-mini", "howard-gpu"]
    duration_seconds: float | None = None


class GpuInfo(BaseModel):
    """CUDA telemetry snapshot."""

    available: bool = False
    name: str | None = None
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    free_vram_gb: float = 0.0


class ModelStatus(BaseModel):
    """Readiness of each local model."""

    asr_ready: bool = False
    mt_loaded: bool = False
    mt_backend: str = "unavailable"
    tts_nara_ready: bool = False
    tts_howard_available: bool = False


class SystemStatus(BaseModel):
    """Response for `/api/system/status`."""

    ram_used_gb: float
    ram_total_gb: float
    cpu_threads: int
    uptime_seconds: float
    gpu: GpuInfo
    models: ModelStatus
    voices: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class StageEditRequest(BaseModel):
    """A user-saved edit pair staged for future Myanmar fine-tuning."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    task: Literal["sar", "sts"] = "sts"


class StageEditResponse(BaseModel):
    """Result of staging an edit."""

    status: Literal["staged"] = "staged"
    records: int
    path: str


class ErrorResponse(BaseModel):
    """JSON error envelope returned by the API."""

    detail: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    """Response for `/healthz`."""

    status: Literal["ok"] = "ok"
    version: str
    uptime_seconds: float
