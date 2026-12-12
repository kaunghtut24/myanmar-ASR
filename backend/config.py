"""Application settings and filesystem layout.

All values can be overridden with environment variables (see `.env.example`).
Relative paths in the environment are resolved against the project root, so
`MT_GGUF_DIR=./models/hy-mt3-7b-gguf` works regardless of the current working
directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
UPLOADS_DIR = ROOT_DIR / "uploads"
DATA_DIR = ROOT_DIR / "data"
FRONTEND_DIR = ROOT_DIR / "frontend"

_ENV_FILE = ROOT_DIR / ".env"


def _load_dotenv() -> None:
    """Load `.env` if python-dotenv is available; never fail on a bad file."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - python-dotenv is a soft dependency
        return
    load_dotenv(_ENV_FILE, override=False)


_load_dotenv()


def _env_str(key: str, default: str) -> str:
    value = os.getenv(key, "")
    return value.strip() if value.strip() else default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "").strip())
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "").strip())
    except (TypeError, ValueError):
        return default


def _env_path(key: str, default: Path) -> Path:
    raw = os.getenv(key, "").strip()
    path = Path(raw).expanduser() if raw else default
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path.resolve()


def _env_backend() -> Literal["auto", "gguf", "transformers"]:
    value = _env_str("MT_BACKEND", "auto").lower()
    if value in {"auto", "gguf", "transformers"}:
        return value  # type: ignore[return-value]
    return "auto"


def _env_origins() -> list[str]:
    raw = _env_str(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000",
    )
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


# Loopback origins on any port, so `scripts/dev.ps1 -Port 8010` still works.
LOOPBACK_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


class Settings(BaseModel):
    """Hardware-tuned settings for a 12 GB GPU / 64 GB RAM workstation."""

    model_config = ConfigDict(frozen=True, extra="ignore", validate_default=True)

    # Translation backend selection
    mt_backend: Literal["auto", "gguf", "transformers"] = Field(default_factory=_env_backend)
    mt_repo_id: str = Field(default_factory=lambda: _env_str("MT_REPO_ID", "tencent/Hy-MT3-7B"))
    mt_local_dir: Path = Field(
        default_factory=lambda: _env_path("MT_LOCAL_DIR", MODELS_DIR / "hy-mt3-7b")
    )
    mt_gguf_dir: Path = Field(
        default_factory=lambda: _env_path("MT_GGUF_DIR", MODELS_DIR / "hy-mt3-7b-gguf")
    )

    # Hy-MT3-7B generation defaults (official model-card recipe)
    mt_max_new_tokens: int = Field(default_factory=lambda: _env_int("MT_MAX_NEW_TOKENS", 2048))
    mt_context_window: int = Field(default_factory=lambda: _env_int("MT_CONTEXT_WINDOW", 8192))
    mt_temperature: float = Field(default_factory=lambda: _env_float("MT_TEMPERATURE", 0.7))
    mt_top_p: float = Field(default_factory=lambda: _env_float("MT_TOP_P", 0.6))
    mt_top_k: int = Field(default_factory=lambda: _env_int("MT_TOP_K", 20))
    mt_repetition_penalty: float = Field(
        default_factory=lambda: _env_float("MT_REPETITION_PENALTY", 1.05)
    )
    mt_preload: bool = Field(default_factory=lambda: _env_bool("MT_PRELOAD", False))
    mt_n_gpu_layers: int = Field(default_factory=lambda: _env_int("MT_N_GPU_LAYERS", -1))
    mt_flash_attn: bool = Field(default_factory=lambda: _env_bool("MT_FLASH_ATTN", True))

    # Local model directories
    nara_sar_dir: Path = Field(
        default_factory=lambda: _env_path("NARA_SAR_DIR", MODELS_DIR / "nara-sar")
    )
    nara_sar_finetuned_dir: Path = Field(
        default_factory=lambda: _env_path(
            "NARA_SAR_FINETUNED_DIR", MODELS_DIR / "nara-sar-finetuned"
        )
    )
    sts_model_dir: Path = Field(
        default_factory=lambda: _env_path("STS_MODEL_DIR", MODELS_DIR / "sts-myanmar")
    )
    nara_mini_dir: Path = Field(
        default_factory=lambda: _env_path("NARA_MINI_DIR", MODELS_DIR / "nara-mini-v1")
    )
    howard_dir: Path = Field(
        default_factory=lambda: _env_path("HOWARD_DIR", MODELS_DIR / "howard-0.6b")
    )
    howard_enabled: bool = Field(default_factory=lambda: _env_bool("HOWARD_ENABLED", True))

    # CPU threading: 0 means "auto"
    cpu_threads: int = Field(default_factory=lambda: _env_int("CPU_THREADS", 0))

    # VRAM safety guard for optional GPU TTS
    min_free_vram_gb_for_gpu_tts: float = Field(
        default_factory=lambda: _env_float("MIN_FREE_VRAM_GB_FOR_GPU_TTS", 3.2)
    )

    # Request limits
    max_upload_mb: int = Field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 50))
    max_audio_seconds: int = Field(default_factory=lambda: _env_int("MAX_AUDIO_SECONDS", 600))
    max_text_chars: int = Field(default_factory=lambda: _env_int("MAX_TEXT_CHARS", 8000))

    # Runtime artifacts
    output_retention_hours: int = Field(
        default_factory=lambda: _env_int("OUTPUT_RETENTION_HOURS", 24)
    )
    min_free_disk_gb: float = Field(
        default_factory=lambda: _env_float("MIN_FREE_DISK_GB", 2.0)
    )
    # Staged edits/recordings for the future Myanmar fine-tuning pipeline
    training_data_dir: Path = Field(
        default_factory=lambda: _env_path("TRAINING_DATA_DIR", DATA_DIR)
    )

    # HTTP / logging
    allowed_origins: list[str] = Field(default_factory=_env_origins)
    allowed_origin_regex: str = Field(
        default_factory=lambda: _env_str("ALLOWED_ORIGIN_REGEX", LOOPBACK_ORIGIN_REGEX)
    )
    log_level: str = Field(default_factory=lambda: _env_str("LOG_LEVEL", "info").lower())
    log_transcripts: bool = Field(
        default_factory=lambda: _env_bool("LOG_TRANSCRIPTS", False)
    )

    @field_validator("mt_max_new_tokens")
    @classmethod
    def _validate_max_tokens(cls, value: int) -> int:
        if not 1 <= value <= 32768:
            raise ValueError("MT_MAX_NEW_TOKENS must be between 1 and 32768")
        return value

    @field_validator("mt_context_window")
    @classmethod
    def _validate_context_window(cls, value: int) -> int:
        if not 512 <= value <= 131072:
            raise ValueError("MT_CONTEXT_WINDOW must be between 512 and 131072")
        return value

    @field_validator("mt_temperature")
    @classmethod
    def _validate_temperature(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("MT_TEMPERATURE must be between 0 and 2")
        return value

    @field_validator("mt_top_p")
    @classmethod
    def _validate_top_p(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("MT_TOP_P must be between 0 (exclusive) and 1")
        return value

    @field_validator("mt_top_k")
    @classmethod
    def _validate_top_k(cls, value: int) -> int:
        if value < 0:
            raise ValueError("MT_TOP_K must be >= 0")
        return value

    @field_validator("mt_repetition_penalty")
    @classmethod
    def _validate_repetition_penalty(cls, value: float) -> float:
        if not 0.0 < value <= 4.0:
            raise ValueError("MT_REPETITION_PENALTY must be between 0 (exclusive) and 4")
        return value

    @field_validator("cpu_threads")
    @classmethod
    def _validate_cpu_threads(cls, value: int) -> int:
        if not 0 <= value <= 64:
            raise ValueError("CPU_THREADS must be between 0 and 64 (0 = auto)")
        return value

    @field_validator("max_upload_mb")
    @classmethod
    def _validate_upload_mb(cls, value: int) -> int:
        if not 1 <= value <= 2048:
            raise ValueError("MAX_UPLOAD_MB must be between 1 and 2048")
        return value

    @field_validator("max_audio_seconds")
    @classmethod
    def _validate_audio_seconds(cls, value: int) -> int:
        # Nara SAR's transcribe.py rejects audio longer than 30 minutes.
        if not 1 <= value <= 1800:
            raise ValueError("MAX_AUDIO_SECONDS must be between 1 and 1800")
        return value

    @field_validator("max_text_chars")
    @classmethod
    def _validate_text_chars(cls, value: int) -> int:
        if not 1 <= value <= 100000:
            raise ValueError("MAX_TEXT_CHARS must be between 1 and 100000")
        return value

    @field_validator("output_retention_hours")
    @classmethod
    def _validate_retention(cls, value: int) -> int:
        if value < 1:
            raise ValueError("OUTPUT_RETENTION_HOURS must be >= 1")
        return value

    @field_validator("min_free_disk_gb")
    @classmethod
    def _validate_min_free_disk(cls, value: float) -> float:
        if not 0.0 <= value <= 1024.0:
            raise ValueError("MIN_FREE_DISK_GB must be between 0 and 1024")
        return value

    @property
    def resolved_cpu_threads(self) -> int:
        """Effective worker count for CPU inference subprocesses."""
        if self.cpu_threads > 0:
            return self.cpu_threads
        return max(4, min(12, (os.cpu_count() or 8) // 2))


def ensure_directories() -> None:
    """Create runtime directories if they do not exist."""
    for directory in (MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
