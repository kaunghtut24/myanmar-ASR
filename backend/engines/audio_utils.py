"""Audio helpers: normalize uploads to the 16 kHz mono PCM WAV Nara SAR expects."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000
ALLOWED_SUFFIXES = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".mp4",
    ".webm",
    ".ogg",
    ".opus",
    ".aac",
}
_MAX_FILENAME_LENGTH = 120
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AudioError(Exception):
    """Base class for user-facing audio problems."""


class AudioTooLongError(AudioError):
    """Audio exceeds the configured maximum duration."""


class AudioUnsupportedError(AudioError):
    """Audio could not be decoded with soundfile or ffmpeg."""


def allowed_audio_suffix(filename: str | None) -> str:
    """Return the lower-case suffix when it is a supported audio extension."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AudioUnsupportedError(
            f"Unsupported audio type '{suffix or 'unknown'}'. "
            f"Supported: {', '.join(sorted(ALLOWED_SUFFIXES))}"
        )
    return suffix


def safe_upload_name(original: str | None, fallback: str = "recording.wav") -> str:
    """Strip directories and unsafe characters from a user-supplied filename.

    Handles both Windows and POSIX separators so the result can never escape
    the uploads directory, and always keeps a supported suffix.
    """
    raw = (original or "").replace("\\", "/").split("/")[-1].strip()
    if not raw:
        raw = fallback

    stem = Path(raw).stem
    suffix = Path(raw).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        suffix = ".wav"

    cleaned_stem = _SAFE_NAME_RE.sub("_", stem).strip("._-") or "recording"
    name = f"{cleaned_stem[:_MAX_FILENAME_LENGTH]}{suffix}"
    return name


def _creation_flags() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _ffmpeg_convert(
    input_path: Path,
    output_path: Path,
    max_seconds: float | None,
    timeout_seconds: float,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioUnsupportedError(
            f"Could not decode '{input_path.name}' with soundfile, and ffmpeg was not "
            "found on PATH. Install it with 'scoop install ffmpeg' "
            "(or 'winget install Gyan.FFmpeg'), or upload a WAV/FLAC file."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            creationflags=_creation_flags(),
        )
    except subprocess.TimeoutExpired as exc:
        output_path.unlink(missing_ok=True)
        raise AudioUnsupportedError(
            f"ffmpeg timed out while decoding '{input_path.name}'."
        ) from exc
    if proc.returncode != 0 or not output_path.exists():
        output_path.unlink(missing_ok=True)
        detail = (proc.stderr or proc.stdout or "unknown ffmpeg error").strip()
        raise AudioUnsupportedError(
            f"ffmpeg could not decode '{input_path.name}': {detail[-500:]}"
        )

    if max_seconds is not None:
        info = sf.info(str(output_path))
        duration = info.frames / info.samplerate if info.samplerate else 0.0
        if duration > max_seconds:
            output_path.unlink(missing_ok=True)
            raise AudioTooLongError(
                f"Audio is {duration:.1f}s long; the limit is {max_seconds:.0f}s."
            )

    return output_path


def normalize_to_16k_mono_wav(
    input_path: Path,
    output_path: Path,
    max_seconds: float | None = None,
) -> Path:
    """Convert any supported audio file to 16 kHz, mono, 16-bit PCM WAV.

    Uses soundfile + scipy for WAV/FLAC/OGG and falls back to ffmpeg for
    MP3/M4A/WebM/MP4. Raises an :class:`AudioError` subclass with a message
    that is safe to show in the UI.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise AudioError(f"Audio file not found: {input_path.name}")
    if input_path.stat().st_size == 0:
        raise AudioError(f"Audio file is empty: {input_path.name}")

    try:
        info = sf.info(str(input_path))
        if info.samplerate <= 0:
            raise AudioError(f"Invalid sample rate in '{input_path.name}'.")
        duration = info.frames / info.samplerate
        if max_seconds is not None and duration > max_seconds:
            raise AudioTooLongError(
                f"Audio is {duration:.1f}s long; the limit is {max_seconds:.0f}s."
            )
        audio, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    except AudioError:
        raise
    except Exception:  # soundfile cannot decode this container
        return _ffmpeg_convert(input_path, output_path, max_seconds, timeout_seconds=300)

    if audio.size == 0:
        raise AudioError("Audio file contains no samples.")
    if not np.isfinite(audio).all():
        raise AudioError("Audio contains non-finite samples and cannot be processed.")

    mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)

    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = (mono / peak).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(output_path), mono, TARGET_SAMPLE_RATE, subtype="PCM_16")
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        raise AudioError(f"Could not write normalized audio: {exc}") from exc

    return output_path
