"""Text-to-speech engines.

Default path: YeeNyunn/nara-mini-v1 (CPU, ONNX) via its bundled
`synthesize.py`, invoked in a subprocess with UTF-8 enforced on Windows.

Optional path: aungzaythant/Howard-0.6B (GPU, experimental). Its
`pipeline("text-to-speech")` support is unverified, so it is lazy, guarded by
`HOWARD_ENABLED`, and always fails with an actionable message instead of
crashing the server.
"""

from __future__ import annotations

import gc
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import settings
from backend.engines.gpu_utils import get_gpu_info
from backend.engines.process_utils import summarize_process_error
from backend.engines.voices import DEFAULT_VOICE, NARA_VOICES

logger = logging.getLogger("nara_hy.tts")


class TTSError(Exception):
    """Base class for TTS failures that are safe to surface to the UI."""


class TTSModelNotReady(TTSError):
    """The requested engine or voice is not installed/available."""


class TTSExecutionError(TTSError):
    """Synthesis started but failed."""


@dataclass(frozen=True)
class TTSResult:
    """Metadata for a synthesized WAV file."""

    path: Path
    engine: str
    voice: str
    duration_seconds: float | None = None


def resolve_voice(voice: str | None) -> str:
    """Return a supported voice name, falling back to the default with a warning."""
    candidate = (voice or "").strip().lower()
    if candidate in NARA_VOICES:
        return candidate
    if candidate:
        logger.warning("Unknown voice %r; falling back to %r", voice, DEFAULT_VOICE)
    return DEFAULT_VOICE


def cleanup_outputs(
    directory: Path,
    retention_hours: int,
    *,
    pattern: str = "tts_*.wav",
    now: float | None = None,
) -> list[Path]:
    """Delete generated WAVs older than `retention_hours`; return removed paths."""
    directory = Path(directory)
    if not directory.exists():
        return []

    cutoff = (now if now is not None else time.time()) - retention_hours * 3600
    removed: list[Path] = []
    for path in directory.glob(pattern):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed.append(path)
        except OSError as exc:  # pragma: no cover - filesystem race
            logger.warning("Could not remove old output %s: %s", path, exc)
    if removed:
        logger.info("Removed %d expired TTS output(s)", len(removed))
    return removed


def _creation_flags() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _utf8_env(model_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(model_dir) + os.pathsep + env.get("PYTHONPATH", "")
    return env


class TTSEngine:
    """Routes synthesis to Nara Mini (CPU) or Howard (GPU, opt-in)."""

    def __init__(
        self,
        nara_dir: Path | None = None,
        howard_dir: Path | None = None,
        howard_enabled: bool | None = None,
        timeout_seconds: int = 600,
    ) -> None:
        self.nara_dir = Path(nara_dir or settings.nara_mini_dir)
        self.howard_dir = Path(howard_dir or settings.howard_dir)
        self.howard_enabled = (
            settings.howard_enabled if howard_enabled is None else howard_enabled
        )
        self.timeout_seconds = timeout_seconds
        self._howard_pipeline: Any = None
        self._lock = threading.RLock()

    # -------------------------------------------------------------- readiness

    @property
    def nara_script(self) -> Path:
        return self.nara_dir / "synthesize.py"

    def nara_voice_dir(self, voice: str) -> Path:
        return self.nara_dir / "onnx" / voice

    def required_nara_files(self, voice: str) -> tuple[Path, ...]:
        voice_dir = self.nara_voice_dir(voice)
        return (
            self.nara_script,
            voice_dir / "encoder.onnx",
            voice_dir / "decoder.onnx",
            voice_dir / "voice.json",
        )

    def missing_nara_files(self, voice: str = DEFAULT_VOICE) -> list[Path]:
        return [path for path in self.required_nara_files(voice) if not path.exists()]

    def is_nara_ready(self, voice: str = DEFAULT_VOICE) -> bool:
        return not self.missing_nara_files(resolve_voice(voice))

    def is_howard_available(self) -> bool:
        """True when Howard is enabled and its weights are present on disk."""
        if not self.howard_enabled:
            return False
        return any(self.howard_dir.glob("*.safetensors"))

    def engine_info(self) -> dict[str, Any]:
        return {
            "nara_ready": self.is_nara_ready(),
            "howard_available": self.is_howard_available(),
            "howard_loaded": self._howard_pipeline is not None,
            "voices": list(NARA_VOICES),
        }

    # ------------------------------------------------------------- synthesis

    def synthesize(
        self,
        text: str,
        voice: str,
        output_path: Path,
        engine: str = "nara-mini",
    ) -> TTSResult:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Text cannot be empty.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_voice = resolve_voice(voice)

        if engine == "nara-mini":
            return self._synthesize_nara(cleaned, resolved_voice, output_path)
        if engine == "howard-gpu":
            return self._synthesize_howard(cleaned, output_path)
        raise TTSError(f"Unknown TTS engine '{engine}'.")

    # ------------------------------------------------------------- nara-mini

    def _nara_threads(self) -> int:
        return max(2, settings.resolved_cpu_threads // 2)

    def _synthesize_nara(
        self, text: str, voice: str, output_path: Path
    ) -> TTSResult:
        missing = self.missing_nara_files(voice)
        if missing:
            listing = ", ".join(
                str(path.relative_to(self.nara_dir)) for path in missing
            )
            raise TTSModelNotReady(
                f"Nara Mini v1 is not installed in {self.nara_dir} for voice "
                f"'{voice}'. Missing: {listing}. Place the model files there "
                "(see docs/architecture.md)."
            )

        output_path.unlink(missing_ok=True)
        cmd = [
            sys.executable,
            str(self.nara_script),
            "--voice",
            voice,
            "--text",
            text,
            "--output",
            str(output_path),
            "--model-dir",
            str(self.nara_dir / "onnx"),
            "--threads",
            str(self._nara_threads()),
        ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.nara_dir),
                env=_utf8_env(self.nara_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                creationflags=_creation_flags(),
            )
        except subprocess.TimeoutExpired as exc:
            output_path.unlink(missing_ok=True)
            raise TTSExecutionError(
                f"Nara Mini timed out after {self.timeout_seconds}s."
            ) from exc
        except OSError as exc:
            output_path.unlink(missing_ok=True)
            raise TTSExecutionError(f"Could not start Nara Mini: {exc}") from exc

        if proc.returncode != 0 or not output_path.exists():
            output_path.unlink(missing_ok=True)
            detail = (proc.stderr or proc.stdout or "unknown error").strip()
            logger.warning(
                "Nara Mini failed (exit %s): %s", proc.returncode, detail[-4000:]
            )
            summary = summarize_process_error(
                proc.stderr, proc.stdout, fallback="unknown error"
            )
            raise TTSExecutionError(f"Nara Mini failed: {summary}")

        if output_path.stat().st_size == 0:
            output_path.unlink(missing_ok=True)
            raise TTSExecutionError("Nara Mini produced an empty WAV file.")

        return TTSResult(
            path=output_path,
            engine="nara-mini",
            voice=voice,
            duration_seconds=self._wav_duration(output_path),
        )

    @staticmethod
    def _wav_duration(path: Path) -> float | None:
        try:
            info = sf.info(str(path))
            return round(info.frames / info.samplerate, 2) if info.samplerate else None
        except Exception:
            return None

    # ---------------------------------------------------------------- howard

    def _synthesize_howard(self, text: str, output_path: Path) -> TTSResult:
        if not self.howard_enabled:
            raise TTSModelNotReady(
                "Howard-0.6B is disabled. Set HOWARD_ENABLED=1 and download the "
                "model to models/howard-0.6b to enable the optional GPU voice."
            )
        if not self.is_howard_available():
            raise TTSModelNotReady(
                f"Howard-0.6B weights were not found in {self.howard_dir}. "
                "Download them with 'python setup_models.py --include-howard'."
            )

        gpu = get_gpu_info()
        if not gpu.available:
            raise TTSModelNotReady(
                "Howard-0.6B requires a CUDA GPU. Install a CUDA PyTorch build "
                "or use the default Nara Mini voices."
            )
        if gpu.free_vram_gb < settings.min_free_vram_gb_for_gpu_tts:
            raise TTSModelNotReady(
                f"Howard-0.6B needs at least "
                f"{settings.min_free_vram_gb_for_gpu_tts:.1f} GB free VRAM; only "
                f"{gpu.free_vram_gb:.1f} GB is free. Free VRAM first (unload the "
                "translation model) or use a Nara Mini voice."
            )

        pipeline = self._load_howard()
        try:
            raw = pipeline(text)
        except Exception as exc:
            raise TTSExecutionError(f"Howard-0.6B synthesis failed: {exc}") from exc

        audio, sample_rate = self._extract_howard_audio(raw)
        if audio.size == 0:
            raise TTSExecutionError("Howard-0.6B produced no audio samples.")

        try:
            sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            raise TTSExecutionError(f"Could not write Howard audio: {exc}") from exc

        return TTSResult(
            path=output_path,
            engine="howard-gpu",
            voice="howard",
            duration_seconds=round(audio.size / sample_rate, 2),
        )

    def _load_howard(self) -> Any:
        with self._lock:
            if self._howard_pipeline is not None:
                return self._howard_pipeline

            try:
                import torch
                from transformers import pipeline
            except Exception as exc:
                raise TTSModelNotReady(
                    "Howard-0.6B needs CUDA PyTorch and Transformers: "
                    f"'pip install -r requirements-mt.txt'. ({exc})"
                ) from exc

            if not torch.cuda.is_available():
                raise TTSModelNotReady(
                    "Howard-0.6B requires a CUDA GPU; none is available."
                )

            try:
                pipe = pipeline(
                    "text-to-speech",
                    model=str(self.howard_dir),
                    device=0,
                )
            except Exception as exc:
                raise TTSModelNotReady(
                    "Howard-0.6B could not be loaded with transformers' "
                    f"text-to-speech pipeline (support is experimental): {exc}"
                ) from exc

            self._howard_pipeline = pipe
            logger.info("Loaded Howard-0.6B GPU pipeline from %s", self.howard_dir)
            return pipe

    @staticmethod
    def _extract_howard_audio(raw: Any) -> tuple[np.ndarray, int]:
        payload = raw
        if isinstance(raw, list) and raw:
            payload = raw[0]

        if isinstance(payload, dict):
            audio = payload.get("audio")
            sample_rate = int(payload.get("sampling_rate", 24_000))
        else:
            audio = payload
            sample_rate = 24_000

        if audio is None:
            raise TTSExecutionError("Howard-0.6B returned no 'audio' field.")

        if isinstance(audio, list):
            audio = np.asarray(audio, dtype=np.float32)
        else:
            try:
                import torch
            except ImportError:  # pragma: no cover - torch is loaded by Howard
                torch = None  # type: ignore[assignment]
            if torch is not None and isinstance(audio, torch.Tensor):
                audio = audio.detach().cpu().float().numpy()

        array = np.asarray(audio, dtype=np.float32).reshape(-1)
        return array, sample_rate

    # ---------------------------------------------------------------- unload

    def unload_gpu_tts(self) -> None:
        """Drop the Howard pipeline and return its VRAM to the driver."""
        with self._lock:
            was_loaded = self._howard_pipeline is not None
            self._howard_pipeline = None

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            if was_loaded:
                logger.info("Howard-0.6B unloaded")


tts_engine = TTSEngine()
