"""Adapter for YeeNyunn/nara-sar, a CPU ONNX CTC speech recognizer.

The model ships its own `transcribe.py` runner (there is no transformers
pipeline for it), so this engine invokes that runner in a subprocess with
UTF-8 enforced on Windows and parses its JSON output.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from backend.config import settings
from backend.engines.process_utils import summarize_process_error

logger = logging.getLogger("nara_hy.asr")


class ASRError(Exception):
    """Base class for ASR failures that are safe to surface to the UI."""


class ASRModelNotReady(ASRError):
    """Required Nara SAR files are missing."""


class ASRExecutionError(ASRError):
    """The runner failed, timed out, or returned unreadable output."""


@dataclass(frozen=True)
class ASRResult:
    """Normalized transcription output."""

    text: str
    duration_seconds: float | None = None
    elapsed_seconds: float | None = None
    backend: str = "onnx"
    precision: str = "int8"


class NaraSarASREngine:
    """Runs the bundled nara-sar `transcribe.py` on multi-threaded CPU."""

    def __init__(
        self,
        model_dir: Path | None = None,
        threads: int | None = None,
        timeout_seconds: int = 600,
    ) -> None:
        self.model_dir: Path = Path(model_dir or settings.nara_sar_dir)
        self.script_path: Path = self.model_dir / "transcribe.py"
        self.threads = threads
        self.timeout_seconds = timeout_seconds

    @property
    def effective_threads(self) -> int:
        return self.threads if self.threads is not None else settings.resolved_cpu_threads

    @property
    def _is_onnx_export(self) -> bool:
        # A fine-tuned Stage 2 export (model.onnx + vocab) without the
        # upstream transcribe.py runner takes the direct ONNX path.
        return (self.model_dir / "model.onnx").is_file() and not self.script_path.exists()

    def _onnx_engine(self):
        if getattr(self, "_onnx", None) is None:
            from backend.engines.onnx_ctc_asr import OnnxCtcASREngine

            self._onnx = OnnxCtcASREngine(self.model_dir)
        return self._onnx

    def required_files(self, precision: str = "int8") -> tuple[Path, ...]:
        acoustic = "acoustic.onnx" if precision == "int8" else "acoustic-fp32.onnx"
        return (
            self.script_path,
            self.model_dir / "sar.json",
            self.model_dir / "tokenizer.model",
            self.model_dir / "language.lm",
            self.model_dir / "onnx" / acoustic,
        )

    def missing_files(self, precision: str = "int8") -> list[Path]:
        if self._is_onnx_export:
            return self._onnx_engine().missing_files()
        return [path for path in self.required_files(precision) if not path.exists()]

    def is_ready(self, precision: str = "int8") -> bool:
        return not self.missing_files(precision)

    def _build_command(self, wav_path: Path, precision: str, use_json: bool) -> list[str]:
        cmd = [
            sys.executable,
            str(self.script_path),
            "--audio",
            str(wav_path),
            "--model-dir",
            str(self.model_dir),
            "--precision",
            precision,
            "--threads",
            str(self.effective_threads),
        ]
        if use_json:
            cmd.append("--json")
        return cmd

    def _run(self, wav_path: Path, precision: str, use_json: bool) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(self.model_dir) + os.pathsep + env.get("PYTHONPATH", "")

        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            return subprocess.run(
                self._build_command(wav_path, precision, use_json),
                cwd=str(self.model_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                creationflags=creationflags,
            )
        except subprocess.TimeoutExpired as exc:
            raise ASRExecutionError(
                f"Nara SAR timed out after {self.timeout_seconds}s. "
                "Try a shorter recording or fewer CPU threads."
            ) from exc
        except OSError as exc:
            raise ASRExecutionError(f"Could not start Nara SAR: {exc}") from exc

    @staticmethod
    def _parse_output(raw: str, precision: str) -> ASRResult:
        raw = raw.strip()
        if not raw:
            raise ASRExecutionError("Nara SAR returned no output.")

        payload: dict | None = None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            # Some runners print warnings before the JSON line; try the last line.
            for line in reversed(raw.splitlines()):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    payload = parsed
                    break

        if payload is None:
            return ASRResult(text=raw, precision=precision)

        text = payload.get("text") or payload.get("transcript") or ""
        audio_seconds = payload.get("audio_seconds")
        elapsed = payload.get("elapsed_seconds")
        return ASRResult(
            text=str(text).strip(),
            duration_seconds=float(audio_seconds) if audio_seconds is not None else None,
            elapsed_seconds=float(elapsed) if elapsed is not None else None,
            backend=str(payload.get("backend") or "onnx"),
            precision=str(payload.get("precision") or precision),
        )

    def transcribe(self, wav_path: Path, precision: str = "int8") -> ASRResult:
        """Transcribe a normalized 16 kHz mono WAV file."""
        wav_path = Path(wav_path)
        if not wav_path.exists():
            raise ASRError(f"Audio file not found: {wav_path.name}")

        if self._is_onnx_export:
            return self._onnx_engine().transcribe(wav_path)

        if precision not in {"int8", "fp32"}:
            raise ASRError("ASR precision must be 'int8' or 'fp32'.")

        missing = self.missing_files(precision)
        if missing:
            listing = ", ".join(str(path.relative_to(self.model_dir)) for path in missing)
            raise ASRModelNotReady(
                f"Nara SAR is not installed in {self.model_dir}. Missing: {listing}. "
                "Place the model files there (see docs/architecture.md)."
            )

        proc = self._run(wav_path, precision, use_json=True)

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "unknown error").strip()
            # Older runner revisions may not support --json; retry once.
            if "unrecognized argument" in detail.lower() and "--json" in detail:
                proc = self._run(wav_path, precision, use_json=False)
                if proc.returncode == 0:
                    return self._parse_output(proc.stdout, precision)
                detail = (proc.stderr or proc.stdout or detail).strip()
            logger.warning("Nara SAR failed (exit %s): %s", proc.returncode, detail[-4000:])
            summary = summarize_process_error(
                proc.stderr, proc.stdout, fallback="unknown error"
            )
            raise ASRExecutionError(f"Nara SAR failed: {summary}")

        return self._parse_output(proc.stdout, precision)


def _default_asr_model_dir() -> Path:
    """Prefer a verified fine-tuned ONNX export, else the upstream model."""
    finetuned = settings.nara_sar_finetuned_dir
    if (finetuned / "model.onnx").is_file():
        return finetuned
    return settings.nara_sar_dir


asr_engine = NaraSarASREngine(model_dir=_default_asr_model_dir())
