"""Startup and telemetry preflight checks.

These helpers never raise: a missing model or an unreadable disk must produce a
clear warning, not prevent the server (or a test) from starting.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import ROOT_DIR

logger = logging.getLogger("nara_hy.preflight")

MODEL_HINT = "Run 'python setup_models.py' to download the models."


@dataclass(frozen=True)
class DiskCheck:
    """Free-space snapshot for the project directory."""

    path: Path
    free_gb: float
    total_gb: float
    minimum_gb: float

    @property
    def ok(self) -> bool:
        return self.free_gb >= self.minimum_gb

    @property
    def detail(self) -> str:
        return (
            f"{self.free_gb:.1f} GB free of {self.total_gb:.1f} GB "
            f"(minimum {self.minimum_gb:.1f} GB)"
        )


def _call(obj: Any, name: str, default: Any) -> Any:
    """Call an engine method if present, swallowing probe failures."""
    method = getattr(obj, name, None)
    if not callable(method):
        return default
    try:
        return method()
    except Exception:  # pragma: no cover - defensive
        return default


def check_disk_space(path: Path = ROOT_DIR, minimum_gb: float = 2.0) -> DiskCheck:
    """Measure free space on the nearest existing ancestor of ``path``."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent

    usage = shutil.disk_usage(probe)
    free_gb = round(usage.free / (1024**3), 1)
    total_gb = round(usage.total / (1024**3), 1)
    return DiskCheck(
        path=probe,
        free_gb=free_gb,
        total_gb=total_gb,
        minimum_gb=float(minimum_gb),
    )


def collect_warnings(
    asr: Any,
    mt: Any,
    tts: Any,
    *,
    minimum_free_gb: float = 2.0,
    root: Path = ROOT_DIR,
) -> list[str]:
    """Return human-readable warnings for unready models or low disk space."""
    warnings: list[str] = []

    if not _call(asr, "is_ready", False):
        warnings.append(f"Nara SAR (STT) is not ready. {MODEL_HINT}")

    mt_available = _call(mt, "resolve_backend", "unavailable")
    if not _call(mt, "is_loaded", False) and mt_available == "unavailable":
        warnings.append(f"Hy-MT3 (translation) is not available. {MODEL_HINT}")

    if not _call(tts, "is_nara_ready", False):
        warnings.append(f"Nara Mini (TTS) is not ready. {MODEL_HINT}")

    disk = check_disk_space(root, minimum_free_gb)
    if not disk.ok:
        warnings.append(
            f"Low disk space on {disk.path}: {disk.detail}. "
            "Downloads or synthesis may fail."
        )

    return warnings


def log_startup_report(
    asr: Any,
    mt: Any,
    tts: Any,
    *,
    minimum_free_gb: float = 2.0,
    root: Path = ROOT_DIR,
) -> list[str]:
    """Log model and disk readiness once at server startup."""
    warnings = collect_warnings(
        asr, mt, tts, minimum_free_gb=minimum_free_gb, root=root
    )

    if warnings:
        for warning in warnings:
            logger.warning("Startup check: %s", warning)
    else:
        logger.info("Startup check: all required models and disk space are ready")

    howard = _call(tts, "is_howard_available", False)
    if howard:
        logger.info("Startup check: Howard-0.6B weights found (optional GPU voice)")

    return warnings
