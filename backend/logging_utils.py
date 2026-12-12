"""Logging setup that is safe for Burmese Unicode on Windows consoles."""

from __future__ import annotations

import contextlib
import logging
import sys
from typing import Final

LOG_FORMAT: Final = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT: Final = "%Y-%m-%d %H:%M:%S"


def _reconfigure_streams() -> None:
    """Force UTF-8 on Windows so Burmese text never crashes cp1252 pipes."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")


def configure_logging(level: str = "info") -> None:
    """Configure root logging once, without duplicating handlers."""
    _reconfigure_streams()

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()

    if not root.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        root.addHandler(handler)

    root.setLevel(numeric_level)
    logging.captureWarnings(True)

    # Uvicorn and httpx install their own loggers; keep them aligned with ours.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).setLevel(numeric_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
