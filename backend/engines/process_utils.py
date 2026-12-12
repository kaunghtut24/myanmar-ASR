"""Cheap subprocess error summarization.

Model runners are external scripts: a failure often prints a full Python
traceback to stderr. Sending that back to the browser leaks local paths and
internals, so engines log the full text and return only the final error line.
"""

from __future__ import annotations

MAX_DETAIL_CHARS = 500
_TRACEBACK_PREFIXES = (
    "Traceback (most recent call last)",
    "During handling of the above exception",
    "The above exception was the direct cause",
)


def summarize_process_error(
    stderr: str | None,
    stdout: str | None,
    *,
    fallback: str = "the process failed",
) -> str:
    """Return a short, traceback-free description of a failed process.

    Prefers stderr, then stdout, and picks the last meaningful line (normally
    ``SomeError: message``). Traceback headers and frame lines are skipped.
    """
    raw = (stderr or "").strip() or (stdout or "").strip()
    if not raw:
        return fallback

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    chosen = ""
    for line in reversed(lines):
        if line.startswith(_TRACEBACK_PREFIXES):
            continue
        if line.startswith("File ") or line.startswith("^"):
            continue
        chosen = line
        break
    if not chosen:
        chosen = lines[-1]

    if len(chosen) > MAX_DETAIL_CHARS:
        chosen = chosen[: MAX_DETAIL_CHARS - 1] + "…"
    return chosen
