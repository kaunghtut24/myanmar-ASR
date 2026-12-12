"""Path containment helpers.

Every user-controlled filename that is joined onto a directory must go through
:func:`safe_join` (or an equivalent resolved-parent check) so a crafted name
can never escape the intended root.
"""

from __future__ import annotations

from pathlib import Path


class PathContainmentError(ValueError):
    """Raised when a joined path would escape its root directory."""


def is_within(root: Path, candidate: Path) -> bool:
    """Return True when ``candidate`` resolves inside ``root`` (or equals it)."""
    root = Path(root).resolve()
    candidate = Path(candidate).resolve()
    return candidate == root or root in candidate.parents


def safe_join(root: Path, *parts: str) -> Path:
    """Join ``parts`` onto ``root`` and guarantee the result stays inside.

    Symlinks and ``..`` segments are resolved before the check, so both
    traversal names and symlinked escapes are rejected.
    """
    root = Path(root).resolve()
    candidate = root.joinpath(*parts).resolve()
    if candidate != root and root not in candidate.parents:
        raise PathContainmentError(f"Path escapes {root}: {candidate}")
    return candidate


def safe_file(root: Path, *parts: str) -> Path | None:
    """Return a contained regular file, or ``None`` when it is absent/unsafe."""
    try:
        candidate = safe_join(root, *parts)
    except (OSError, PathContainmentError):
        return None
    return candidate if candidate.is_file() else None
