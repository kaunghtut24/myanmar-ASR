"""Staging of user-saved edits and recordings for Myanmar fine-tuning.

Saved UI edits and recorded audio land in JSONL staging files under the
training data directory (``data/`` by default, gitignored). Nothing here
trains a model: ``scripts/prep_myanmar_data.py`` reviews and deduplicates the
staged data and emits the final training sets. JSONL is used throughout so
Myanmar UTF-8 text, punctuation, quotes, and multi-line strings survive
without CSV escaping issues, and the files load directly with Hugging Face
datasets.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TASKS = ("sar", "sts")


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string (lexicographically sortable)."""
    return datetime.now(UTC).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file; missing files and malformed lines yield no rows."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as JSONL, creating parent directories atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp_path.replace(path)


def dedupe_edits(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse staged edits: one row per (task, source), latest wins.

    The exact same source + target pair saved twice collapses to one row;
    the same source saved later with an updated target replaces the earlier
    row (compared by ISO timestamp, so later saves win).
    """
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        source = str(record.get("source", "")).strip()
        target = str(record.get("target", "")).strip()
        if not source or not target:
            continue
        task = str(record.get("task") or "sts")
        row = {**record, "source": source, "target": target, "task": task}
        key = (task, source)
        existing = best.get(key)
        if existing is None or str(row.get("timestamp", "")) >= str(
            existing.get("timestamp", "")
        ):
            best[key] = row
    return sorted(best.values(), key=lambda row: str(row.get("timestamp", "")))


def staging_edits_path(data_dir: Path) -> Path:
    """Path of the staged-edit JSONL file under the training data dir."""
    return Path(data_dir) / "staging" / "edits.jsonl"


def stage_edit(
    data_dir: Path,
    *,
    source: str,
    target: str,
    task: str = "sts",
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Append one saved edit to staging and rewrite the file deduplicated.

    Returns ``{"path": Path, "records": int}`` where ``records`` is the number
    of rows after deduplication.
    """
    source = source.strip()
    target = target.strip()
    if not source or not target:
        raise ValueError("Both source and target text are required.")
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}.")
    path = staging_edits_path(Path(data_dir))
    records = load_jsonl(path)
    records.append(
        {
            "source": source,
            "target": target,
            "task": task,
            "timestamp": timestamp or now_iso(),
        }
    )
    deduped = dedupe_edits(records)
    write_jsonl(path, deduped)
    return {"path": path, "records": len(deduped)}


def stage_recording(
    data_dir: Path,
    task: str,
    audio_path: Path,
    *,
    source: str,
    target: str | None = None,
    timestamp: str | None = None,
) -> Path:
    """Copy a recording into the task audio dir and append its JSONL row.

    The row records the staged filename, the (transcribed or synthesized)
    text as ``source``, and the optional ``target`` text. Returns the staged
    audio path.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}.")
    source_path = Path(audio_path)
    if not source_path.is_file():
        raise ValueError(f"Audio file not found: {source_path}")
    task_dir = Path(data_dir) / f"myanmar_{task}"
    audio_dir = task_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    staged_name = f"{uuid.uuid4().hex[:10]}_{source_path.name}"
    staged_path = audio_dir / staged_name
    shutil.copyfile(source_path, staged_path)

    row: dict[str, Any] = {
        "audio": staged_name,
        "source": source.strip(),
        "task": task,
        "timestamp": timestamp or now_iso(),
    }
    if target and target.strip():
        row["target"] = target.strip()
    transcripts_path = task_dir / "transcripts.jsonl"
    rows = load_jsonl(transcripts_path)
    rows.append(row)
    write_jsonl(transcripts_path, rows)
    return staged_path
