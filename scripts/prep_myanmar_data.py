"""Prepare Myanmar training data from staged edits and raw audio.

Pipeline (Stage 1):
  1. Slice raw audio (MRTV news, radio, custom recordings) from the input
     directory into 5-15 s clips under ``data/myanmar_sar/audio/``.
  2. Auto-transcribe each clip with the existing Nara SAR model and write
     ``data/myanmar_sar/transcripts.jsonl``.
  3. Export a manual-clean review list (``data/staging/review.jsonl``) from
     the staged UI edits (``data/staging/edits.jsonl``). Existing review
     files are never overwritten, so manual edits survive re-runs.
  4. Emit the final STS pairs (``data/myanmar_sts/pairs.jsonl``) from the
     review list when present, otherwise from the deduplicated staging file.

Deduplication is timestamp based and shared with the app's staging module:
one row per (task, source); later saves win. ``--dry-run`` prints the plan
and writes nothing. All outputs live under ``data/`` (gitignored).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf
from backend.training_data import dedupe_edits, load_jsonl, now_iso, write_jsonl

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}

TranscribeFn = Callable[[Path], str]


def segment_bounds(
    total_samples: int,
    sample_rate: int,
    *,
    min_seconds: float = 5.0,
    max_seconds: float = 15.0,
) -> list[tuple[int, int]]:
    """Split ``total_samples`` into clip bounds inside the duration window.

    Clips are at most ``max_seconds`` long; a trailing remainder shorter
    than ``min_seconds`` is merged into the last clip instead of dropped.
    Audio shorter than ``min_seconds`` yields no segments.
    """
    min_samples = int(min_seconds * sample_rate)
    max_samples = int(max_seconds * sample_rate)
    if total_samples < min_samples or max_samples <= 0:
        return []
    bounds: list[tuple[int, int]] = []
    start = 0
    while total_samples - start >= min_samples:
        end = min(start + max_samples, total_samples)
        if 0 < total_samples - end < min_samples:
            end = total_samples
        bounds.append((start, end))
        start = end
    return bounds


def slice_wav(
    source: Path,
    out_dir: Path,
    *,
    min_seconds: float = 5.0,
    max_seconds: float = 15.0,
) -> list[Path]:
    """Slice one audio file into WAV clips inside ``out_dir``."""
    audio, rate = sf.read(source, always_2d=True, dtype="float32")
    mono = audio.mean(axis=1)
    bounds = segment_bounds(
        len(mono), rate, min_seconds=min_seconds, max_seconds=max_seconds
    )
    if not bounds:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for index, (start, end) in enumerate(bounds, start=1):
        clip_path = out_dir / f"{source.stem}_part{index:03d}.wav"
        sf.write(clip_path, mono[start:end], rate)
        written.append(clip_path)
    return written


def _skip_transcribe(clip: Path) -> str:
    """Transcription stand-in for --no-transcribe (slice-only runs)."""
    return ""


def _default_transcribe(clip: Path) -> str:
    """Transcribe a clip with the configured Nara SAR engine (lazy import)."""
    from backend.config import settings
    from backend.engines.asr_engine import NaraSarASREngine

    engine = NaraSarASREngine(
        settings.nara_sar_dir, threads=settings.resolved_cpu_threads
    )
    return engine.transcribe(clip).text


def prepare_edit_pairs(data_dir: Path, *, dry_run: bool) -> int:
    """Export the review list and final STS pairs; return the pair count."""
    staging_path = data_dir / "staging" / "edits.jsonl"
    review_path = data_dir / "staging" / "review.jsonl"
    pairs_path = data_dir / "myanmar_sts" / "pairs.jsonl"
    staged = dedupe_edits(load_jsonl(staging_path))
    final = dedupe_edits(load_jsonl(review_path)) if review_path.is_file() else staged
    if not dry_run:
        if not review_path.is_file():
            write_jsonl(review_path, staged)
        write_jsonl(pairs_path, final)
    return len(final)


def prepare_audio_pairs(
    input_dir: Path,
    data_dir: Path,
    *,
    min_seconds: float,
    max_seconds: float,
    transcribe_fn: TranscribeFn,
    dry_run: bool,
) -> int:
    """Slice raw audio and auto-transcribe clips; return the clip count."""
    audio_dir = data_dir / "myanmar_sar" / "audio"
    sources = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    ) if input_dir.is_dir() else []
    if dry_run:
        planned = 0
        for source in sources:
            info = sf.info(source)
            planned += len(
                segment_bounds(
                    info.frames,
                    info.samplerate,
                    min_seconds=min_seconds,
                    max_seconds=max_seconds,
                )
            )
        return planned

    clips: list[Path] = []
    for source in sources:
        clips.extend(
            slice_wav(
                source,
                audio_dir,
                min_seconds=min_seconds,
                max_seconds=max_seconds,
            )
        )
    transcripts_path = data_dir / "myanmar_sar" / "transcripts.jsonl"
    rows_by_audio = {row.get("audio", ""): row for row in load_jsonl(transcripts_path)}
    for clip in clips:
        transcript = transcribe_fn(clip).strip()
        if not transcript:
            continue
        rows_by_audio[clip.name] = {
            "audio": clip.name,
            "source": transcript,
            "task": "sar",
            "timestamp": now_iso(),
        }
    write_jsonl(transcripts_path, [rows_by_audio[name] for name in sorted(rows_by_audio)])
    return len(clips)


def run_prep(
    *,
    data_dir: Path,
    input_dir: Path,
    min_seconds: float = 5.0,
    max_seconds: float = 15.0,
    transcribe_fn: TranscribeFn | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the full Stage 1 preparation pipeline and return a summary."""
    edit_pairs = prepare_edit_pairs(data_dir, dry_run=dry_run)
    audio_clips = prepare_audio_pairs(
        input_dir,
        data_dir,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        transcribe_fn=transcribe_fn or _default_transcribe,
        dry_run=dry_run,
    )
    return {
        "dry_run": dry_run,
        "edit_pairs": edit_pairs,
        "audio_clips": audio_clips,
        "data_dir": str(data_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Myanmar training data: slice raw audio into 5-15 s "
            "clips, auto-transcribe them, and build deduplicated STS pairs "
            "from staged UI edits."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Training data directory (default: data/).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Raw audio directory (default: <data-dir>/raw).",
    )
    parser.add_argument("--min-seconds", type=float, default=5.0)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument(
        "--no-transcribe",
        action="store_true",
        help="Slice audio only; skip auto-transcription.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without writing any files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    input_dir = (args.input_dir or data_dir / "raw").resolve()
    transcribe_fn: TranscribeFn = (
        _skip_transcribe if args.no_transcribe else _default_transcribe
    )
    summary = run_prep(
        data_dir=data_dir,
        input_dir=input_dir,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
        transcribe_fn=transcribe_fn,
        dry_run=args.dry_run,
    )
    prefix = "Dry run: " if summary["dry_run"] else ""
    print(f"{prefix}edit pairs (STS): {summary['edit_pairs']}")
    print(f"{prefix}audio clips (SAR): {summary['audio_clips']}")
    print(f"Data directory: {summary['data_dir']}")
    if not summary["dry_run"]:
        print("Review list:  data/staging/review.jsonl (manual clean step)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
