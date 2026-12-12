from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from backend import training_data

PREP_PATH = Path(__file__).resolve().parent.parent / "scripts" / "prep_myanmar_data.py"


@pytest.fixture(scope="module")
def prep():
    spec = importlib.util.spec_from_file_location("prep_myanmar_data", PREP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_tone(path: Path, seconds: float, rate: int = 16000) -> Path:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    samples = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, rate)
    return path


def duration_of(path: Path) -> float:
    info = sf.info(path)
    return info.frames / info.samplerate


def seed_staging(data_dir: Path) -> None:
    training_data.stage_edit(
        data_dir, source="မင်္ဂလာပါ", target="Hello", task="sts",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    training_data.stage_edit(
        data_dir, source="မင်္ဂလာပါ", target="Hello!", task="sts",
        timestamp="2026-01-02T00:00:00+00:00",
    )
    training_data.stage_edit(
        data_dir, source="ကျေးဇူးတင်ပါတယ်", target="Thank you", task="sts",
        timestamp="2026-01-03T00:00:00+00:00",
    )


# ------------------------------------------------------------ segmentation


def test_segment_bounds_windows(prep):
    rate = 16000
    assert prep.segment_bounds(int(3 * rate), rate) == []
    assert prep.segment_bounds(int(20 * rate), rate) == [
        (0, 15 * rate),
        (15 * rate, 20 * rate),
    ]
    # A 16 s file would leave a 1 s remainder: merged into a single clip.
    assert prep.segment_bounds(int(16 * rate), rate) == [(0, 16 * rate)]


def test_slice_wav_writes_in_window_clips(prep, tmp_path):
    source = write_tone(tmp_path / "news.wav", seconds=20.0)

    clips = prep.slice_wav(source, tmp_path / "clips")

    assert [clip.name for clip in clips] == ["news_part001.wav", "news_part002.wav"]
    assert duration_of(clips[0]) == pytest.approx(15.0)
    assert duration_of(clips[1]) == pytest.approx(5.0)


def test_slice_wav_skips_too_short_audio(prep, tmp_path):
    source = write_tone(tmp_path / "blip.wav", seconds=2.0)

    assert prep.slice_wav(source, tmp_path / "clips") == []


# ------------------------------------------------------------------- prep


def test_run_prep_dry_run_writes_nothing(prep, tmp_path):
    data_dir = tmp_path / "data"
    seed_staging(data_dir)
    write_tone(data_dir / "raw" / "news.wav", seconds=20.0)

    summary = prep.run_prep(
        data_dir=data_dir,
        input_dir=data_dir / "raw",
        transcribe_fn=lambda clip: "မင်္ဂလာပါ",
        dry_run=True,
    )

    assert summary["edit_pairs"] == 2
    assert summary["audio_clips"] == 2
    assert not (data_dir / "staging" / "review.jsonl").exists()
    assert not (data_dir / "myanmar_sts" / "pairs.jsonl").exists()
    assert not (data_dir / "myanmar_sar" / "audio").exists()


def test_run_prep_builds_review_and_final_pairs(prep, tmp_path):
    data_dir = tmp_path / "data"
    seed_staging(data_dir)

    summary = prep.run_prep(
        data_dir=data_dir,
        input_dir=data_dir / "raw",
        transcribe_fn=lambda clip: "မင်္ဂလာပါ",
    )

    assert summary["edit_pairs"] == 2
    review = training_data.load_jsonl(data_dir / "staging" / "review.jsonl")
    final = training_data.load_jsonl(data_dir / "myanmar_sts" / "pairs.jsonl")
    assert review == final
    assert {row["source"] for row in final} == {"မင်္ဂလာပါ", "ကျေးဇူးတင်ပါတယ်"}
    hello = next(row for row in final if row["source"] == "မင်္ဂလာပါ")
    assert hello["target"] == "Hello!"


def test_run_prep_preserves_manual_review_edits(prep, tmp_path):
    data_dir = tmp_path / "data"
    seed_staging(data_dir)
    prep.run_prep(
        data_dir=data_dir,
        input_dir=data_dir / "raw",
        transcribe_fn=lambda clip: "",
    )
    review_path = data_dir / "staging" / "review.jsonl"
    rows = training_data.load_jsonl(review_path)
    rows[0]["target"] = "Manually cleaned"
    training_data.write_jsonl(review_path, rows)

    prep.run_prep(
        data_dir=data_dir,
        input_dir=data_dir / "raw",
        transcribe_fn=lambda clip: "",
    )

    final = training_data.load_jsonl(data_dir / "myanmar_sts" / "pairs.jsonl")
    assert final[0]["target"] == "Manually cleaned"
    assert training_data.load_jsonl(review_path)[0]["target"] == "Manually cleaned"


def test_run_prep_slices_and_transcribes_audio(prep, tmp_path):
    data_dir = tmp_path / "data"
    write_tone(data_dir / "raw" / "radio.wav", seconds=20.0)
    seen: list[str] = []

    def fake_transcribe(clip: Path) -> str:
        seen.append(clip.name)
        return "မင်္ဂလာပါ"

    summary = prep.run_prep(
        data_dir=data_dir,
        input_dir=data_dir / "raw",
        transcribe_fn=fake_transcribe,
    )

    assert summary["audio_clips"] == 2
    assert seen == ["radio_part001.wav", "radio_part002.wav"]
    rows = training_data.load_jsonl(data_dir / "myanmar_sar" / "transcripts.jsonl")
    assert [row["audio"] for row in rows] == seen
    assert {row["source"] for row in rows} == {"မင်္ဂလာပါ"}


def test_parse_args_defaults(prep):
    args = prep.parse_args([])
    assert args.data_dir == Path("data")
    assert args.input_dir is None
    assert args.min_seconds == 5.0
    assert args.max_seconds == 15.0
    assert args.dry_run is False
