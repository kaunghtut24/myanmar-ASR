from __future__ import annotations

import json
from pathlib import Path

import backend.app as app_module
import numpy as np
import pytest
import soundfile as sf
from backend import training_data


def write_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> Path:
    samples = np.zeros(int(seconds * rate), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, rate)
    return path


def point_training_data_at(monkeypatch, data_dir: Path) -> None:
    updated = app_module.settings.model_copy(
        update={"training_data_dir": data_dir}
    )
    monkeypatch.setattr(app_module, "settings", updated)


# --------------------------------------------------------------- dedupe


def test_dedupe_collapses_exact_duplicate_pair():
    rows = training_data.dedupe_edits(
        [
            {"source": "မင်္ဂလာပါ", "target": "Hello", "task": "sts",
             "timestamp": "2026-01-01T00:00:00+00:00"},
            {"source": "မင်္ဂလာပါ", "target": "Hello", "task": "sts",
             "timestamp": "2026-01-02T00:00:00+00:00"},
        ]
    )

    assert len(rows) == 1
    assert rows[0]["target"] == "Hello"


def test_dedupe_same_source_keeps_latest_target():
    rows = training_data.dedupe_edits(
        [
            {"source": "A", "target": "old", "task": "sts",
             "timestamp": "2026-01-01T00:00:00+00:00"},
            {"source": "A", "target": "new", "task": "sts",
             "timestamp": "2026-01-03T00:00:00+00:00"},
            {"source": "A", "target": "middle", "task": "sts",
             "timestamp": "2026-01-02T00:00:00+00:00"},
            {"source": "B", "target": "bee", "task": "sts",
             "timestamp": "2026-01-04T00:00:00+00:00"},
        ]
    )

    assert [row["source"] for row in rows] == ["A", "B"]
    assert rows[0]["target"] == "new"


def test_dedupe_drops_empty_rows_and_separates_tasks():
    rows = training_data.dedupe_edits(
        [
            {"source": "  ", "target": "x", "timestamp": "2026-01-01T00:00:00+00:00"},
            {"source": "A", "target": "", "timestamp": "2026-01-01T00:00:00+00:00"},
            {"source": "A", "target": "text pair", "task": "sts",
             "timestamp": "2026-01-01T00:00:00+00:00"},
            {"source": "A", "target": "audio transcript", "task": "sar",
             "timestamp": "2026-01-01T00:00:00+00:00"},
        ]
    )

    assert len(rows) == 2
    assert {row["task"] for row in rows} == {"sar", "sts"}


# ------------------------------------------------------------ stage_edit


def test_stage_edit_writes_deduped_jsonl(tmp_path):
    data_dir = tmp_path / "data"

    first = training_data.stage_edit(
        data_dir, source="မင်္ဂလာပါ", target="Hello", task="sts",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    second = training_data.stage_edit(
        data_dir, source="မင်္ဂလာပါ", target="Hello!", task="sts",
        timestamp="2026-01-02T00:00:00+00:00",
    )

    assert first["records"] == 1
    assert second["records"] == 1
    rows = training_data.load_jsonl(first["path"])
    assert rows == [
        {
            "source": "မင်္ဂလာပါ",
            "target": "Hello!",
            "task": "sts",
            "timestamp": "2026-01-02T00:00:00+00:00",
        }
    ]


def test_stage_edit_rejects_empty_and_unknown_task(tmp_path):
    with pytest.raises(ValueError):
        training_data.stage_edit(tmp_path, source=" ", target="x")
    with pytest.raises(ValueError):
        training_data.stage_edit(tmp_path, source="x", target="y", task="mt")


# ------------------------------------------------------- stage_recording


def test_stage_recording_copies_audio_and_appends_row(tmp_path):
    source = write_wav(tmp_path / "in" / "mic.wav", seconds=2.0)
    data_dir = tmp_path / "data"

    staged = training_data.stage_recording(
        data_dir, "sar", source, source="မင်္ဂလာပါ",
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert staged.parent == data_dir / "myanmar_sar" / "audio"
    assert staged.is_file()
    assert staged.name.endswith("_mic.wav")
    rows = training_data.load_jsonl(data_dir / "myanmar_sar" / "transcripts.jsonl")
    assert rows == [
        {
            "audio": staged.name,
            "source": "မင်္ဂလာပါ",
            "task": "sar",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
    ]


def test_stage_recording_rejects_missing_audio(tmp_path):
    with pytest.raises(ValueError):
        training_data.stage_recording(
            tmp_path, "sar", tmp_path / "missing.wav", source="x"
        )


# ------------------------------------------------------------------- API


def test_stage_edit_endpoint(api_client, tmp_path, monkeypatch):
    client, _, _ = api_client
    point_training_data_at(monkeypatch, tmp_path / "data")

    response = client.post(
        "/api/training/stage-edit",
        json={"source": " မင်္ဂလာပါ ", "target": "Hello", "task": "sts"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "staged"
    assert body["records"] == 1
    assert body["path"].replace("\\", "/").endswith("data/staging/edits.jsonl")
    staged = tmp_path / "data" / "staging" / "edits.jsonl"
    rows = training_data.load_jsonl(staged)
    assert rows[0]["source"] == "မင်္ဂလာပါ"

    again = client.post(
        "/api/training/stage-edit",
        json={"source": "မင်္ဂလာပါ", "target": "Hello again", "task": "sts"},
    )
    assert again.json()["records"] == 1
    assert training_data.load_jsonl(staged)[0]["target"] == "Hello again"


def test_stage_edit_endpoint_validates_input(api_client, tmp_path, monkeypatch):
    client, _, _ = api_client
    point_training_data_at(monkeypatch, tmp_path / "data")

    response = client.post(
        "/api/training/stage-edit",
        json={"source": "   ", "target": "Hello"},
    )

    assert response.status_code == 422


def test_asr_stage_flag_exports_recording(api_client, wav_bytes, tmp_path, monkeypatch):
    client, _, _ = api_client
    point_training_data_at(monkeypatch, tmp_path / "data")

    response = client.post(
        "/api/asr",
        files={"file": ("mic.wav", wav_bytes(1.0), "audio/wav")},
        data={"stage": "1"},
    )

    assert response.status_code == 200
    audio_dir = tmp_path / "data" / "myanmar_sar" / "audio"
    staged = list(audio_dir.glob("*.wav"))
    assert len(staged) == 1
    rows = training_data.load_jsonl(tmp_path / "data" / "myanmar_sar" / "transcripts.jsonl")
    assert rows[0]["audio"] == staged[0].name
    assert rows[0]["source"] == "မင်္ဂလာပါ"
    assert rows[0]["task"] == "sar"


def test_asr_without_stage_flag_exports_nothing(api_client, wav_bytes, tmp_path, monkeypatch):
    client, _, _ = api_client
    point_training_data_at(monkeypatch, tmp_path / "data")

    response = client.post(
        "/api/asr",
        files={"file": ("mic.wav", wav_bytes(1.0), "audio/wav")},
    )

    assert response.status_code == 200
    assert not (tmp_path / "data").exists()


def test_tts_stage_flag_exports_speech(api_client, tmp_path, monkeypatch):
    client, _, _ = api_client
    point_training_data_at(monkeypatch, tmp_path / "data")

    response = client.post(
        "/api/tts",
        json={"text": "မင်္ဂလာပါ", "voice": "shoon", "engine": "nara-mini", "stage": True},
    )

    assert response.status_code == 200
    audio_dir = tmp_path / "data" / "myanmar_sts" / "audio"
    assert len(list(audio_dir.glob("*.wav"))) == 1
    rows = training_data.load_jsonl(tmp_path / "data" / "myanmar_sts" / "transcripts.jsonl")
    assert rows[0]["source"] == "မင်္ဂလာပါ"
    assert rows[0]["task"] == "sts"


def test_staged_jsonl_is_valid_utf8_json(tmp_path):
    training_data.stage_edit(tmp_path, source="မင်္ဂလာပါ “မင်္ဂလာပါ”", target="Hello", task="sts")

    lines = training_data.staging_edits_path(tmp_path).read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["source"] == "မင်္ဂလာပါ “မင်္ဂလာပါ”"
