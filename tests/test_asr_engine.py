from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from backend.engines.asr_engine import (
    ASRError,
    ASRExecutionError,
    ASRModelNotReady,
    NaraSarASREngine,
)

SUCCESS_SCRIPT = """
import json
print(json.dumps({
    "text": "မင်္ဂလာပါ ကမ္ဘာ",
    "audio_seconds": 1.25,
    "chunks": 1,
    "backend": "onnx",
    "precision": "int8",
    "elapsed_seconds": 0.5,
}, ensure_ascii=False))
"""


def build_model(tmp_path: Path, script: str = SUCCESS_SCRIPT) -> Path:
    model_dir = tmp_path / "nara-sar"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "transcribe.py").write_text(script, encoding="utf-8")
    (model_dir / "sar.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.model").write_bytes(b"tokenizer")
    (model_dir / "language.lm").write_bytes(b"lm")
    (model_dir / "onnx" / "acoustic.onnx").write_bytes(b"onnx")
    return model_dir


def build_wav(tmp_path: Path) -> Path:
    wav_path = tmp_path / "speech.wav"
    sf.write(wav_path, np.zeros(1_600, dtype=np.float32), 16_000, subtype="PCM_16")
    return wav_path


def test_is_ready_requires_all_release_files(tmp_path):
    model_dir = build_model(tmp_path)
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    assert engine.is_ready()
    assert engine.missing_files() == []

    (model_dir / "language.lm").unlink()
    assert not engine.is_ready()
    assert (model_dir / "language.lm") in engine.missing_files()


def test_parses_json_and_burmese_text(tmp_path):
    model_dir = build_model(tmp_path)
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    result = engine.transcribe(build_wav(tmp_path))

    assert result.text == "မင်္ဂလာပါ ကမ္ဘာ"
    assert result.duration_seconds == pytest.approx(1.25)
    assert result.elapsed_seconds == pytest.approx(0.5)
    assert result.backend == "onnx"
    assert result.precision == "int8"


def test_passes_expected_cli_arguments(tmp_path):
    script = """
import json, sys
print(json.dumps({"text": " ".join(sys.argv[1:])}, ensure_ascii=False))
"""
    model_dir = build_model(tmp_path, script)
    engine = NaraSarASREngine(model_dir=model_dir, threads=3)

    result = engine.transcribe(build_wav(tmp_path))

    assert "--json" in result.text
    assert "--precision int8" in result.text
    assert "--threads 3" in result.text
    assert f"--model-dir {model_dir}" in result.text


def test_plain_text_output_is_accepted(tmp_path):
    model_dir = build_model(tmp_path, 'print("just text output")')
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    result = engine.transcribe(build_wav(tmp_path))

    assert result.text == "just text output"
    assert result.duration_seconds is None


def test_json_after_warning_line_is_parsed(tmp_path):
    script = """
import json
print("libsndfile warning")
print(json.dumps({"text": "after warning"}, ensure_ascii=False))
"""
    model_dir = build_model(tmp_path, script)
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    result = engine.transcribe(build_wav(tmp_path))

    assert result.text == "after warning"


def test_runner_failure_is_reported(tmp_path):
    script = """
import sys
sys.stderr.write("Nara SAR: model exploded\\n")
sys.exit(1)
"""
    model_dir = build_model(tmp_path, script)
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    with pytest.raises(ASRExecutionError, match="model exploded"):
        engine.transcribe(build_wav(tmp_path))


def test_missing_model_raises_not_ready(tmp_path):
    engine = NaraSarASREngine(model_dir=tmp_path / "absent", threads=2)

    with pytest.raises(ASRModelNotReady, match="not installed"):
        engine.transcribe(build_wav(tmp_path))


def test_missing_audio_file_is_rejected(tmp_path):
    model_dir = build_model(tmp_path)
    engine = NaraSarASREngine(model_dir=model_dir, threads=2)

    with pytest.raises(ASRError, match="Audio file not found"):
        engine.transcribe(tmp_path / "nope.wav")
