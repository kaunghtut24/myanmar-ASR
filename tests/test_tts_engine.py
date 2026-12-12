from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from backend.engines.tts_engine import (
    TTSEngine,
    TTSExecutionError,
    TTSModelNotReady,
    cleanup_outputs,
    resolve_voice,
)

FAKE_NARA = """
import json
import os
import sys
import wave
from pathlib import Path

args = sys.argv[1:]
log = os.environ.get("TTS_ARGS_LOG")
if log:
    Path(log).write_text(json.dumps(args), encoding="utf-8")
out = Path(args[args.index("--output") + 1])
with wave.open(str(out), "wb") as handle:
    handle.setnchannels(1)
    handle.setsampwidth(2)
    handle.setframerate(24000)
    handle.writeframes(b"\\x00\\x00" * 2400)
"""

FAILING_NARA = """
import sys
sys.stderr.write("Nara Mini: voice pack exploded\\n")
sys.exit(1)
"""

SLOW_NARA = """
import time
time.sleep(10)
"""


def build_nara(tmp_path: Path, script: str = FAKE_NARA, voices=("shoon",)) -> Path:
    root = tmp_path / "nara-mini"
    (root / "onnx").mkdir(parents=True)
    (root / "synthesize.py").write_text(script, encoding="utf-8")
    for voice in voices:
        voice_dir = root / "onnx" / voice
        voice_dir.mkdir(parents=True)
        (voice_dir / "encoder.onnx").write_bytes(b"encoder")
        (voice_dir / "decoder.onnx").write_bytes(b"decoder")
        (voice_dir / "voice.json").write_text("{}", encoding="utf-8")
    return root


def make_engine(tmp_path: Path, **kwargs) -> TTSEngine:
    return TTSEngine(
        nara_dir=tmp_path / "nara-mini",
        howard_dir=tmp_path / "howard",
        howard_enabled=False,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("shoon", "shoon"),
        ("THAZIN", "thazin"),
        ("ko-banyar", "ko-banyar"),
        ("unknown", "shoon"),
        ("", "shoon"),
        (None, "shoon"),
    ],
)
def test_resolve_voice_falls_back_to_default(raw, expected):
    assert resolve_voice(raw) == expected


def test_ready_requires_script_and_voice_pack(tmp_path):
    root = build_nara(tmp_path)
    engine = make_engine(tmp_path)

    assert engine.is_nara_ready("shoon")
    assert engine.is_nara_ready("thazin") is False
    assert engine.engine_info()["nara_ready"] is True

    (root / "onnx" / "shoon" / "voice.json").unlink()
    assert not engine.is_nara_ready("shoon")
    assert (root / "onnx" / "shoon" / "voice.json") in engine.missing_nara_files("shoon")


def test_synthesize_passes_verified_cli_flags(tmp_path, monkeypatch):
    build_nara(tmp_path)
    args_log = tmp_path / "args.json"
    monkeypatch.setenv("TTS_ARGS_LOG", str(args_log))
    engine = make_engine(tmp_path)
    output = tmp_path / "out.wav"

    result = engine.synthesize("မင်္ဂလာပါ", "shoon", output)

    assert output.is_file()
    assert result.engine == "nara-mini"
    assert result.voice == "shoon"
    assert result.duration_seconds == pytest.approx(0.1, abs=0.01)

    argv = json.loads(args_log.read_text(encoding="utf-8"))
    assert argv[argv.index("--voice") + 1] == "shoon"
    assert argv[argv.index("--text") + 1] == "မင်္ဂလာပါ"
    assert argv[argv.index("--output") + 1] == str(output)
    assert argv[argv.index("--model-dir") + 1] == str(
        tmp_path / "nara-mini" / "onnx"
    )
    assert int(argv[argv.index("--threads") + 1]) >= 2


def test_unknown_voice_is_coerced_before_invocation(tmp_path, monkeypatch):
    build_nara(tmp_path)
    args_log = tmp_path / "args.json"
    monkeypatch.setenv("TTS_ARGS_LOG", str(args_log))
    engine = make_engine(tmp_path)

    result = engine.synthesize("hello", "nobody", tmp_path / "out.wav")

    argv = json.loads(args_log.read_text(encoding="utf-8"))
    assert result.voice == "shoon"
    assert argv[argv.index("--voice") + 1] == "shoon"


def test_missing_model_explains_what_is_missing(tmp_path):
    engine = make_engine(tmp_path)

    with pytest.raises(TTSModelNotReady, match="not installed"):
        engine.synthesize("hello", "shoon", tmp_path / "out.wav")


def test_runner_failure_is_reported_and_output_removed(tmp_path):
    build_nara(tmp_path, script=FAILING_NARA)
    engine = make_engine(tmp_path)
    output = tmp_path / "out.wav"

    with pytest.raises(TTSExecutionError, match="voice pack exploded"):
        engine.synthesize("hello", "shoon", output)

    assert not output.exists()


def test_timeout_is_reported(tmp_path):
    build_nara(tmp_path, script=SLOW_NARA)
    engine = make_engine(tmp_path, timeout_seconds=1)
    output = tmp_path / "out.wav"

    with pytest.raises(TTSExecutionError, match="timed out"):
        engine.synthesize("hello", "shoon", output)

    assert not output.exists()


def test_howard_disabled_explains_feature_flag(tmp_path):
    engine = make_engine(tmp_path)

    with pytest.raises(TTSModelNotReady, match="HOWARD_ENABLED=1"):
        engine.synthesize("hello", "shoon", tmp_path / "out.wav", "howard-gpu")


def test_howard_without_weights_explains_download(tmp_path):
    engine = TTSEngine(
        nara_dir=tmp_path / "nara-mini",
        howard_dir=tmp_path / "howard",
        howard_enabled=True,
    )
    (tmp_path / "howard").mkdir()

    assert engine.is_howard_available() is False
    with pytest.raises(TTSModelNotReady, match="setup_models.py"):
        engine.synthesize("hello", "shoon", tmp_path / "out.wav", "howard-gpu")


def test_cleanup_outputs_removes_only_expired_tts_files(tmp_path):
    old = tmp_path / "tts_aaaaaaaaaa.wav"
    fresh = tmp_path / "tts_bbbbbbbbbb.wav"
    keep = tmp_path / "notes.wav"
    for path in (old, fresh, keep):
        path.write_bytes(b"data")

    ancient = 1_000_000.0
    os.utime(old, (ancient, ancient))
    os.utime(keep, (ancient, ancient))

    removed = cleanup_outputs(tmp_path, retention_hours=24)

    assert removed == [old]
    assert not old.exists()
    assert fresh.exists()
    assert keep.exists()


def test_unload_gpu_tts_is_idempotent(tmp_path):
    engine = make_engine(tmp_path)

    engine.unload_gpu_tts()
    engine.unload_gpu_tts()

    assert engine.engine_info()["howard_loaded"] is False
