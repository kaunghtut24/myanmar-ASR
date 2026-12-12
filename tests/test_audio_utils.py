from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from backend.engines.audio_utils import (
    AudioTooLongError,
    AudioUnsupportedError,
    allowed_audio_suffix,
    normalize_to_16k_mono_wav,
    safe_upload_name,
)


def write_tone(
    path,
    sample_rate: int = 48_000,
    seconds: float = 1.0,
    channels: int = 2,
    peak: float = 0.5,
):
    timeline = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    tone = (peak * np.sin(2 * np.pi * 440 * timeline)).astype(np.float32)
    data = np.column_stack([tone] * channels) if channels > 1 else tone
    sf.write(path, data, sample_rate, subtype="FLOAT")
    return path


def test_stereo_48k_normalizes_to_16k_mono_pcm16(tmp_path):
    source = write_tone(tmp_path / "stereo.wav", sample_rate=48_000, channels=2)
    target = tmp_path / "out.wav"

    normalize_to_16k_mono_wav(source, target)

    info = sf.info(str(target))
    assert info.samplerate == 16_000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames == pytest.approx(16_000, abs=4)


def test_44k1_resampling_preserves_duration(tmp_path):
    source = write_tone(tmp_path / "44k.wav", sample_rate=44_100, seconds=0.5, channels=1)
    target = tmp_path / "out.wav"

    normalize_to_16k_mono_wav(source, target)

    assert sf.info(str(target)).frames == pytest.approx(8_000, abs=3)


def test_peak_above_full_scale_is_normalized(tmp_path):
    source = write_tone(tmp_path / "hot.wav", channels=1, peak=2.0)
    target = tmp_path / "out.wav"

    normalize_to_16k_mono_wav(source, target)

    audio, _ = sf.read(str(target), dtype="float32")
    assert float(np.max(np.abs(audio))) <= 1.0


def test_rejects_audio_longer_than_limit(tmp_path):
    source = write_tone(tmp_path / "long.wav", seconds=2.0, channels=1)
    target = tmp_path / "out.wav"

    with pytest.raises(AudioTooLongError, match="limit is 1s"):
        normalize_to_16k_mono_wav(source, target, max_seconds=1)

    assert not target.exists()


def test_missing_ffmpeg_reports_actionable_error(tmp_path, monkeypatch):
    source = tmp_path / "broken.mp3"
    source.write_bytes(b"not really audio")
    target = tmp_path / "out.wav"

    monkeypatch.setattr("backend.engines.audio_utils.shutil.which", lambda _: None)

    with pytest.raises(AudioUnsupportedError, match="ffmpeg"):
        normalize_to_16k_mono_wav(source, target)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../evil.wav", "evil.wav"),
        ("..\\..\\evil.mp3", "evil.mp3"),
        ("my recording (1).wav", "my_recording_1.wav"),
        ("noext", "noext.wav"),
        ("", "recording.wav"),
    ],
)
def test_safe_upload_name_strips_paths_and_unsafe_characters(raw, expected):
    assert safe_upload_name(raw) == expected


@pytest.mark.parametrize("suffix", [".wav", ".WAV", ".flac", ".mp3", ".m4a", ".webm", ".ogg"])
def test_allowed_audio_suffix_accepts_supported_types(suffix):
    assert allowed_audio_suffix(f"clip{suffix}") == suffix.lower()


def test_allowed_audio_suffix_rejects_executables():
    with pytest.raises(AudioUnsupportedError, match="Unsupported audio type"):
        allowed_audio_suffix("payload.exe")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_mp3_upload_is_accepted(tmp_path):
    wav_source = write_tone(tmp_path / "source.wav", sample_rate=44_100, channels=1)
    mp3_source = tmp_path / "source.mp3"
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_source),
            str(mp3_source),
        ],
        check=True,
    )

    target = tmp_path / "out.wav"
    normalize_to_16k_mono_wav(mp3_source, target)

    info = sf.info(str(target))
    assert info.samplerate == 16_000
    assert info.channels == 1
