from __future__ import annotations

import io

import backend.app as app_module
import numpy as np
import pytest
import soundfile as sf
from backend.config import UPLOADS_DIR
from backend.engines.asr_engine import ASRModelNotReady, ASRResult
from fastapi.testclient import TestClient


class FakeEngine:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.calls: list[str] = []

    def transcribe(self, wav_path, precision: str = "int8") -> ASRResult:
        self.calls.append(str(wav_path))
        if self.error is not None:
            raise self.error
        return ASRResult(text="မင်္ဂလာပါ", duration_seconds=1.0)


def wav_bytes(seconds: float = 1.0, sample_rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    timeline = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    tone = (0.1 * np.sin(2 * np.pi * 440 * timeline)).astype(np.float32)
    sf.write(buffer, tone, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture
def client():
    engine = FakeEngine()
    app = app_module.create_app()
    app.dependency_overrides[app_module.get_asr_engine] = lambda: engine
    with TestClient(app) as test_client:
        yield test_client, engine
    app.dependency_overrides.clear()


def test_asr_endpoint_returns_transcript(client):
    test_client, engine = client
    before = set(UPLOADS_DIR.glob("*"))

    response = test_client.post(
        "/api/asr",
        files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["transcript"] == "မင်္ဂလာပါ"
    assert response.json()["duration_seconds"] == pytest.approx(1.0)
    assert len(engine.calls) == 1
    assert set(UPLOADS_DIR.glob("*")) == before


def test_asr_endpoint_strips_traversal_filename(client):
    test_client, _ = client

    response = test_client.post(
        "/api/asr",
        files={"file": ("../../evil.wav", wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 200
    assert not (UPLOADS_DIR.parent / "evil.wav").exists()


def test_asr_endpoint_rejects_unsupported_extension(client):
    test_client, _ = client

    response = test_client.post(
        "/api/asr",
        files={"file": ("payload.exe", b"MZ", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert "Unsupported audio type" in response.json()["detail"]


def test_asr_endpoint_rejects_empty_upload(client):
    test_client, _ = client

    response = test_client.post(
        "/api/asr",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_asr_endpoint_reports_missing_model(client):
    test_client, engine = client
    engine.error = ASRModelNotReady("Nara SAR is not installed")

    response = test_client.post(
        "/api/asr",
        files={"file": ("recording.wav", wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 503
    assert "not installed" in response.json()["detail"]


def test_asr_endpoint_enforces_duration_limit(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(
        app_module,
        "settings",
        app_module.settings.model_copy(update={"max_audio_seconds": 1}),
    )

    response = test_client.post(
        "/api/asr",
        files={"file": ("long.wav", wav_bytes(seconds=2.0), "audio/wav")},
    )

    assert response.status_code == 413
    assert "limit is 1s" in response.json()["detail"]


def test_asr_endpoint_enforces_upload_size(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(
        app_module,
        "settings",
        app_module.settings.model_copy(update={"max_upload_mb": 1}),
    )
    oversized = b"0" * (1024 * 1024 + 16)

    response = test_client.post(
        "/api/asr",
        files={"file": ("big.wav", oversized, "audio/wav")},
    )

    assert response.status_code == 413
    assert "MB limit" in response.json()["detail"]
