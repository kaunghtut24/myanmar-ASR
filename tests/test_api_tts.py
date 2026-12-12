from __future__ import annotations

from pathlib import Path

import backend.app as app_module
import pytest
from backend.engines.tts_engine import (
    TTSExecutionError,
    TTSModelNotReady,
    TTSResult,
)
from fastapi.testclient import TestClient


class FakeTTS:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.error: Exception | None = None
        self.write_before_raising = False
        self.unloaded = False

    def synthesize(self, text, voice, output_path, engine="nara-mini"):
        self.calls.append((text, voice, engine))
        if self.write_before_raising:
            Path(output_path).write_bytes(b"partial")
        if self.error is not None:
            raise self.error
        Path(output_path).write_bytes(b"RIFFfake")
        return TTSResult(
            path=Path(output_path),
            engine=engine,
            voice="howard" if engine == "howard-gpu" else voice,
            duration_seconds=1.0,
        )

    def is_nara_ready(self, voice: str = "shoon") -> bool:
        return True

    def is_howard_available(self) -> bool:
        return False

    def unload_gpu_tts(self) -> None:
        self.unloaded = True


@pytest.fixture
def client(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(app_module, "OUTPUTS_DIR", outputs)

    tts = FakeTTS()
    app = app_module.create_app()
    app.dependency_overrides[app_module.get_tts_engine] = lambda: tts
    with TestClient(app) as test_client:
        yield test_client, tts, outputs
    app.dependency_overrides.clear()


def test_tts_returns_audio_url_and_serves_wav(client):
    test_client, tts, outputs = client

    response = test_client.post(
        "/api/tts",
        json={"text": "မင်္ဂလာပါ", "voice": "shoon", "engine": "nara-mini"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["voice"] == "shoon"
    assert body["engine"] == "nara-mini"
    assert body["duration_seconds"] == pytest.approx(1.0)
    assert body["audio_url"].startswith("/api/audio/tts_")

    name = body["audio_url"].rsplit("/", 1)[-1]
    assert (outputs / name).is_file()
    assert tts.calls == [("မင်္ဂလာပါ", "shoon", "nara-mini")]

    audio = test_client.get(body["audio_url"])
    assert audio.status_code == 200
    assert audio.headers["content-type"].startswith("audio/wav")
    assert audio.content == b"RIFFfake"


def test_tts_unknown_voice_falls_back_to_default(client):
    test_client, tts, _ = client

    response = test_client.post(
        "/api/tts",
        json={"text": "hello", "voice": "does-not-exist"},
    )

    assert response.status_code == 200
    assert tts.calls[0][1] == "shoon"
    assert response.json()["voice"] == "shoon"


def test_tts_howard_engine_is_forwarded(client):
    test_client, tts, _ = client

    response = test_client.post(
        "/api/tts",
        json={"text": "hello", "voice": "shoon", "engine": "howard-gpu"},
    )

    assert response.status_code == 200
    assert tts.calls[0][2] == "howard-gpu"
    assert response.json()["engine"] == "howard-gpu"
    assert response.json()["voice"] == "howard"


def test_tts_rejects_blank_text(client):
    test_client, _, _ = client

    response = test_client.post("/api/tts", json={"text": "   "})

    assert response.status_code == 422


def test_tts_rejects_text_over_limit(client, monkeypatch):
    test_client, _, _ = client
    monkeypatch.setattr(
        app_module,
        "settings",
        app_module.settings.model_copy(update={"max_text_chars": 5}),
    )

    response = test_client.post("/api/tts", json={"text": "far too long"})

    assert response.status_code == 413
    assert "limit is 5" in response.json()["detail"]


def test_tts_missing_model_maps_to_503(client):
    test_client, tts, outputs = client
    tts.error = TTSModelNotReady("Nara Mini is not installed")

    response = test_client.post("/api/tts", json={"text": "hello"})

    assert response.status_code == 503
    assert "not installed" in response.json()["detail"]
    assert list(outputs.iterdir()) == []


def test_tts_execution_failure_maps_to_502_and_cleans_partial(client):
    test_client, tts, outputs = client
    tts.error = TTSExecutionError("voice pack exploded")
    tts.write_before_raising = True

    response = test_client.post("/api/tts", json={"text": "hello"})

    assert response.status_code == 502
    assert "exploded" in response.json()["detail"]
    assert list(outputs.iterdir()) == []


@pytest.mark.parametrize(
    "filename",
    [
        "../secret.wav",
        "..%2Fsecret.wav",
        "%2e%2e%2fsecret.wav",
        "C:%5CWindows%5Cwin.ini",
        "tts_0123456789.wav",
        "tts_zzzzzzzzzz.wav",
        "tts_0123456789.mp3",
        "notes.wav",
    ],
)
def test_audio_route_rejects_traversal_and_unknown_names(client, filename):
    test_client, _, _ = client

    response = test_client.get(f"/api/audio/{filename}")

    assert response.status_code == 404


def test_audio_route_does_not_escape_outputs(client, tmp_path):
    test_client, _, outputs = client
    (tmp_path / "secret.wav").write_bytes(b"secret")

    response = test_client.get("/api/audio/../secret.wav")

    assert response.status_code == 404


def test_status_reports_tts_readiness(client):
    test_client, _, _ = client

    response = test_client.get("/api/system/status")

    assert response.status_code == 200
    models = response.json()["models"]
    assert models["tts_nara_ready"] is True
    assert models["tts_howard_available"] is False


def test_unload_gpu_also_unloads_howard(client):
    test_client, tts, _ = client

    response = test_client.post("/api/system/unload-gpu")

    assert response.status_code == 200
    assert tts.unloaded is True
