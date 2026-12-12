"""Shared offline fixtures for the Nara-Hy test suite.

The suite never downloads models, imports torch, or talks to the network. Fake
engines implement the small surface the FastAPI app depends on, so every
endpoint can be exercised on a bare CI runner.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import backend.app as app_module
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    """Belt-and-braces: no accidental Hugging Face network access in tests."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def make_wav_bytes(seconds: float = 1.0, sample_rate: int = 16_000) -> bytes:
    """Build a small mono PCM WAV in memory."""
    buffer = io.BytesIO()
    timeline = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    tone = (0.1 * np.sin(2 * np.pi * 440 * timeline)).astype(np.float32)
    sf.write(buffer, tone, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture
def wav_bytes():
    return make_wav_bytes


class FakeASREngine:
    """Minimal stand-in for :class:`NaraSarASREngine`."""

    def __init__(self, ready: bool = True, text: str = "မင်္ဂလာပါ") -> None:
        self.ready = ready
        self.text = text
        self.error: Exception | None = None
        self.calls: list[str] = []

    def is_ready(self, precision: str = "int8") -> bool:
        return self.ready

    def missing_files(self, precision: str = "int8") -> list[Path]:
        return [] if self.ready else [Path("onnx/acoustic.onnx")]

    def transcribe(self, wav_path, precision: str = "int8"):
        from backend.engines.asr_engine import ASRResult

        self.calls.append(str(wav_path))
        if self.error is not None:
            raise self.error
        return ASRResult(text=self.text, duration_seconds=1.0)


class FakeMTEngine:
    """Minimal stand-in for :class:`HyMT3Engine`."""

    def __init__(
        self,
        available: bool = True,
        tokens: list[str] | None = None,
    ) -> None:
        self.available = available
        self.loaded = False
        self.backend_active: str | None = None
        self.tokens = ["မင်္ဂလာပါ", " ", "hello"] if tokens is None else tokens
        self.error: Exception | None = None
        self.calls: list[tuple[str, str]] = []
        self.unloaded = False

    def is_loaded(self) -> bool:
        return self.loaded

    def resolve_backend(self) -> str:
        return "gguf (fake.gguf)" if self.available else "unavailable"

    def load(self) -> str:
        self.loaded = True
        self.backend_active = self.resolve_backend()
        return self.backend_active

    def unload(self) -> None:
        self.loaded = False
        self.backend_active = None
        self.unloaded = True

    def translate_stream(self, text, target_lang="English", stop_event=None):
        self.calls.append((text, target_lang))
        if self.error is not None:
            raise self.error
        yield from self.tokens


class FakeTTSEngine:
    """Minimal stand-in for :class:`TTSEngine`."""

    def __init__(self, nara_ready: bool = True, howard: bool = False) -> None:
        self.nara_ready = nara_ready
        self.howard = howard
        self.calls: list[tuple[str, str, str]] = []
        self.error: Exception | None = None
        self.write_before_raising = False
        self.unloaded = False

    def synthesize(self, text, voice, output_path, engine="nara-mini"):
        from backend.engines.tts_engine import TTSResult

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
        return self.nara_ready

    def is_howard_available(self) -> bool:
        return self.howard

    def unload_gpu_tts(self) -> None:
        self.unloaded = True


@dataclass
class FakeEngines:
    asr: FakeASREngine = field(default_factory=FakeASREngine)
    mt: FakeMTEngine = field(default_factory=FakeMTEngine)
    tts: FakeTTSEngine = field(default_factory=FakeTTSEngine)


@pytest.fixture
def fake_engines() -> FakeEngines:
    return FakeEngines()


@pytest.fixture
def runtime_dirs(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """Point the app's upload/output directories at a temporary tree."""
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir()
    outputs.mkdir()
    monkeypatch.setattr(app_module, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(app_module, "OUTPUTS_DIR", outputs)
    return uploads, outputs


@pytest.fixture
def api_client(fake_engines: FakeEngines, runtime_dirs):
    """TestClient wired to fake engines; server exceptions become 500s."""
    app = app_module.create_app()
    app.dependency_overrides[app_module.get_asr_engine] = lambda: fake_engines.asr
    app.dependency_overrides[app_module.get_mt_engine] = lambda: fake_engines.mt
    app.dependency_overrides[app_module.get_tts_engine] = lambda: fake_engines.tts

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, app, fake_engines

    app.dependency_overrides.clear()


def sse_events(response: Any) -> list[dict]:
    """Parse SSE data blocks from a TestClient response."""
    import json

    events = []
    for block in response.text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        events.append(json.loads(block[len("data:") :].strip()))
    return events


@pytest.fixture
def parse_sse():
    return sse_events
