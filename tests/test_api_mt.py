from __future__ import annotations

import json

import backend.app as app_module
import pytest
from backend.engines.mt_engine import MTExecutionError, MTModelNotReady
from fastapi.testclient import TestClient

TOKENS = ["မင်္ဂလာပါ", " ", "hello"]


class FakeASR:
    def __init__(self) -> None:
        self.ready = True

    def is_ready(self, precision: str = "int8") -> bool:
        return self.ready


class FakeMT:
    def __init__(self) -> None:
        self.loaded = False
        self.backend_active: str | None = None
        self.tokens = list(TOKENS)
        self.error: Exception | None = None
        self.calls: list[tuple[str, str]] = []
        self.unloaded = False

    def is_loaded(self) -> bool:
        return self.loaded

    def resolve_backend(self) -> str:
        return "gguf (Hy-MT3-7B-Q4_K_M.gguf)"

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


@pytest.fixture
def client():
    mt = FakeMT()
    asr = FakeASR()
    app = app_module.create_app()
    app.dependency_overrides[app_module.get_asr_engine] = lambda: asr
    app.dependency_overrides[app_module.get_mt_engine] = lambda: mt
    with TestClient(app) as test_client:
        yield test_client, mt
    app.dependency_overrides.clear()


def sse_events(response) -> list[dict]:
    events = []
    for block in response.text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        events.append(json.loads(block[len("data:") :].strip()))
    return events


def test_stream_emits_tokens_then_done(client):
    test_client, mt = client

    response = test_client.post(
        "/api/translate/stream",
        json={"text": "မင်္ဂလာပါ", "target_lang": "English"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response)
    assert [event.get("token") for event in events[:-1]] == TOKENS
    assert events[-1] == {"done": True}
    assert "မင်္ဂလာပါ" in response.text
    assert "\\u" not in response.text
    assert mt.calls == [("မင်္ဂလာပါ", "English")]


def test_stream_reports_model_not_ready_as_error_event(client):
    test_client, mt = client
    mt.error = MTModelNotReady("No GGUF model is installed.")

    response = test_client.post("/api/translate/stream", json={"text": "hello"})

    assert response.status_code == 200
    events = sse_events(response)
    assert events == [{"error": "No GGUF model is installed."}]


def test_stream_reports_execution_failure(client):
    test_client, mt = client
    mt.error = MTExecutionError("CUDA out of memory")

    response = test_client.post("/api/translate/stream", json={"text": "hello"})

    assert sse_events(response) == [{"error": "CUDA out of memory"}]


def test_stream_rejects_text_over_limit(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(
        app_module,
        "settings",
        app_module.settings.model_copy(update={"max_text_chars": 5}),
    )

    response = test_client.post("/api/translate/stream", json={"text": "far too long"})

    assert response.status_code == 413
    assert "limit is 5" in response.json()["detail"]


def test_stream_rejects_blank_text(client):
    test_client, _ = client

    response = test_client.post("/api/translate/stream", json={"text": "   "})

    assert response.status_code == 422


def test_status_reports_telemetry_and_models(client):
    test_client, mt = client

    response = test_client.get("/api/system/status")

    assert response.status_code == 200
    body = response.json()
    assert body["ram_total_gb"] > 0
    assert body["ram_used_gb"] > 0
    assert body["cpu_threads"] >= 1
    assert body["uptime_seconds"] >= 0
    assert set(body["gpu"]) >= {"available", "name", "vram_used_gb", "vram_total_gb"}
    assert body["models"]["asr_ready"] is True
    assert body["models"]["mt_loaded"] is False
    assert body["models"]["mt_backend"] == "gguf (Hy-MT3-7B-Q4_K_M.gguf)"
    assert body["voices"]["shoon"].startswith("Shoon")


def test_unload_releases_engine(client):
    test_client, mt = client
    mt.load()

    response = test_client.post("/api/system/unload-gpu")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unloaded"
    assert body["freed_gb"] >= 0
    assert mt.unloaded is True
    assert mt.loaded is False


def test_preload_warms_model(client):
    test_client, mt = client

    response = test_client.post("/api/system/preload")

    assert response.status_code == 200
    assert response.json() == {
        "status": "loaded",
        "backend": "gguf (Hy-MT3-7B-Q4_K_M.gguf)",
    }
    assert mt.loaded is True


def test_preload_reports_missing_model(client):
    test_client, mt = client

    def boom() -> str:
        raise MTModelNotReady("No translation backend is available.")

    mt.load = boom

    response = test_client.post("/api/system/preload")

    assert response.status_code == 503
    assert "No translation backend" in response.json()["detail"]


def test_dependency_defaults_are_module_singletons(client):
    """Sanity check that the dependency hooks still expose the real engines."""
    assert app_module.get_asr_engine() is app_module.asr_engine
    assert app_module.get_mt_engine() is app_module.mt_engine
