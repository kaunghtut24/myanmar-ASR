from __future__ import annotations

import backend.app as app_module
import pytest


def test_healthz_is_lightweight(api_client):
    client, _, _ = api_client

    response = client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == app_module.__version__
    assert body["uptime_seconds"] >= 0


def test_health_alias_matches_healthz(api_client):
    client, _, _ = api_client

    alias = client.get("/health")
    canonical = client.get("/healthz")

    assert alias.status_code == 200
    assert alias.json()["status"] == "ok"
    assert alias.json()["version"] == canonical.json()["version"]


def test_every_response_carries_a_request_id(api_client):
    client, _, _ = api_client

    response = client.get("/healthz")

    assert response.headers["X-Request-ID"]
    assert len(response.headers["X-Request-ID"]) == 12


def test_ui_assets_disable_stale_caching(api_client):
    client, _, _ = api_client

    for path in ("/", "/static/app.js", "/static/styles.css"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-cache"


def test_cors_allows_loopback_dev_ports(api_client):
    client, _, _ = api_client

    response = client.options(
        "/api/translate/stream",
        headers={
            "Origin": "http://localhost:8010",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8010"


def test_cors_rejects_external_origins(api_client):
    client, _, _ = api_client

    response = client.options(
        "/api/translate/stream",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_unhandled_errors_never_leak_tracebacks(api_client):
    client, app, _ = api_client

    @app.get("/_boom")
    def boom() -> None:
        raise RuntimeError("secret /srv/internal/path")

    response = client.get("/_boom")

    assert response.status_code == 500
    assert "Internal server error" in response.json()["detail"]
    assert "secret" not in response.text
    assert "Traceback" not in response.text
    assert response.json()["request_id"]


def test_status_exposes_warnings_for_missing_models(api_client):
    client, _, engines = api_client
    engines.asr.ready = False
    engines.mt.available = False
    engines.tts.nara_ready = False

    response = client.get("/api/system/status")

    assert response.status_code == 200
    warnings = " ".join(response.json()["warnings"])
    assert "Nara SAR" in warnings
    assert "Hy-MT3" in warnings
    assert "Nara Mini" in warnings


def test_status_has_no_warnings_when_ready(api_client):
    client, _, _ = api_client

    response = client.get("/api/system/status")

    assert response.status_code == 200
    assert response.json()["warnings"] == []


def test_audio_route_never_serves_outside_outputs(api_client):
    client, _, _ = api_client

    assert client.get("/api/audio/tts_0123456789.wav").status_code == 404
    assert client.get("/api/audio/../secret.wav").status_code == 404


def test_stream_unexpected_failure_is_sanitized(api_client, parse_sse):
    client, _, engines = api_client
    engines.mt.error = RuntimeError("secret /srv/internal/path")

    response = client.post("/api/translate/stream", json={"text": "hello"})

    assert response.status_code == 200
    events = parse_sse(response)
    assert events == [
        {
            "error": (
                "Translation failed unexpectedly. Check the server log for details."
            )
        }
    ]
    assert "secret" not in response.text


def test_asr_rejects_declared_oversize_body(api_client, monkeypatch, wav_bytes):
    client, _, _ = api_client
    monkeypatch.setattr(
        app_module,
        "settings",
        app_module.settings.model_copy(update={"max_upload_mb": 1}),
    )

    response = client.post(
        "/api/asr",
        files={"file": ("big.wav", wav_bytes(), "audio/wav")},
        headers={"content-length": str(2 * 1024 * 1024)},
    )

    # httpx may recompute Content-Length; either the header precheck or the
    # streamed byte counter must reject the body.
    assert response.status_code == 413
    assert "MB limit" in response.json()["detail"]


@pytest.mark.parametrize("path", ["/", "/docs", "/openapi.json"])
def test_public_routes_stay_available(api_client, path):
    client, _, _ = api_client

    response = client.get(path)

    assert response.status_code == 200
