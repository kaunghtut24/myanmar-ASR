from __future__ import annotations

from backend.config import FRONTEND_DIR


def read(name: str) -> str:
    return (FRONTEND_DIR / name).read_text(encoding="utf-8")


def test_frontend_assets_exist():
    for name in (
        "index.html",
        "styles.css",
        "app.js",
        "favicon.svg",
        "worklets/recorder-worklet.js",
    ):
        path = FRONTEND_DIR / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name


def test_index_wires_studio_assets():
    html = read("index.html")

    assert '/static/styles.css' in html
    assert '/static/app.js' in html
    assert '/static/favicon.svg' in html
    assert 'id="mic-btn"' in html
    assert 'id="source-text"' in html
    assert 'id="target-text"' in html
    assert 'id="history-list"' in html
    assert 'id="toast"' in html


def test_capture_area_has_idle_waveform_graphic():
    html = read("index.html")
    script = read("app.js")

    assert 'id="waveform-wrap"' in html
    assert "waveform-hint" in html
    assert "dropzone-icon" in html
    assert "drawIdleWaveform" in script
    assert 'classList.add("has-audio")' in script


def test_live_recording_uses_rolling_buffer():
    script = read("app.js")

    # The worklet sends 128-sample frames; the live display must accumulate a
    # rolling window instead of rendering a single frame across the canvas.
    assert "pushLiveFrame" in script
    assert "drawLiveWaveform" in script
    assert "LIVE_WINDOW_SECONDS" in script
    assert "requestAnimationFrame" in script
    assert "drawWaveform(frame)" not in script
    assert "workletLoadFailed" in script
    assert "AudioWorklet load timed out" in script


def test_playback_waveform_is_wired():
    html = read("index.html")
    script = read("app.js")

    assert 'id="playback-waveform"' in html
    assert "drawPlaybackWaveform" in script
    assert "loadPlaybackWaveform" in script
    assert "decodeAudioData" in script
    assert 'audioOut.addEventListener("play"' in script


def test_history_rendering_never_uses_innerhtml():
    script = read("app.js")

    assert "innerHTML" not in script
    assert "textContent" in script
    assert "replaceChildren()" in script


def test_recorder_prefers_worklet_and_keeps_fallback():
    script = read("app.js")

    assert "audioWorklet.addModule" in script
    assert "createScriptProcessor" in script
    assert "recorder-worklet.js" in script


def test_worklet_registers_processor():
    worklet = read("worklets/recorder-worklet.js")

    assert "registerProcessor(\"recorder-worklet\"" in worklet
    assert "postMessage" in worklet


def test_sse_client_handles_burmese_and_errors():
    script = read("app.js")

    assert 'new TextDecoder("utf-8")' in script
    assert "event.error" in script
    assert '"/api/translate/stream"' in script


def test_edit_save_and_training_staging_wiring():
    html = read("index.html")
    script = read("app.js")

    assert 'id="save-source-edit"' in html
    assert 'id="save-target-edit"' in html
    assert '"/api/training/stage-edit"' in script
    assert 'form.append("stage", "1")' in script
    assert "stage: true" in script
