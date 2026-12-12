# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Phase 0: verified model contracts for nara-sar, Hy-MT3-7B-GGUF, nara-mini-v1,
  and Howard-0.6B; recorded in `docs/architecture.md`.
- Phase 0: Python 3.12 environment, ffmpeg 9.1, and `scripts/check_env.py`.
- Phase 1: repository scaffold, metadata, `.gitignore`, `.gitattributes`,
  editor config, MIT license, dependency manifests, and README.
- Phase 2: environment-driven settings, UTF-8-safe logging, Pydantic API
  schemas, FastAPI app skeleton with CORS, request IDs, `/healthz`, static
  frontend serving, and `scripts/dev.ps1`.
- Phase 3: 16 kHz mono WAV normalization with ffmpeg fallback, Nara SAR
  subprocess adapter with UTF-8 enforcement, `POST /api/asr` with upload and
  duration limits, and 34 offline tests.
- Phase 4: Hy-MT3 engine with GGUF and Transformers NF4 backends, SSE
  translation streaming with GPU serialization, `/api/system/status`,
  `/api/system/preload`, `/api/system/unload-gpu`, GPU telemetry, and 21
  additional offline tests.
- Phase 5: Nara Mini v1 TTS adapter with voice fallback, optional Howard-0.6B
  GPU engine with VRAM guards, `/api/tts`, safelisted `/api/audio/{filename}`,
  output retention cleanup, and 34 additional offline tests.
- Phase 6: zero-build studio frontend with AudioWorklet recording (16 kHz mono
  WAV), ScriptProcessor fallback, live waveform, SSE translation streaming,
  abort/stop control, telemetry, Free VRAM, editable panels, and XSS-safe local
  history.
- Phase 7: `setup_models.py` with dry-run planning, disk precheck, retries,
  GGUF filename fallback, optional model requirements, and post-download
  verification; `run.bat` launcher with dependency checks and health-gated
  browser open; improved `scripts/dev.ps1` with `-Open` and reload controls.
