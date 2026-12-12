# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Phase 10 (Stage 1): Myanmar training-data staging. "Save edit" buttons in
  the studio panels stage edited source/translation pairs to
  `data/staging/edits.jsonl` (deduplicated by timestamp); ASR recordings and
  synthesized speech can be staged alongside their transcripts under
  `data/myanmar_sar/` and `data/myanmar_sts/`. Added
  `scripts/prep_myanmar_data.py` (5–15 s slicing, auto-transcription, manual
  review list, final pair emission), `POST /api/training/stage-edit`, the
  `stage` flags on `/api/asr` and `/api/tts`, `TRAINING_DATA_DIR` setting,
  isolated `requirements-train.txt`, and `data/` gitignore rules. Training
  loop and ONNX/GGUF export follow in Stage 2.
- Phase 10 (Stage 2): LoRA training scripts for SAR and STS
  (`scripts/train_sar.py`, `scripts/train_sts.py`) with dry-run plans, merged
  ONNX export + verification (`backend/training.py`), a direct ONNX CTC ASR
  engine used automatically when a fine-tuned export exists, an ONNX STS
  embedding engine, `NARA_SAR_FINETUNED_DIR`/`STS_MODEL_DIR` settings, and
  `docs/training.md`. GGUF export is reported as skipped for CTC/encoder
  bases (ONNX is the supported path).

## [0.1.0] - 2026-12-12

Initial release: a local-first Burmese ↔ English speech studio built on Nara
SAR, Hy-MT3-7B, and Nara Mini v1.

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
- Phase 8: path-containment helper, subprocess traceback sanitization, CORS
  locked to loopback, declared-size precheck before streaming uploads,
  startup model/disk checks, telemetry `warnings`, transcript logging opt-in,
  shared fake-engine fixtures, 43 new offline tests (138 total), and a
  Windows CI workflow with `requirements-ci.txt`, issue forms, and a PR
  template.
- Phase 8: prebuilt `llama-cpp-python` CUDA wheel manifest
  (`requirements-gguf.txt`); Nara Mini downloads trimmed to runtime ONNX voices
  and frontend only; optional-empty-file verification fix.
- Phase 9: installation, API, and troubleshooting guides; architecture notes
  for request flow, concurrency, and backend selection; `CONTRIBUTING.md`,
  `SECURITY.md`, README rewrite with screenshots and memory budget; secret and
  large-file checks ahead of the `v0.1.0` release.

### Fixed

- The capture card now draws an idle waveform instead of two empty boxes, and
  generated speech shows a decoded waveform with a live playhead.
- Static UI assets are revalidated (`Cache-Control: no-cache`) and versioned so
  fixes appear after a server restart without a manual hard refresh.
- Added `GET /health` as an alias of `/healthz` so conventional probes no longer
  log 404s.
- Live recording now renders a scrolling waveform from a rolling buffer of
  recent samples; the previous code drew each 128-sample worklet frame across
  the canvas, leaving most of it blank.
- The AudioWorklet module load is time-boxed (3 s) with fallback to
  ScriptProcessor capture, since some browsers hang in `addModule` instead of
  rejecting.
