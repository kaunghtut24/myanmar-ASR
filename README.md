# Nara-Hy Studio

Local-first Burmese ↔ English speech studio for Windows, powered by
[Nara SAR](https://huggingface.co/YeeNyunn/nara-sar) (STT),
[Hy-MT3-7B](https://huggingface.co/tencent/Hy-MT3-7B) (translation), and
[Nara Mini v1](https://huggingface.co/YeeNyunn/nara-mini-v1) (TTS).

Record or upload audio, transcribe it with Nara SAR, stream a Hy-MT3
translation, and synthesize speech with four Nara voices — all on your own
machine, with live RAM/VRAM telemetry.

> **Status:** `v0.1.0` — complete local pipeline. Models are downloaded once by
> `setup_models.py`; after that, audio and text never leave the machine.

![Nara-Hy Studio translating an English transcript to Burmese and synthesizing speech](docs/screenshots/studio-main.jpg)

## Features

- **100% local.** No cloud APIs, no telemetry, no text or audio uploads.
- **Speech in, speech out.** 16 kHz recording or file upload → transcript →
  streaming translation → 24 kHz WAV playback/download.
- **Streaming translation.** Hy-MT3 tokens arrive over SSE, so text appears as
  it is generated.
- **Four Burmese voices** (Shoon, Thazin, Ko Banyar, Htet Myat) on CPU, plus an
  optional experimental Howard-0.6B GPU voice.
- **Tuned for a 12 GB GPU.** Only translation uses VRAM; STT and default TTS
  run on CPU. One-click **Free VRAM** unload.
- **Zero-build UI.** FastAPI serves plain HTML/CSS/JS — no Node toolchain.
- **Offline test suite.** Every engine is mocked; no weights or CUDA needed.

## Pipeline

```text
Microphone / audio upload
        │ 16 kHz mono WAV
        ▼
Nara SAR (CPU, ONNX INT8)          → editable transcript
        ▼
Hy-MT3-7B (GPU, GGUF Q4_K_M)       → SSE token stream
        ▼
Nara Mini v1 (CPU, ONNX)           → 24 kHz WAV
   or Howard-0.6B (GPU, optional)
```

See [docs/architecture.md](docs/architecture.md) for model contracts, the
backend-selection logic, concurrency model, and VRAM budget.

## Hardware target

| Component | Target |
| --- | --- |
| GPU | NVIDIA RTX 4070 / 3060 12 GB (CUDA) |
| RAM | 64 GB recommended; 16 GB minimum for the Nara-only path |
| OS | Windows 11/10 (PowerShell) |
| Python | 3.12 |
| Disk | ~12 GB free (models + working space) |

### Memory budget

| Component | VRAM |
| --- | --- |
| Hy-MT3-7B Q4_K_M weights | ≈5.1 GB |
| KV cache (8k context) + CUDA context | ≈2.5–4.0 GB |
| Nara SAR / Nara Mini (CPU) | 0 GB |
| Howard-0.6B (optional) | ≈2.5–3.5 GB |
| **Typical (Nara path)** | **≈8–9 GB** |

## Quick start

```powershell
# 1. Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. Core dependencies
python -m pip install -r requirements.txt

# 3. GGUF translation backend (recommended; prebuilt CUDA wheel)
python -m pip install -r requirements-gguf.txt

# 4. Optional: ffmpeg for mp3/m4a/webm/mp4 uploads
scoop install ffmpeg

# 5. Download ~6.5 GB of models (resumable, verified)
python setup_models.py

# 6. Check and run
python scripts/check_env.py
.\run.bat
```

`run.bat` starts the server on `http://127.0.0.1:8000`, waits for `/healthz`,
then opens your browser. Override the port with `NARA_HY_PORT`; skip the browser
with `NARA_HY_NO_BROWSER=1`.

Full step-by-step instructions, including the Transformers NF4 alternative and
CUDA PyTorch setup, are in [docs/installation.md](docs/installation.md).

### Model variants

```powershell
python setup_models.py                            # STT + TTS + GGUF Q4_K_M
python setup_models.py --mt-backend transformers  # NF4 safetensors instead
python setup_models.py --include-howard           # optional GPU TTS
python setup_models.py --dry-run                  # plan + disk estimate only
python setup_models.py --skip-stt --skip-tts      # translation only
```

Re-run `setup_models.py` at any time to resume; complete files are skipped.

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Liveness probe |
| GET | `/health` | Alias of `/healthz` |
| GET | `/api/system/status` | RAM/GPU telemetry, model readiness, warnings |
| POST | `/api/system/preload` | Load the translation model now |
| POST | `/api/system/unload-gpu` | Free translation + Howard VRAM |
| POST | `/api/asr` | Transcribe an audio upload |
| POST | `/api/translate/stream` | Stream a translation as SSE |
| POST | `/api/tts` | Synthesize speech |
| GET | `/api/audio/{filename}` | Download generated audio |

Interactive docs are served at `/docs` and `/redoc`. Request/response schemas,
SSE event shapes, and error codes are in [docs/api.md](docs/api.md).

## Test and lint

The suite is fully offline: every model engine is mocked, so no weights, CUDA,
or network access are required.

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest
```

CI runs the same commands on `windows-latest` with Python 3.12 using
`requirements-ci.txt` (no torch, llama.cpp, or onnxruntime). See
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Security model

- Binds to `127.0.0.1` by default and only accepts loopback CORS origins.
- Uploads are streamed against `MAX_UPLOAD_MB`, sanitized, and deleted after
  transcription; generated audio is name-allowlisted and path-contained.
- Unhandled errors return a generic message plus a request ID, never a
  traceback. Transcripts are not logged unless `LOG_TRANSCRIPTS=1`.

See [SECURITY.md](SECURITY.md) for the full threat model and reporting process.

## Configuration

All settings are optional environment variables; copy
[`.env.example`](.env.example) to `.env` to customize. Common ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MT_BACKEND` | `auto` | `auto`, `gguf`, or `transformers` |
| `MT_CONTEXT_WINDOW` | `8192` | Translation context tokens |
| `MT_PRELOAD` | `0` | Load the model at startup |
| `HOWARD_ENABLED` | `1` | Allow the optional GPU voice |
| `MAX_UPLOAD_MB` | `50` | Upload size cap |
| `MAX_AUDIO_SECONDS` | `600` | Audio duration cap |
| `MAX_TEXT_CHARS` | `8000` | Text length cap |
| `OUTPUT_RETENTION_HOURS` | `24` | Generated-audio lifetime |
| `LOG_TRANSCRIPTS` | `0` | Opt in to transcript logging |

## Documentation

- [Installation](docs/installation.md) — clean machine to running studio
- [Architecture](docs/architecture.md) — data flow and model contracts
- [API reference](docs/api.md) — endpoints, SSE, error codes
- [Troubleshooting](docs/troubleshooting.md) — CUDA, ffmpeg, OOM, ports
- [Training Myanmar models](docs/training.md) — data prep, LoRA, ONNX export
- [Contributing](CONTRIBUTING.md) — dev setup and PR checklist
- [Security](SECURITY.md) — threat model and reporting

## Repository layout

```text
backend/        FastAPI app, config, and engines
frontend/       Zero-build studio UI
scripts/        Developer utilities (environment check, dev server)
tests/          Offline test suite and fake engines
.github/        CI workflow, issue forms, PR template
docs/           Architecture, installation, API, troubleshooting, screenshots
models/         Downloaded model weights (gitignored)
outputs/        Generated audio (gitignored)
uploads/        Temporary uploads (gitignored)
```

## Model licenses

| Model | License | Notes |
| --- | --- | --- |
| `YeeNyunn/nara-sar` | Apache-2.0 | Includes Meta omniASR attribution; see model `NOTICE` |
| `tencent/Hy-MT3-7B` | Upstream license | Verify before redistribution |
| `YeeNyunn/nara-mini-v1` | Apache-2.0 | Kokoro-based; retain Nara/Kokoro notices |
| `aungzaythant/Howard-0.6B` | Apache-2.0 | Qwen3-TTS base; optional/experimental |

This repository's source code is MIT licensed (see [LICENSE](LICENSE)). Model
weights remain under their upstream licenses and are not distributed here.

## Roadmap

- [x] Phase 0 — environment preflight and model-contract verification
- [x] Phase 1 — repository scaffold and metadata
- [x] Phase 2 — backend foundation
- [x] Phase 3 — audio normalization + ASR
- [x] Phase 4 — Hy-MT3 streaming translation
- [x] Phase 5 — TTS
- [x] Phase 6 — studio frontend
- [x] Phase 7 — model setup + Windows launcher
- [x] Phase 8 — hardening, tests, CI
- [x] Phase 9 — documentation and release preparation
- [x] Phase 10 (Stage 1) — training-data staging + prep pipeline
- [x] Phase 10 (Stage 2) — LoRA training + ONNX export engines

## Credits

Powered by Nara SAR. Built with FastAPI, llama.cpp, ONNX Runtime, and
Transformers. See [docs/architecture.md](docs/architecture.md) for full
attribution and third-party notices.
