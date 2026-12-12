# Nara-Hy Studio

Local-first Burmese ↔ English speech studio for Windows, powered by
[Nara SAR](https://huggingface.co/YeeNyunn/nara-sar) (STT),
[Hy-MT3-7B](https://huggingface.co/tencent/Hy-MT3-7B) (translation), and
[Nara Mini v1](https://huggingface.co/YeeNyunn/nara-mini-v1) (TTS).

> **Status:** Phase 8. The studio is usable end to end, with one-command model
> setup (`setup_models.py`), a Windows launcher (`run.bat`), and an offline CI
> suite. Record or upload audio, transcribe with Nara SAR, stream Hy-MT3
> translations, and synthesize speech with four Nara voices (or optional
> Howard GPU), with live telemetry.

## Why

- **100% local.** Audio and text never leave the machine after models are
  downloaded.
- **Tuned for a 12 GB NVIDIA GPU + 64 GB RAM.** STT and default TTS run on CPU;
  only translation uses VRAM.
- **Zero-build UI.** FastAPI + plain HTML/CSS/JS with streaming translations.

## Pipeline

```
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

See [docs/architecture.md](docs/architecture.md) for the verified model
contracts, VRAM budget, and design decisions.

## Hardware target

| Component | Target |
| --- | --- |
| GPU | NVIDIA RTX 4070 / 3060 12 GB (CUDA, BF16 on Ada) |
| RAM | 64 GB recommended; 16 GB minimum for the Nara-only path |
| OS | Windows 11/10 (PowerShell) |
| Python | 3.12 |

## Quick start (development environment)

```powershell
# 1. Python 3.12 virtual environment (uv is optional but fast)
py -3.12 -m venv .venv          # or: uv venv --python 3.12 .venv
.\.venv\Scripts\activate
python -m pip install -U pip

# 2. PyTorch with CUDA (only needed for the NF4 backend / Howard TTS)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Core dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 4. ffmpeg (for mp3/m4a/webm/mp4 uploads; microphone input does not need it)
scoop install ffmpeg

# 5. Optional translation backends (choose one)
pip install -r requirements-gguf.txt   # recommended: prebuilt CUDA 12.4 wheel
# or (requires CUDA PyTorch first)
pip install -r requirements-mt.txt     # Transformers 4-bit NF4
```

Check the environment:

```powershell
python scripts/check_env.py
```

### Models

Models are not committed to this repository.

```powershell
python setup_models.py                            # STT + TTS + GGUF Q4_K_M
python setup_models.py --mt-backend transformers  # NF4 safetensors instead
python setup_models.py --include-howard           # optional GPU TTS
python setup_models.py --dry-run                  # plan + disk estimate only
python setup_models.py --skip-stt --skip-tts      # translation only
```

`setup_models.py` prints a disk-space estimate before downloading, retries
transient network errors, and verifies every required file afterwards. Re-run
it at any time to resume; complete files are skipped.

### Run

```powershell
.\run.bat                 # launcher: checks the venv, starts Uvicorn, opens the browser
.\scripts\dev.ps1 -Open   # development server with backend reload
.\scripts\dev.ps1 -Port 8010 -NoReload
```

`run.bat` opens `http://127.0.0.1:8000` once `/healthz` responds. Override the
port with `NARA_HY_PORT` (and skip the browser with `NARA_HY_NO_BROWSER=1`).

### Test and lint

The suite is fully offline: every model engine is mocked, so no weights, CUDA,
or network access are required.

```powershell
python -m ruff check .
python -m pytest
```

CI runs the same commands on `windows-latest` with Python 3.12 using
`requirements-ci.txt` (no torch, llama.cpp, or onnxruntime).

## Security model

- Binds to `127.0.0.1` by default and only accepts loopback CORS origins.
- Uploads are streamed against `MAX_UPLOAD_MB`, sanitized, and deleted after
  transcription; generated audio is name-allowlisted and path-contained.
- Unhandled errors return a generic message plus a request ID, never a
  traceback. Transcripts are not logged unless `LOG_TRANSCRIPTS=1`.

## Model licenses

| Model | License | Notes |
| --- | --- | --- |
| `YeeNyunn/nara-sar` | Apache-2.0 | Includes Meta omniASR attribution; see model `NOTICE` |
| `tencent/Hy-MT3-7B` | Upstream license | Verify before redistribution |
| `YeeNyunn/nara-mini-v1` | Apache-2.0 | Kokoro-based; retain Nara/Kokoro notices |
| `aungzaythant/Howard-0.6B` | Apache-2.0 | Qwen3-TTS base; optional/experimental |

This repository's source code is MIT licensed (see [LICENSE](LICENSE)). Model
weights remain under their upstream licenses.

## Repository layout

```text
backend/        FastAPI app, config, and engines
frontend/       Zero-build studio UI
scripts/        Developer utilities (environment check, dev server)
tests/          Offline test suite and fake engines
.github/        CI workflow, issue forms, PR template
docs/           Architecture, installation, API, troubleshooting
models/         Downloaded model weights (gitignored)
outputs/        Generated audio (gitignored)
uploads/        Temporary uploads (gitignored)
```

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
- [ ] Phase 9 — docs and GitHub release

## Credits

Powered by Nara SAR. Built with FastAPI, llama.cpp, ONNX Runtime, and
Transformers. See [docs/architecture.md](docs/architecture.md) for full
attribution and third-party notices.
