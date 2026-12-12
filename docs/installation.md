# Installation

Nara-Hy Studio runs fully offline on Windows 10/11. This guide takes a clean
machine to a working studio. It uses PowerShell; all commands are run from the
repository root.

## 1. Prerequisites

| Requirement | Notes |
| --- | --- |
| Windows 10/11 | PowerShell 5.1 or 7+ |
| Python 3.12 | `py -3.12 --version` must work |
| NVIDIA GPU + driver | 12 GB VRAM recommended; CUDA 12.x driver |
| ffmpeg | Only needed for compressed uploads (mp3/m4a/webm/mp4) |
| ~12 GB disk | ~6.5 GB models + temp/working space |

Install ffmpeg with Scoop, winget, or a manual build:

```powershell
scoop install ffmpeg
# or
winget install Gyan.FFmpeg
```

`ffmpeg -version` should print a version.

## 2. Create the virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

You can also skip activation and call `.\.venv\Scripts\python.exe` directly.

## 3. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

This installs FastAPI, ONNX Runtime (STT/TTS), audio I/O, the model downloader,
and the Burmese/English phonemizer stack. It intentionally does **not** install
PyTorch.

### Translation backend (choose one)

**GGUF (recommended).** Prebuilt CUDA wheel, no compiler required:

```powershell
python -m pip install -r requirements-gguf.txt
```

Verify CUDA offload:

```powershell
python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
```

It should print `True`.

**Transformers NF4 (alternative).** Install CUDA PyTorch first, then the extra
requirements:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-mt.txt
```

### Development tools (optional)

```powershell
python -m pip install -r requirements-dev.txt
```

## 4. Download the models

```powershell
python setup_models.py
```

This downloads Nara SAR (STT), Nara Mini v1 (TTS), and Hy-MT3-7B Q4_K_M (GGUF).
It prints a disk estimate first, retries transient failures, and verifies every
required file. Re-running resumes incomplete downloads.

Useful variants:

```powershell
python setup_models.py --dry-run                  # plan only, no download
python setup_models.py --mt-backend transformers  # NF4 safetensors instead of GGUF
python setup_models.py --include-howard           # optional experimental GPU TTS
python setup_models.py --skip-stt --skip-tts      # translation only
python setup_models.py --help                     # all options
```

## 5. Verify the environment

```powershell
python scripts/check_env.py
```

A healthy setup ends with `Result: ready.` Missing models print `[FAIL]` lines
with the exact path to check.

## 6. Run the studio

```powershell
.\run.bat
```

The launcher checks the virtual environment, starts Uvicorn on
`http://127.0.0.1:8000`, waits for `/healthz`, then opens your browser.

| Setting | Effect |
| --- | --- |
| `NARA_HY_PORT=8010` | Use another port |
| `NARA_HY_NO_BROWSER=1` | Do not open a browser |

For development with auto-reload:

```powershell
.\scripts\dev.ps1 -Open
```

## 7. First-run notes

- The first translation loads the GGUF model into VRAM and can take 10–60 s.
  Later requests are fast. Set `MT_PRELOAD=1` to load at startup.
- STT and the default TTS run on CPU; only translation uses the GPU.
- Generated audio is stored in `outputs/` and cleaned up after
  `OUTPUT_RETENTION_HOURS` (default 24 h).

## Updating

```powershell
git pull
python -m pip install -r requirements.txt
python setup_models.py
```

See [troubleshooting.md](troubleshooting.md) if a step fails, and
[api.md](api.md) to use the HTTP API directly.
