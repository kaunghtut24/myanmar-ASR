# Troubleshooting

Start with the environment check — it prints the exact missing file or
dependency:

```powershell
python scripts/check_env.py
```

## Translation / GPU

### `Hy-MT3 is not available` or `mt_backend: unavailable`

- Confirm the GGUF file exists: `dir models\hy-mt3-7b-gguf\*.gguf`.
- Run `python setup_models.py` to resume a partial download.
- With the Transformers backend, make sure `MT_BACKEND=transformers` and the
  NF4 files are under `models/hy-mt3-7b`.

### `llama-cpp-python` will not install

On Windows with Python 3.12, use the prebuilt CUDA 12.4 wheel:

```powershell
python -m pip install -r requirements-gguf.txt
```

If you need a newer version, install the Visual Studio Build Tools (C++ workload)
and CUDA toolkit, then build:

```powershell
$env:CMAKE_ARGS="-DGGML_CUDA=on"
python -m pip install llama-cpp-python --no-binary llama-cpp-python --upgrade
```

### CUDA / driver mismatch

- Update the NVIDIA driver. CUDA 12.x wheels work with newer 12.x/13.x drivers.
- `python -c "import torch; print(torch.cuda.is_available())"` should print
  `True` for the NF4/Howard paths.
- GGUF does not need the CUDA toolkit — only a working driver and GPU offload.

### `bitsandbytes` build or import failure

The NF4 path is optional. Use GGUF instead; it avoids `bitsandbytes` entirely.
If you need NF4, install the CUDA PyTorch build first, then
`pip install -r requirements-mt.txt`.

### Out of memory (OOM) during translation

- Lower `MT_CONTEXT_WINDOW` (for example `4096`).
- Close other GPU apps, or click **Free VRAM** in the studio
  (`POST /api/system/unload-gpu`).
- Keep Q4_K_M; Q8_0 leaves too little room for the KV cache on 12 GB.

### First translation is slow

The model loads into VRAM on first use (10–60 s). Set `MT_PRELOAD=1` to load at
startup, or call `POST /api/system/preload` before translating.

## Audio

### `ffmpeg not found`

Compressed uploads need ffmpeg on `PATH`. Install it and reopen the terminal:

```powershell
scoop install ffmpeg
ffmpeg -version
```

Microphone recordings are already 16 kHz mono WAV and do not require ffmpeg.

### `Audio must be between 0.25 seconds and 30 minutes`

Trim the clip, or raise `MAX_AUDIO_SECONDS` (max 1800).

### Transcription returns empty text

- Check the clip has audible speech and is not silent.
- Verify Nara SAR is ready: `python scripts/check_env.py`.
- Try a WAV file to rule out a decode issue.

## TTS

### `Howard-0.6B is not available`

Howard is experimental and opt-in. Install it with
`python setup_models.py --include-howard` and a CUDA PyTorch + Transformers
stack. The default Nara Mini voices work without it.

### `Insufficient VRAM` for Howard

Free the translation model first, or lower
`MIN_FREE_VRAM_GB_FOR_GPU_TTS`. Howard shares the 12 GB budget with Hy-MT3.

## Server

### `[Errno 10048] address already in use`

Another process owns the port. Use another one:

```powershell
$env:NARA_HY_PORT=8010
.\run.bat
```

### Unicode / `charmap` errors in the console

Set UTF-8 in the current shell:

```powershell
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
```

The app already sets UTF-8 for its subprocesses; this helps ad-hoc commands.

### Browser opens before the server is ready

The launcher waits for `/healthz`. If it opened anyway, reload after a few
seconds. Check the console output for startup errors.

### Reset generated audio

Delete `outputs/*.wav` and `uploads/*`. Both directories are gitignored and are
recreated automatically.
