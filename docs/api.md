# HTTP API

The FastAPI server exposes a small JSON API plus Server-Sent Events (SSE) for
streaming translation. Interactive documentation is available at `/docs`
(Swagger UI) and `/redoc` while the server runs.

Base URL: `http://127.0.0.1:8000` (override the port with `NARA_HY_PORT`).

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Liveness probe |
| GET | `/health` | Alias of `/healthz` for conventional probes |
| GET | `/api/system/status` | RAM/GPU telemetry, model readiness, warnings |
| POST | `/api/system/preload` | Load the translation model now |
| POST | `/api/system/unload-gpu` | Free translation + Howard VRAM |
| POST | `/api/asr` | Transcribe an uploaded audio file |
| POST | `/api/translate/stream` | Stream a translation as SSE |
| POST | `/api/tts` | Synthesize speech |
| GET | `/api/audio/{filename}` | Download generated audio |
| GET | `/` | Studio frontend |
| GET | `/static/*` | Frontend assets |

## Limits

| Setting | Default |
| --- | --- |
| `MAX_UPLOAD_MB` | 50 |
| `MAX_AUDIO_SECONDS` | 600 |
| `MAX_TEXT_CHARS` | 8000 |

Requests over a limit return HTTP `413`.

## `GET /healthz`

No models are touched; safe for container/process probes. `/health` is an
identical alias for tools that expect that path.

```json
{"status": "ok", "version": "0.1.0", "uptime_seconds": 42.3}
```

## `GET /api/system/status`

```json
{
  "ram_used_gb": 12.4,
  "ram_total_gb": 63.9,
  "cpu_threads": 12,
  "uptime_seconds": 42.3,
  "gpu": {
    "available": true,
    "name": "NVIDIA GeForce RTX 4070",
    "vram_used_gb": 6.1,
    "vram_total_gb": 11.99,
    "free_vram_gb": 5.89
  },
  "models": {
    "asr_ready": true,
    "mt_loaded": true,
    "mt_backend": "gguf (Hy-MT3-7B-Q4_K_M.gguf)",
    "tts_nara_ready": true,
    "tts_howard_available": false
  },
  "voices": {"shoon": "Shoon", "thazin": "Thazin", "ko-banyar": "Ko Banyar", "htet-myat": "Htet Myat"},
  "warnings": []
}
```

`warnings` lists missing models or low disk space. It is empty when everything
is ready.

## `POST /api/system/preload`

Loads the translation model synchronously. Can take tens of seconds on first
run.

```json
{"status": "loaded", "backend": "gguf (Hy-MT3-7B-Q4_K_M.gguf)"}
```

Errors: `503` model files missing, `502` backend failed to load.

## `POST /api/system/unload-gpu`

Releases the translation model and the optional Howard GPU voice.

```json
{"status": "unloaded", "freed_gb": 5.4}
```

## `POST /api/asr`

Multipart upload. The field must be named `file`.

```bash
curl -X POST http://127.0.0.1:8000/api/asr \
  -F "file=@sample.wav"
```

Response:

```json
{"transcript": "မင်္ဂလာပါ", "duration_seconds": 3.2}
```

Accepted formats: `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, `.flac`, `.mp4`.
Non-WAV input is normalized to 16 kHz mono WAV with ffmpeg.

Errors:

| Status | Cause |
| --- | --- |
| `400` | Empty file, undecodable audio, or audio too long |
| `413` | File exceeds `MAX_UPLOAD_MB` |
| `415` | Unsupported extension |
| `502` | Transcription failed in the model runner |
| `503` | Model files are missing |

## `POST /api/translate/stream`

JSON body:

```json
{"text": "Hello world", "target_lang": "Burmese"}
```

`target_lang` is a full language name (`English`, `Burmese`, `Japanese`, …).

The response is `text/event-stream`. Each SSE event is a JSON object on a
`data:` line:

```text
data: {"token": "မင်္ဂ"}

data: {"token": "လာပါ"}

data: {"done": true}
```

On failure the stream ends with:

```text
data: {"error": "Translation failed unexpectedly. Check the server log for details."}
```

Client guidance:

- Append `token` values in order.
- Stop on `done`, or on the first `error`.
- Cancelling the request stops generation and releases the GPU.

Errors before the stream starts: `413` text too long, `422` invalid body.

## `POST /api/tts`

JSON body:

```json
{"text": "မင်္ဂလာပါ", "voice": "shoon", "engine": "nara-mini"}
```

| Field | Values |
| --- | --- |
| `text` | Up to `MAX_TEXT_CHARS` |
| `voice` | `shoon`, `thazin`, `ko-banyar`, `htet-myat` |
| `engine` | `nara-mini` (CPU, default) or `howard-gpu` (optional) |

Response:

```json
{
  "audio_url": "/api/audio/tts_0f540133e9.wav",
  "voice": "shoon",
  "engine": "nara-mini",
  "duration_seconds": 3.08
}
```

Errors: `413` text too long, `415` unknown voice, `502` synthesis failed,
`503` engine unavailable (for example Howard not installed).

## `GET /api/audio/{filename}`

Serves generated WAV files. Only names matching
`tts_<10 hex>.wav` are accepted; anything else returns `404`. Files are
path-contained inside `outputs/`.

## Error format

FastAPI errors use:

```json
{"detail": "Uploaded file is empty."}
```

Unhandled server errors return a generic message and a request ID, never a
traceback. Request IDs also appear in the `X-Request-ID` response header and the
server log.
