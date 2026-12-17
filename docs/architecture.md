# Architecture

Nara-Hy Studio is a local-first speech-to-speech studio:

```
Browser (16 kHz mono WAV)
        │  POST /api/asr
        ▼
Nara SAR (CPU, ONNX INT8, 0 GB VRAM)
        │  editable transcript
        ▼
Hy-MT3-7B (GPU; GGUF or Transformers NF4)
        │  SSE token stream
        ▼
Nara Mini v1 (CPU, ONNX)  or  Howard-0.6B (GPU, optional)
        │  WAV
        ▼
Browser player / download
```

All model execution happens on the local machine. The browser never sends audio
or text to a remote service. `setup_models.py` is the only network-dependent
step, and only once.

## Request flow and concurrency

The server runs as a single Uvicorn process (`--workers 1`) because one process
must own the GPU model and its VRAM budget. Blocking model work never runs on the
event loop:

| Work | Execution |
| --- | --- |
| ASR subprocess | `asyncio.to_thread` around a bounded subprocess call |
| TTS subprocess | `asyncio.to_thread`; serialized by the TTS engine lock |
| Translation | Producer thread pushes tokens into an `asyncio.Queue`; the SSE generator drains it |
| GPU access | `asyncio.Semaphore(1)` serializes translation across browser tabs |
| Startup checks | Small filesystem/disk check; never loads model weights |

Cancellation is cooperative: closing the SSE response sets a
`threading.Event`, the producer stops at the next token, and the handler joins
the thread with a timeout. `POST /api/system/unload-gpu` releases the
translation model and the optional Howard voice, then reports freed VRAM.

Uploads are normalized to 16 kHz mono WAV before ASR. Files are written with a
sanitized name under `uploads/`, removed after transcription, and generated
audio is name-allowlisted and path-contained inside `outputs/`.

## Backend selection

`MT_BACKEND` controls translation:

1. `gguf` — use the local `Hy-MT3-*.gguf` file via `llama-cpp-python`. Highest
   priority, lowest setup cost on Windows.
2. `transformers` — load `tencent/Hy-MT3-7B` with 4-bit NF4. Requires CUDA
   PyTorch, `transformers`, `bitsandbytes`, and `accelerate`.
3. `auto` (default) — prefer GGUF when a local GGUF file is present; otherwise
   use the Transformers snapshot when available. If neither exists, the engine
   stays unloaded and endpoints return a clear "not available" error.

The active backend, and any startup warnings, are exposed by
`GET /api/system/status`.

## Verified environment (Phase 0)

| Item | Value |
| --- | --- |
| OS | Windows 11/10, PowerShell |
| GPU | NVIDIA GeForce RTX 4070, 12,282 MiB VRAM, driver 610.88 (CUDA UMD 13.3) |
| Python | 3.12.16 in `.venv` (managed with `uv`; system Python 3.14 is not used) |
| ffmpeg | 9.1 (Scoop, Gyan build) — required for mp3/m4a/webm/mp4 uploads |
| Git | 2.56.1 |

## Model contracts (verified against the Hugging Face repos)

These are the real interfaces. Do not trust older CLI assumptions.

### 1. STT — `YeeNyunn/nara-sar`

* License: Apache-2.0 (upstream Meta omniASR-CTC-300M, Apache-2.0).
* Architecture: CTC acoustic model (0.3B) + bilingual character LM + Burmese
  syllable constraints. No `transformers.pipeline()` support.
* Runner: `transcribe.py` at the repository root.
* Required files for the default INT8 CPU path:
  * `transcribe.py`, `sar.json`, `sar_acoustic.py`, `sar_decoder.py`,
    `sar_syllables.py`, `tokenizer.model`, `language.lm`
  * `onnx/acoustic.onnx` (≈366 MB)
* Optional full-precision path: `onnx/acoustic-fp32.onnx` (≈1.3 GB),
  `--precision fp32`.
* CLI contract:

  ```text
  python transcribe.py --audio <wav> [--model-dir <dir>] [--backend onnx|torch]
                       [--precision int8|fp32] [--threads N] [--json]
  ```

  * Defaults: `--backend onnx`, `--precision int8`, `--threads 2`.
  * `--json` prints one JSON object with keys:
    `text`, `audio_seconds`, `chunks`, `backend`, `precision`, `elapsed_seconds`.
  * Without `--json` it prints the transcript text.
  * On failure: exit code 1 and `Nara SAR: <reason>` on stderr.
  * Input limits enforced by the runner: 0.25 s – 30 min, ≤256 MiB,
    1–8 channels, 8–192 kHz.
* Runtime dependency pins from the model release: `numpy==1.26.4`,
  `onnxruntime==1.31.1`, `soundfile==0.14.0`.
* Tested upstream on Python 3.11; Python 3.12 is used here and is compatible
  with the pinned wheels. Verify after install.

### 2. MT — `tencent/Hy-MT3-7B` / `tencent/Hy-MT3-7B-GGUF`

* License: see upstream `LICENSE.txt` (verify before redistribution claims).
* Context window: **8192 tokens**.
* Official default translation prompt (English):

  ```text
  Translate the following text into {target_lang}. Note that you should only output the translated result without any additional explanation:

  {source_text}
  ```

  `target_lang` must be a full language name (for example `English`,
  `Burmese`, `Japanese`).
* Recommended sampling from the model card:

  ```json
  {"temperature": 0.7, "top_p": 0.6, "top_k": 20,
   "repetition_penalty": 1.05, "max_tokens": 4096}
  ```

* **GGUF availability (verified):**

  | File | Size |
  | --- | --- |
  | `Hy-MT3-7B-IQ2.gguf` | ≈3.9 GB |
  | `Hy-MT3-7B-Q4_K_M.gguf` | ≈5.1 GB |
  | `Hy-MT3-7B-Q8_0.gguf` | ≈8.7 GB |

  There is **no Q5_K_M file**. The default quant is **Q4_K_M** (best
  quality/headroom balance for 12 GB VRAM). Q8_0 leaves too little VRAM for a
  stable 8192-token KV cache.
* Transformers backend: `tencent/Hy-MT3-7B` with 4-bit NF4
  (`bitsandbytes`), BF16 compute on Ada (RTX 4070), FP16 fallback.

### 3. TTS (default) — `YeeNyunn/nara-mini-v1`

* License: Apache-2.0; Kokoro-based, four preset voices.
* Runner: `synthesize.py` at the repository root.
* CLI contract:

  ```text
  python synthesize.py --voice {shoon|thazin|ko-banyar|htet-myat}
                       --text "<text>" --output <wav>
                       [--model-dir <dir>] [--threads N] [--no-normalize-numbers]
  ```

  * Default `--model-dir` is `<repo>/onnx`; each voice lives in `onnx/<voice>/`
    with `encoder.onnx`, `decoder.onnx`, `voice.json`.
  * Output: 24 kHz mono 16-bit PCM WAV.
  * Requires the `frontend/` package from the model repository on `sys.path`
    (the runner is invoked with the model directory as CWD).
* Extra runtime dependencies (already in `requirements.txt`):
  `misaki==0.9.4`, `phonemizer-fork==3.3.2`, `espeakng-loader==0.2.4`.
* Voices use their own network and voicepack; ~173 MB per voice.

### 4. TTS (optional GPU) — `aungzaythant/Howard-0.6B`

* License: Apache-2.0 (base: Qwen/Qwen3-TTS-12Hz-0.6B-Base).
* Architecture: Qwen3-TTS fine-tune with a 12 Hz speech tokenizer; supports
  Burmese/English code-switching and voice cloning from a short reference clip.
* Files: `model.safetensors` (≈1.8 GB), `speech_tokenizer/`,
  `tokenizer_config.json`, `vocab.json`, `merges.txt`, plus GGUF/MLX variants.
* **Important:** the blueprint's `pipeline("text-to-speech")` assumption is
  unverified for this model. There is no custom modeling code in the repo, so
  support depends on the installed `transformers` version. Treat Howard as an
  **experimental, opt-in** engine behind `HOWARD_ENABLED=1`, with a graceful
  error path. Do not let it block the default Nara Mini flow.
* Voice cloning requires a reference recording + transcript; the UI must not
  imply a default cloned voice.

## Myanmar fine-tuning (Phase 10)

Training is optional and isolated from inference: `requirements-train.txt`
(torch CUDA, transformers, peft, datasets, accelerate, sentencepiece) is
never installed by the base requirements, and the training stack is imported
lazily so CI and the app run without it.

```
raw audio (data/raw)
  -> scripts/prep_myanmar_data.py   slice 5-15 s, auto-transcribe (Nara SAR),
                                    export staged edits to review list
  -> manual clean (Unicode UTF-8, not Zawgyi)
  -> data/myanmar_sar/transcripts.jsonl + data/myanmar_sts/pairs.jsonl
  -> scripts/train_sar.py / scripts/train_sts.py   LoRA adapter
  -> merge_and_export_{sar,sts} (backend/training.py)   merged/ + model.onnx
  -> app engines load the ONNX export when present
```

* **Staging:** UI edits and recordings are staged as JSONL rows
  (`source`, `target`, `task`, `timestamp`) under `data/staging/` and
  `data/myanmar_sar/`. Dedupe keeps one row per identical `source`+`target`
  pair and the latest row by timestamp per `source`; `review.jsonl` is never
  overwritten.
* **SAR:** LoRA over a Burmese-capable CTC base (`facebook/mms-300m` default)
  trained with CTC loss; merged and exported as `model.onnx` +
  `vocab.json`/`tokenizer.json`. `OnnxCtcASREngine` runs it with greedy CTC
  decoding (collapse repeats, drop blanks) on 16 kHz mono audio.
* **STS:** LoRA over a multilingual embedding base
  (`intfloat/multilingual-e5-small` default) with an in-batch contrastive
  loss; merged and exported as `model.onnx` + tokenizer. `OnnxStsEngine`
  mean-pools `last_hidden_state` under the attention mask and scores cosine
  similarity.
* **Selection:** `_default_asr_model_dir()` prefers
  `NARA_SAR_FINETUNED_DIR` (`models/nara-sar-finetuned`) when it contains
  `model.onnx`; otherwise the upstream Nara SAR directory (and its
  `transcribe.py` runner) is used unchanged. `STS_MODEL_DIR` points at the
  STS export. Missing or incomplete exports fall back gracefully.
* **GGUF:** reported as skipped for CTC/encoder bases; ONNX is the app path.
* **Offline tests:** configs/validation, JSONL loaders, dry-run plans,
  missing-dependency hints, export verification, engine selection, CTC
  decoding and STS pooling are tested with fakes — no torch or GPU in CI.

## Runtime decisions

| Decision | Reason |
| --- | --- |
| GGUF `Q4_K_M` is the default MT backend | Official quant exists, ~5.1 GB VRAM, avoids `bitsandbytes` Windows build issues, leaves room for KV cache |
| Transformers NF4 is the fallback | Works when `llama-cpp-python` has no prebuilt wheel; uses BF16 on Ada |
| Torch is an optional dependency | ASR (ONNX), TTS (ONNX), and GGUF MT do not need PyTorch; keeps base install and CI light |
| `onnxruntime==1.31.1`, `numpy==1.26.4`, `soundfile==0.14.0` | Exact pins from the Nara SAR release |
| `--workers 1` | One process must own the single GPU model and VRAM budget |
| `gpu_semaphore = asyncio.Semaphore(1)` | Serializes GPU generation across browser tabs |
| `PYTHONUTF8=1` on every subprocess | Burmese Unicode must survive Windows `cp1252` pipes |
| Default TTS = Nara Mini (CPU) | 0 GB VRAM; Howard is opt-in |

## VRAM budget (RTX 4070 12 GB)

| Component | VRAM |
| --- | --- |
| Hy-MT3-7B Q4_K_M weights | ≈5.1 GB |
| KV cache (8k context) + CUDA context | ≈2.5–4.0 GB |
| Nara SAR (ONNX CPU) | 0 GB |
| Nara Mini v1 (ONNX CPU) | 0 GB |
| Howard-0.6B (optional, BF16) | ≈2.5–3.5 GB |
| **Typical total (Nara path)** | **≈8–9 GB** |
| **With Howard loaded** | **≈10.5–12 GB — guard required** |

## Known deviations from the blueprint

1. Default GGUF filename changed from `Q5_K_M` to `Q4_K_M` (Q5 does not exist).
2. Hy-MT3 prompt whitespace corrected to the official template.
3. Model CLI contracts replaced with the verified flags above.
4. Howard's `transformers` pipeline support is treated as unverified/optional.
5. PyTorch moved out of the base requirements (optional backends).
6. Upload filenames, history rendering, and output audio paths are sanitized;
   see `backend/paths.py`.
