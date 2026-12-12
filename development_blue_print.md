Here is a complete, production-ready local web application (**Nara-Hy Studio**) engineered specifically for a **Windows 11/10 PC with 64 GB System RAM and a 12 GB NVIDIA GPU**.

---

### 1. Architectural Upgrades Over the Colab T4 Blueprint

Moving from a disposable Colab T4 runtime to a persistent **Windows 12 GB VRAM + 64 GB RAM** workstation changes several core engineering decisions:

| Layer | Colab T4 Blueprint | Local Windows Workstation (12 GB VRAM / 64 GB RAM) | Why This Matters |
| :--- | :--- | :--- | :--- |
| **Translation (`tencent/Hy-MT3-7B`)** | 4-bit NF4 (`bitsandbytes`), forced `float16` | **Dual Driver:**<br>1. **GGUF (`Q5_K_M` / `Q4_K_M`)** via `llama-cpp-python` *(Recommended on Windows)*<br>2. **4-bit NF4 (`bitsandbytes`)** with **auto-detected `bfloat16` / `float16`** | `Hy-MT3-7B` has an official GGUF repo (`tencent/Hy-MT3-7B-GGUF`) and 8192-token context. On Windows, GGUF `Q5_K_M` (~5.5 GB VRAM) avoids `bitsandbytes` Windows build quirks, yields faster token/sec, and leaves **~6.5 GB VRAM** free. If using `transformers`, RTX 30/40-series 12 GB cards natively support `bfloat16`, unlike the Turing T4. |
| **STT (`YeeNyunn/nara-sar`)** | Basic 2-thread CLI | **CPU Worker + Warm OS File Cache + Auto `--threads`** | `nara-sar` (0.3B params, fine-tuned from `omniASR-CTC-300M`) has no `transformers` `pipeline()` integration and expects its supplied `transcribe.py` runner. Your **64 GB RAM** keeps ONNX weights pinned in Windows file cache while running 8–12 CPU threads at **0 GB VRAM**. |
| **TTS (`YeeNyunn/nara-mini-v1` / `Howard-0.6B`)** | Basic CLI / T4 FP16 | **Nara Mini v1 (CPU ONNX, 0 GB VRAM)** + **On-Demand `Howard-0.6B` (GPU)** | `nara-mini-v1` provides 4 voices (`shoon`, `thazin`, `ko-banyar`, `htet-myat`) at 24 kHz mono on CPU. Optional `aungzaythant/Howard-0.6B` (~910M params, ~2.5–4 GB VRAM) fits concurrently in 12 GB VRAM (~8.5 GB combined) with an automatic VRAM guard. |
| **Audio Capture & Windows I/O** | File-based WAV only | **Browser 16 kHz Mono PCM WAV Recorder + `PYTHONUTF8=1`** | Browser records directly to 16 kHz mono WAV via Web Audio API (zero `ffmpeg` latency for mic input). All Windows subprocesses force `PYTHONUTF8=1` so Burmese Unicode (`မြန်မာစာ`) never crashes Windows `cp1252` pipes. |
| **UI / UX** | Notebook cells | **Zero-build FastAPI Studio UI** (Streaming SSE, Editable Transcript, Live VRAM/RAM HUD, Waveform) | Instant local launch via `run.bat` with no Node.js build chain, plus Windows native `Myanmar Text` / `Noto Sans Myanmar` typography and one-click GPU memory unload. |

---

### 2. Estimated Resource Budget (Windows 12 GB VRAM / 64 GB RAM)

| Component | Model | Execution Target | VRAM Usage | System RAM Usage |
| :--- | :--- | :--- | :--- | :--- |
| **STT (ASR)** | `YeeNyunn/nara-sar` | CPU (ONNX, 8–12 threads) | `0.0 GB` | `~1.5 GB` |
| **Translation** | `tencent/Hy-MT3-7B` (`Q5_K_M` GGUF or 4-bit NF4) | CUDA GPU (100% layers offloaded) | `~5.2 – 5.8 GB` | `~1.2 GB` |
| **TTS (Default)** | `YeeNyunn/nara-mini-v1` | CPU (ONNX, 4–8 threads) | `0.0 GB` | `~0.6 GB` |
| **TTS (Optional)** | `aungzaythant/Howard-0.6B` | CUDA GPU (FP16/BF16, lazy-loaded) | `~2.5 – 3.5 GB` | `~0.8 GB` |
| **KV Cache + OS Reserve** | Windows WDDM + PyTorch/CUDA Context + 8K Context | CUDA GPU | `~2.7 – 4.3 GB free` | `~59 GB free` |

---

### 3. Project Structure

```text
nara-hy-studio/
├── run.bat                     # One-click Windows launcher (UTF-8 + CUDA server)
├── setup_models.py             # Downloads Hy-MT3-7B (or GGUF), nara-sar, nara-mini-v1
├── requirements.txt            # Python dependencies
├── backend/
│   ├── __init__.py
│   ├── config.py               # Hardware-tuned settings (12GB VRAM, 64GB RAM)
│   ├── app.py                  # FastAPI API, SSE streaming, static frontend, telemetry
│   └── engines/
│       ├── __init__.py
│       ├── audio_utils.py      # 16kHz mono WAV normalizer & file upload converter
│       ├── asr_engine.py       # Nara SAR CPU runner (Windows UTF-8 safe)
│       ├── mt_engine.py        # Hy-MT3-7B (GGUF + Transformers NF4 dual backend + streaming)
│       └── tts_engine.py       # Nara Mini v1 + optional GPU Howard-0.6B
└── frontend/
    ├── index.html              # Studio UI
    ├── styles.css              # Dark/Light theme + Myanmar script typography
    └── app.js                  # 16kHz WAV Mic Recorder, Waveform, SSE client, History
```

---

### 4. Installation & Dependencies

#### `requirements.txt`
```txt
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
python-multipart>=0.0.12
pydantic>=2.9.0
psutil>=6.0.0
numpy>=1.26.4
soundfile>=0.12.1
scipy>=1.13.0
huggingface_hub>=0.26.0
onnxruntime>=1.19.2

# Transformers NF4 backend (blueprint compatible)
transformers>=5.6.0
accelerate>=1.1.0
bitsandbytes>=0.44.1
sentencepiece>=0.2.0

# Optional: For faster Windows GGUF inference (install CUDA wheel separately)
# llama-cpp-python>=0.3.2
```

> **Windows Installation Tip (CUDA PyTorch & optional `llama-cpp-python`):**
> ```powershell
> python -m venv .venv
> .\.venv\Scripts\activate
> # Install PyTorch with CUDA 12.4 first (adjust cu124/cu126 for your NVIDIA driver)
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
> pip install -r requirements.txt
> # Optional (Recommended for fastest 12GB VRAM performance via GGUF):
> pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
> ```
> Also install **`ffmpeg`** (`winget install Gyan.FFmpeg`) if you plan to upload `.mp3`, `.m4a`, or `.mp4` files (live microphone recording works without `ffmpeg`).

---

### 5. Model Setup Script (`setup_models.py`)

This downloads the models locally into `./models/` so the webapp runs **100% offline** afterward.

```python
import argparse
import os
import subprocess
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def run_pip_reqs(req_path: Path):
    if req_path.exists():
        print(f"[Setup] Installing dependencies from {req_path}...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_path)],
            check=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Download local STT, MT, and TTS models.")
    parser.add_argument(
        "--mt-backend",
        choices=["gguf", "transformers"],
        default="gguf",
        help="gguf = Hy-MT3-7B-GGUF Q5_K_M (fast on Windows 12GB); transformers = tencent/Hy-MT3-7B NF4",
    )
    parser.add_argument(
        "--gguf-quant",
        default="Hy-MT3-7B-Q5_K_M.gguf",
        help="GGUF filename in tencent/Hy-MT3-7B-GGUF (e.g. Hy-MT3-7B-Q4_K_M.gguf or Q5_K_M.gguf)",
    )
    parser.add_argument(
        "--include-howard",
        action="store_true",
        help="Also download optional GPU TTS model aungzaythant/Howard-0.6B",
    )
    args = parser.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Downloading YeeNyunn/nara-sar (STT)...")
    nara_sar_dir = MODELS_DIR / "nara-sar"
    snapshot_download(repo_id="YeeNyunn/nara-sar", local_dir=str(nara_sar_dir))
    run_pip_reqs(nara_sar_dir / "requirements.txt")

    print("2/3 Downloading YeeNyunn/nara-mini-v1 (TTS)...")
    nara_mini_dir = MODELS_DIR / "nara-mini-v1"
    snapshot_download(repo_id="YeeNyunn/nara-mini-v1", local_dir=str(nara_mini_dir))
    run_pip_reqs(nara_mini_dir / "requirements.txt")

    if args.mt_backend == "gguf":
        print(f"3/3 Downloading tencent/Hy-MT3-7B-GGUF ({args.gguf_quant})...")
        gguf_dir = MODELS_DIR / "hy-mt3-7b-gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        try:
            hf_hub_download(
                repo_id="tencent/Hy-MT3-7B-GGUF",
                filename=args.gguf_quant,
                local_dir=str(gguf_dir),
            )
        except Exception as e:
            print(f"[Warn] Exact filename {args.gguf_quant} failed ({e}). Downloading repo GGUF metadata...")
            snapshot_download(
                repo_id="tencent/Hy-MT3-7B-GGUF",
                local_dir=str(gguf_dir),
                allow_patterns=["*.json", "*Q4_K_M*", "*Q5_K_M*"],
            )
    else:
        print("3/3 Downloading tencent/Hy-MT3-7B (Full HF Safetensors for 4-bit NF4)...")
        mt_dir = MODELS_DIR / "hy-mt3-7b"
        snapshot_download(repo_id="tencent/Hy-MT3-7B", local_dir=str(mt_dir))

    if args.include_howard:
        print("4/4 Downloading optional GPU TTS aungzaythant/Howard-0.6B...")
        howard_dir = MODELS_DIR / "howard-0.6b"
        snapshot_download(repo_id="aungzaythant/Howard-0.6B", local_dir=str(howard_dir))

    print("\n✅ All selected models are ready in:", MODELS_DIR)


if __name__ == "__main__":
    main()
```

---

### 6. Backend Implementation (`backend/`)

#### `backend/__init__.py` & `backend/engines/__init__.py`
*(Leave both empty or add package docstrings.)*

#### `backend/config.py`
```python
import os
from pathlib import Path
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
UPLOADS_DIR = ROOT_DIR / "uploads"
FRONTEND_DIR = ROOT_DIR / "frontend"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    # Translation backend: "auto" (prefers GGUF if present, else Transformers NF4), "gguf", or "transformers"
    mt_backend: str = os.getenv("MT_BACKEND", "auto")
    mt_repo_id: str = os.getenv("MT_REPO_ID", "tencent/Hy-MT3-7B")
    mt_local_dir: Path = Path(os.getenv("MT_LOCAL_DIR", str(MODELS_DIR / "hy-mt3-7b")))
    mt_gguf_dir: Path = Path(os.getenv("MT_GGUF_DIR", str(MODELS_DIR / "hy-mt3-7b-gguf")))

    # Hy-MT3-7B generation defaults (from official blueprint)
    mt_max_new_tokens: int = int(os.getenv("MT_MAX_NEW_TOKENS", "2048"))
    mt_context_window: int = int(os.getenv("MT_CONTEXT_WINDOW", "8192"))
    mt_temperature: float = 0.7
    mt_top_p: float = 0.6
    mt_top_k: int = 20
    mt_repetition_penalty: float = 1.05

    # CPU models (Nara SAR + Nara Mini v1) tuned for multi-core Windows + 64 GB RAM
    nara_sar_dir: Path = Path(os.getenv("NARA_SAR_DIR", str(MODELS_DIR / "nara-sar")))
    nara_mini_dir: Path = Path(os.getenv("NARA_MINI_DIR", str(MODELS_DIR / "nara-mini-v1")))
    howard_dir: Path = Path(os.getenv("HOWARD_DIR", str(MODELS_DIR / "howard-0.6b")))

    cpu_threads: int = int(os.getenv("CPU_THREADS", str(max(4, min(12, (os.cpu_count() or 8) // 2)))))

    # VRAM Safety Guard (12 GB GPU)
    min_free_vram_gb_for_gpu_tts: float = 3.2


settings = Settings()
```

#### `backend/engines/audio_utils.py`
Normalizes any uploaded audio (`.wav`, `.flac`, `.mp3`, `.m4a`, `.webm`, `.ogg`) into **16 kHz Mono 16-bit PCM WAV** for `nara-sar`.

```python
import shutil
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def normalize_to_16k_mono_wav(input_path: Path, output_path: Path) -> Path:
    """
    Converts input audio into 16 kHz, mono, PCM_16 WAV required by Nara SAR.
    Uses soundfile + scipy first (no external binary needed for WAV/FLAC/OGG),
    and falls back to ffmpeg for MP3/M4A/WebM/MP4.
    """
    try:
        audio, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
        # Average channels to mono
        mono = np.mean(audio, axis=1)
        if sr != 16000:
            from math import gcd
            g = gcd(16000, sr)
            mono = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)

        # Peak-normalize gently if clipping or very quiet
        peak = np.max(np.abs(mono)) if mono.size > 0 else 0.0
        if peak > 1.0:
            mono = mono / peak

        sf.write(str(output_path), mono, 16000, subtype="PCM_16")
        return output_path
    except Exception as sf_err:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                f"Could not decode {input_path.name} with soundfile ({sf_err}) and ffmpeg is not in PATH. "
                "Install ffmpeg (`winget install Gyan.FFmpeg`) or upload WAV/FLAC."
            )
        cmd = [
            ffmpeg, "-y", "-i", str(input_path),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path
```

#### `backend/engines/asr_engine.py`
```python
import json
import os
import subprocess
import sys
from pathlib import Path
from backend.config import settings


class NaraSarASREngine:
    """
    Wraps YeeNyunn/nara-sar (0.3B CTC, Apache-2.0) running on multi-threaded CPU.
    Forces PYTHONUTF8=1 on Windows to guarantee clean Burmese Unicode stdout.
    """

    def __init__(self):
        self.model_dir: Path = settings.nara_sar_dir
        self.script_path: Path = self.model_dir / "transcribe.py"

    def is_ready(self) -> bool:
        return self.script_path.exists()

    def transcribe(self, wav_path: Path, precision: str = "fp32") -> str:
        if not self.is_ready():
            raise FileNotFoundError(
                f"Nara SAR not found at {self.model_dir}. Run `python setup_models.py` first."
            )

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = [
            sys.executable,
            str(self.script_path),
            "--audio", str(wav_path),
            "--precision", precision,
            "--threads", str(settings.cpu_threads),
            "--json",
        ]

        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.run(
            cmd,
            cwd=str(self.model_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            creationflags=creationflags,
        )

        if proc.returncode != 0:
            # Retry without --json in case user has an older transcribe.py revision
            fallback_cmd = [
                sys.executable,
                str(self.script_path),
                "--audio", str(wav_path),
                "--precision", precision,
                "--threads", str(settings.cpu_threads),
            ]
            proc = subprocess.run(
                fallback_cmd,
                cwd=str(self.model_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Nara SAR failed:\n{proc.stderr or proc.stdout}")
            return proc.stdout.strip()

        raw = proc.stdout.strip()
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return (payload.get("text") or payload.get("transcript") or "").strip()
        except json.JSONDecodeError:
            pass
        return raw


asr_engine = NaraSarASREngine()
```

#### `backend/engines/mt_engine.py`
Includes **both** the GGUF driver (best for Windows 12 GB VRAM) and the `transformers>=5.6.0` 4-bit NF4 driver (from the blueprint, upgraded with RTX `bfloat16`/`float16` auto-detection, safe `return_dict=True` chat templating, and token-by-token streaming!).

```python
import gc
import threading
from pathlib import Path
from typing import Generator, Optional
import torch
from backend.config import settings


def build_hy_mt3_prompt(source_text: str, target_lang: str) -> str:
    """Official Hy-MT3-7B prompt format (no system prompt)."""
    return (
        f"Translate the following text into {target_lang} . "
        f"Note that you should only output the translated result without any additional explanation:\n\n"
        f"{source_text}"
    )


def get_optimal_compute_dtype() -> torch.dtype:
    """Ampere/Ada 12GB GPUs (RTX 3060/4070) support native BF16; Turing/older use FP16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class HyMT3Engine:
    def __init__(self):
        self._lock = threading.Lock()
        self.backend_active: Optional[str] = None
        self.model = None
        self.tokenizer = None
        self.llama_cpp_model = None

    def _find_gguf_file(self) -> Optional[Path]:
        if not settings.mt_gguf_dir.exists():
            return None
        ggufs = sorted(settings.mt_gguf_dir.glob("*.gguf"))
        # Prefer Q5_K_M or Q4_K_M for optimal 12GB VRAM quality/headroom balance
        for pref in ("Q5_K_M", "Q4_K_M", "Q6_K", "Q8_0"):
            for f in ggufs:
                if pref.lower() in f.name.lower():
                    return f
        return ggufs[0] if ggufs else None

    def resolve_backend(self) -> str:
        if settings.mt_backend in ("gguf", "transformers"):
            return settings.mt_backend
        if self._find_gguf_file() is not None:
            try:
                import llama_cpp  # noqa: F401
                return "gguf"
            except ImportError:
                pass
        return "transformers"

    def is_loaded(self) -> bool:
        return self.model is not None or self.llama_cpp_model is not None

    def load(self) -> str:
        with self._lock:
            if self.is_loaded():
                return self.backend_active or "loaded"

            chosen = self.resolve_backend()
            if chosen == "gguf":
                gguf_path = self._find_gguf_file()
                if gguf_path is None:
                    raise FileNotFoundError(
                        f"No .gguf file found in {settings.mt_gguf_dir}. Run setup_models.py --mt-backend gguf."
                    )
                from llama_cpp import Llama

                self.llama_cpp_model = Llama(
                    model_path=str(gguf_path),
                    n_gpu_layers=-1,  # Offload all layers to 12 GB CUDA GPU
                    n_ctx=settings.mt_context_window,
                    n_threads=settings.cpu_threads,
                    flash_attn=True,
                    verbose=False,
                )
                self.backend_active = f"gguf ({gguf_path.name})"
                return self.backend_active

            # Transformers 4-bit NF4 driver (Blueprint-compatible)
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            source = str(settings.mt_local_dir) if settings.mt_local_dir.exists() else settings.mt_repo_id
            compute_dtype = get_optimal_compute_dtype()

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

            self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                source,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=compute_dtype,
                trust_remote_code=True,
            )
            self.model.eval()
            dtype_label = "BF16" if compute_dtype == torch.bfloat16 else "FP16"
            self.backend_active = f"transformers-nf4 ({dtype_label})"
            return self.backend_active

    def unload(self):
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.llama_cpp_model = None
            self.backend_active = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def translate_stream(self, source_text: str, target_lang: str = "English") -> Generator[str, None, None]:
        if not source_text.strip():
            return
        if not self.is_loaded():
            self.load()

        prompt = build_hy_mt3_prompt(source_text.strip(), target_lang)
        messages = [{"role": "user", "content": prompt}]

        if self.llama_cpp_model is not None:
            with self._lock:
                stream = self.llama_cpp_model.create_chat_completion(
                    messages=messages,
                    max_tokens=settings.mt_max_new_tokens,
                    temperature=settings.mt_temperature,
                    top_p=settings.mt_top_p,
                    top_k=settings.mt_top_k,
                    repeat_penalty=settings.mt_repetition_penalty,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta
            return

        # Transformers streaming via TextIteratorStreamer
        from transformers import TextIteratorStreamer

        with self._lock:
            encoded = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            if isinstance(encoded, torch.Tensor):
                inputs = {"input_ids": encoded.to(self.model.device)}
            else:
                inputs = {k: v.to(self.model.device) for k, v in encoded.items()}

            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=settings.mt_max_new_tokens,
                do_sample=True,
                temperature=settings.mt_temperature,
                top_p=settings.mt_top_p,
                top_k=settings.mt_top_k,
                repetition_penalty=settings.mt_repetition_penalty,
            )

            thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
            thread.start()
            for token_text in streamer:
                yield token_text
            thread.join()

    def translate(self, source_text: str, target_lang: str = "English") -> str:
        return "".join(self.translate_stream(source_text, target_lang)).strip()


mt_engine = HyMT3Engine()
```

#### `backend/engines/tts_engine.py`
```python
import gc
import os
import subprocess
import sys
import threading
from pathlib import Path
import soundfile as sf
import torch
from backend.config import settings
from backend.engines.mt_engine import get_optimal_compute_dtype

NARA_VOICES = {
    "shoon": "Shoon (Female · Burmese/EN)",
    "thazin": "Thazin (Female · Burmese/EN)",
    "ko-banyar": "Ko Banyar (Male · Burmese/EN)",
    "htet-myat": "Htet Myat (Male · Burmese/EN)",
}


class TTSEngine:
    def __init__(self):
        self.nara_dir: Path = settings.nara_mini_dir
        self.nara_script: Path = self.nara_dir / "synthesize.py"
        self._howard_lock = threading.Lock()
        self._howard_pipe = None

    def is_nara_ready(self) -> bool:
        return self.nara_script.exists()

    def is_howard_available(self) -> bool:
        return settings.howard_dir.exists()

    def _free_vram_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        free_bytes, _ = torch.cuda.mem_get_info()
        return free_bytes / (1024 ** 3)

    def synthesize_nara_mini(self, text: str, voice: str, output_wav: Path) -> Path:
        if not self.is_nara_ready():
            raise FileNotFoundError(
                f"Nara Mini v1 not found at {self.nara_dir}. Run `python setup_models.py` first."
            )
        if voice not in NARA_VOICES:
            voice = "shoon"

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = [
            sys.executable,
            str(self.nara_script),
            "--voice", voice,
            "--text", text,
            "--output", str(output_wav),
            "--threads", str(max(2, settings.cpu_threads // 2)),
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.run(
            cmd,
            cwd=str(self.nara_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            creationflags=creationflags,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Nara Mini v1 failed:\n{proc.stderr or proc.stdout}")
        return output_wav

    def synthesize_howard(self, text: str, output_wav: Path) -> Path:
        """Optional GPU TTS (aungzaythant/Howard-0.6B) with 12 GB VRAM guard."""
        with self._howard_lock:
            if self._howard_pipe is None:
                free_gb = self._free_vram_gb()
                if free_gb < settings.min_free_vram_gb_for_gpu_tts:
                    raise RuntimeError(
                        f"Only {free_gb:.1f} GB free VRAM left (need {settings.min_free_vram_gb_for_gpu_tts} GB). "
                        "Use Nara Mini v1 (CPU) or unload other GPU apps."
                    )
                from transformers import pipeline

                source = str(settings.howard_dir) if self.is_howard_available() else "aungzaythant/Howard-0.6B"
                self._howard_pipe = pipeline(
                    "text-to-speech",
                    model=source,
                    device=0 if torch.cuda.is_available() else -1,
                    torch_dtype=get_optimal_compute_dtype(),
                )
            res = self._howard_pipe(text)
            sf.write(str(output_wav), res["audio"], res["sampling_rate"])
            return output_wav

    def unload_gpu_tts(self):
        with self._howard_lock:
            self._howard_pipe = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def synthesize(self, text: str, voice: str, output_wav: Path, engine: str = "nara-mini") -> Path:
        if engine == "howard-gpu":
            return self.synthesize_howard(text, output_wav)
        return self.synthesize_nara_mini(text, voice, output_wav)


tts_engine = TTSEngine()
```

#### `backend/app.py`
FastAPI server with SSE streaming translation, full Speech-to-Speech endpoint, live NVIDIA VRAM + 64 GB RAM telemetry, and static file serving.

```python
import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import psutil
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import FRONTEND_DIR, OUTPUTS_DIR, UPLOADS_DIR, settings
from backend.engines.asr_engine import asr_engine
from backend.engines.audio_utils import normalize_to_16k_mono_wav
from backend.engines.mt_engine import mt_engine
from backend.engines.tts_engine import NARA_VOICES, tts_engine

# Serializes GPU translation calls so concurrent tabs cannot spike 12 GB VRAM
gpu_semaphore = asyncio.Semaphore(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm Hy-MT3-7B in background thread at startup so first request is instant
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _safe_preload_mt)
    yield
    mt_engine.unload()
    tts_engine.unload_gpu_tts()


def _safe_preload_mt():
    try:
        mt_engine.load()
    except Exception as exc:
        print(f"[Startup] Hy-MT3-7B lazy preload deferred: {exc}")


app = FastAPI(title="Nara-Hy Local Speech Translator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "English"


class TTSRequest(BaseModel):
    text: str
    voice: str = "shoon"
    engine: str = "nara-mini"


@app.get("/api/system/status")
def system_status():
    vm = psutil.virtual_memory()
    gpu_info = {"available": torch.cuda.is_available(), "name": None, "vram_used_gb": 0.0, "vram_total_gb": 0.0}
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        used_b = total_b - free_b
        gpu_info = {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "vram_used_gb": round(used_b / (1024 ** 3), 2),
            "vram_total_gb": round(total_b / (1024 ** 3), 2),
        }

    return {
        "ram_used_gb": round(vm.used / (1024 ** 3), 1),
        "ram_total_gb": round(vm.total / (1024 ** 3), 1),
        "cpu_threads": settings.cpu_threads,
        "gpu": gpu_info,
        "models": {
            "asr_ready": asr_engine.is_ready(),
            "mt_loaded": mt_engine.is_loaded(),
            "mt_backend": mt_engine.backend_active or mt_engine.resolve_backend(),
            "tts_nara_ready": tts_engine.is_nara_ready(),
            "tts_howard_available": tts_engine.is_howard_available(),
        },
        "voices": NARA_VOICES,
    }


@app.post("/api/system/unload-gpu")
def unload_gpu():
    mt_engine.unload()
    tts_engine.unload_gpu_tts()
    return {"status": "unloaded"}


@app.post("/api/asr")
async def transcribe_audio(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex[:10]
    raw_path = UPLOADS_DIR / f"{job_id}_{file.filename or 'recording.wav'}"
    wav_16k = UPLOADS_DIR / f"{job_id}_16k.wav"
    try:
        raw_path.write_bytes(await file.read())
        await asyncio.to_thread(normalize_to_16k_mono_wav, raw_path, wav_16k)
        transcript = await asyncio.to_thread(asr_engine.transcribe, wav_16k)
        return {"transcript": transcript}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        raw_path.unlink(missing_ok=True)
        wav_16k.unlink(missing_ok=True)


@app.post("/api/translate/stream")
async def translate_stream(req: TranslateRequest):
    async def event_gen():
        async with gpu_semaphore:
            try:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

                def producer():
                    try:
                        for token in mt_engine.translate_stream(req.text, req.target_lang):
                            loop.call_soon_threadsafe(queue.put_nowait, token)
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                fut = loop.run_in_executor(None, producer)
                while True:
                    token = await queue.get()
                    if token is None:
                        break
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
                await fut
                yield f"data: {json.dumps({'done': True})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/tts")
async def synthesize_speech(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    job_id = uuid.uuid4().hex[:10]
    out_wav = OUTPUTS_DIR / f"tts_{job_id}.wav"
    try:
        if req.engine == "howard-gpu":
            async with gpu_semaphore:
                await asyncio.to_thread(tts_engine.synthesize, req.text, req.voice, out_wav, req.engine)
        else:
            await asyncio.to_thread(tts_engine.synthesize, req.text, req.voice, out_wav, req.engine)
        return {"audio_url": f"/api/audio/{out_wav.name}"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    path = (OUTPUTS_DIR / filename).resolve()
    if path.parent != OUTPUTS_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(path, media_type="audio/wav", filename=filename)


# Serve static frontend
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")
```

---

### 7. Frontend Implementation (`frontend/`)

A zero-build, studio-grade UI featuring:
- Live **16 kHz Mono WAV** microphone recording + real-time canvas waveform.
- Drag-and-drop audio upload + direct text mode.
- Editable STT transcript & streaming `Hy-MT3-7B` translation with Burmese-optimized typography (`Myanmar Text`, `Noto Sans Myanmar`).
- Voice synthesis selector (`Shoon`, `Thazin`, `Ko Banyar`, `Htet Myat`, optional `Howard-0.6B GPU`).
- Real-time **12 GB VRAM & 64 GB RAM** telemetry pill + **Unload GPU** button + local session history.

#### `frontend/index.html`
```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nara-Hy Studio · Local Burmese ↔ English Speech Translator</title>
  <link rel="stylesheet" href="/static/styles.css" />
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="logo-dot"></div>
      <div>
        <h1>Nara-Hy Studio</h1>
        <p class="subtitle">100% Local · Nara SAR + Hy-MT3-7B + Nara Mini v1</p>
      </div>
    </div>

    <div class="telemetry" id="telemetry-bar">
      <div class="metric">
        <span class="metric-label">VRAM</span>
        <div class="bar"><div class="bar-fill" id="vram-fill"></div></div>
        <span class="metric-val" id="vram-val">-- / 12 GB</span>
      </div>
      <div class="metric">
        <span class="metric-label">RAM</span>
        <div class="bar"><div class="bar-fill ram" id="ram-fill"></div></div>
        <span class="metric-val" id="ram-val">-- / 64 GB</span>
      </div>
      <span class="badge" id="mt-badge">Hy-MT3: Loading…</span>
      <button class="btn ghost small" id="unload-gpu-btn" title="Free 12GB VRAM">Free VRAM</button>
    </div>
  </header>

  <main class="workspace">
    <!-- Controls Bar -->
    <section class="controls-card">
      <div class="control-group">
        <label for="target-lang">Target Language</label>
        <div class="dir-row">
          <select id="target-lang">
            <option value="English">Burmese → English</option>
            <option value="Burmese">English → Burmese</option>
            <option value="Japanese">→ Japanese</option>
            <option value="Chinese">→ Chinese</option>
            <option value="Thai">→ Thai</option>
            <option value="Korean">→ Korean</option>
          </select>
          <button class="btn ghost small" id="swap-dir-btn" title="Swap Burmese ↔ English">⇄</button>
        </div>
      </div>

      <div class="control-group">
        <label for="voice-select">TTS Voice</label>
        <select id="voice-select">
          <option value="shoon">Shoon (Female · Nara Mini CPU)</option>
          <option value="thazin">Thazin (Female · Nara Mini CPU)</option>
          <option value="ko-banyar">Ko Banyar (Male · Nara Mini CPU)</option>
          <option value="htet-myat">Htet Myat (Male · Nara Mini CPU)</option>
          <option value="howard-gpu">Howard 0.6B (GPU · Optional)</option>
        </select>
      </div>

      <div class="control-group toggle-group">
        <label>Pipeline Automation</label>
        <label class="switch">
          <input type="checkbox" id="auto-chain" checked />
          <span>Auto Translate &amp; Speak after Recording</span>
        </label>
      </div>
    </section>

    <!-- Stage 1: Voice / Audio Capture -->
    <section class="capture-card">
      <div class="capture-left">
        <button class="mic-btn" id="mic-btn" aria-label="Record Microphone">
          <span class="mic-icon">🎙️</span>
          <span id="mic-label">Click to Speak</span>
        </button>
        <span class="timer" id="rec-timer">00:00</span>
      </div>

      <canvas id="waveform" width="520" height="64"></canvas>

      <div class="dropzone" id="dropzone">
        <input type="file" id="file-input" accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm" hidden />
        <span>Drop audio file or <button class="link-btn" id="browse-btn">browse</button></span>
      </div>
    </section>

    <!-- Stage 2 & 3: Transcript -> Streaming Translation -> Audio -->
    <section class="panels-grid">
      <div class="panel">
        <div class="panel-header">
          <h2>1. Source Transcript <span class="tag">Nara SAR · CPU</span></h2>
          <button class="btn primary small" id="translate-btn">Translate →</button>
        </div>
        <textarea
          id="source-text"
          class="myanmar-text"
          placeholder="Speak above, drop an audio file, or type/paste Burmese or English text directly..."
        ></textarea>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2>2. Translation <span class="tag" id="mt-engine-tag">Hy-MT3-7B · GPU</span></h2>
          <div class="panel-actions">
            <button class="btn ghost small" id="copy-btn">Copy</button>
            <button class="btn primary small" id="speak-btn">🔊 Speak</button>
          </div>
        </div>
        <textarea
          id="target-text"
          class="myanmar-text"
          placeholder="Streaming translation appears here..."
        ></textarea>

        <div class="tts-player" id="tts-player" hidden>
          <audio id="audio-out" controls></audio>
          <a id="download-wav" class="btn ghost small" download="translated.wav">⬇ WAV</a>
        </div>
      </div>
    </section>

    <!-- Status & History -->
    <section class="status-bar" id="status-bar">Ready.</section>

    <section class="history-card">
      <div class="panel-header">
        <h3>Recent Session History</h3>
        <button class="btn ghost small" id="clear-history-btn">Clear</button>
      </div>
      <div id="history-list" class="history-list"></div>
    </section>
  </main>

  <script src="/static/app.js"></script>
</body>
</html>
```

#### `frontend/styles.css`
```css
:root {
  --bg: #0b0f17;
  --card: #131a26;
  --card-2: #192233;
  --border: #253147;
  --text: #e8eef8;
  --muted: #8ea0bd;
  --accent: #3b82f6;
  --accent-2: #10b981;
  --danger: #ef4444;
  --font-sans: "Inter", "Segoe UI", system-ui, sans-serif;
  --font-mm: "Noto Sans Myanmar", "Pyidaungsu", "Myanmar Text", "Padauk", var(--font-sans);
}

* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  line-height: 1.5;
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  padding: 0.9rem 1.5rem;
  background: var(--card);
  border-bottom: 1px solid var(--border);
}

.brand { display: flex; align-items: center; gap: 0.75rem; }
.logo-dot {
  width: 14px; height: 14px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
  box-shadow: 0 0 12px rgba(59,130,246,0.6);
}
.brand h1 { margin: 0; font-size: 1.1rem; }
.subtitle { margin: 0; font-size: 0.78rem; color: var(--muted); }

.telemetry { display: flex; flex-wrap: wrap; align-items: center; gap: 1rem; }
.metric { display: flex; align-items: center; gap: 0.45rem; font-size: 0.78rem; }
.metric-label { color: var(--muted); font-weight: 600; }
.bar { width: 72px; height: 7px; background: #090d14; border-radius: 99px; overflow: hidden; border: 1px solid var(--border); }
.bar-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.3s ease; }
.bar-fill.ram { background: var(--accent-2); }
.badge {
  font-size: 0.75rem; padding: 0.2rem 0.55rem; border-radius: 999px;
  background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
}
.badge.ready { color: #6ee7b7; border-color: #065f46; background: rgba(16,185,129,0.12); }

.workspace { max-width: 1200px; margin: 1.25rem auto; padding: 0 1.25rem; display: grid; gap: 1rem; }

.controls-card, .capture-card, .panel, .history-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.15rem;
}

.controls-card {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 1rem;
  align-items: end;
}
.control-group { display: flex; flex-direction: column; gap: 0.35rem; }
.control-group label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
.dir-row { display: flex; gap: 0.4rem; }
select {
  width: 100%; padding: 0.5rem 0.65rem; border-radius: 8px;
  background: var(--card-2); color: var(--text); border: 1px solid var(--border);
}
.switch { display: flex; align-items: center; gap: 0.5rem; font-size: 0.85rem; color: var(--text); cursor: pointer; }

.capture-card {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem;
}
.capture-left { display: flex; align-items: center; gap: 0.75rem; }
.mic-btn {
  display: inline-flex; align-items: center; gap: 0.5rem;
  padding: 0.7rem 1.2rem; border-radius: 999px; border: none; cursor: pointer;
  background: var(--accent); color: #fff; font-weight: 600; font-size: 0.92rem;
  transition: transform 0.15s, background 0.2s;
}
.mic-btn.recording { background: var(--danger); animation: pulse 1.3s infinite; }
@keyframes pulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.5); } 50% { box-shadow: 0 0 0 10px rgba(239,68,68,0); } }
.timer { font-variant-numeric: tabular-nums; color: var(--muted); font-size: 0.9rem; }

#waveform { background: #0b1019; border: 1px solid var(--border); border-radius: 8px; max-width: 100%; }

.dropzone {
  padding: 0.65rem 1rem; border: 1px dashed var(--border); border-radius: 8px;
  font-size: 0.85rem; color: var(--muted); transition: border-color 0.2s;
}
.dropzone.dragover { border-color: var(--accent); color: var(--text); }

.panels-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }
.panel-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; gap: 0.5rem; }
.panel-header h2, .panel-header h3 { margin: 0; font-size: 0.95rem; display: flex; align-items: center; gap: 0.45rem; }
.tag { font-size: 0.7rem; padding: 0.12rem 0.45rem; border-radius: 6px; background: var(--card-2); color: var(--muted); }
.panel-actions { display: flex; gap: 0.4rem; }

.myanmar-text {
  width: 100%; min-height: 175px; resize: vertical; padding: 0.8rem;
  border-radius: 8px; border: 1px solid var(--border);
  background: #0b1019; color: var(--text);
  font-family: var(--font-mm); font-size: 1.04rem; line-height: 1.9;
}

.tts-player { margin-top: 0.75rem; display: flex; align-items: center; gap: 0.6rem; }
.tts-player audio { width: 100%; height: 38px; }

.btn {
  border: 1px solid transparent; border-radius: 8px; cursor: pointer;
  padding: 0.45rem 0.85rem; font-weight: 600; font-size: 0.84rem;
  text-decoration: none; display: inline-flex; align-items: center; gap: 0.3rem;
}
.btn.primary { background: var(--accent); color: #fff; }
.btn.ghost { background: var(--card-2); color: var(--text); border-color: var(--border); }
.btn.small { padding: 0.35rem 0.65rem; font-size: 0.78rem; }
.link-btn { background: none; border: none; color: var(--accent); cursor: pointer; padding: 0; font: inherit; text-decoration: underline; }

.status-bar { font-size: 0.82rem; color: var(--muted); padding: 0 0.25rem; }
.history-list { display: grid; gap: 0.5rem; max-height: 240px; overflow-y: auto; }
.history-item {
  padding: 0.6rem 0.8rem; border-radius: 8px; background: #0b1019; border: 1px solid var(--border);
  font-family: var(--font-mm); font-size: 0.88rem; line-height: 1.7; cursor: pointer;
}
.history-item:hover { border-color: var(--accent); }
.history-meta { font-family: var(--font-sans); font-size: 0.72rem; color: var(--muted); }
```

#### `frontend/app.js`
Captures audio natively as **16 kHz Mono PCM WAV** in the browser (using Web Audio API resampling), draws the live waveform, streams tokens over SSE, and saves local history.

```javascript
const el = (id) => document.getElementById(id);

const micBtn = el("mic-btn");
const micLabel = el("mic-label");
const recTimer = el("rec-timer");
const waveformCanvas = el("waveform");
const ctx2d = waveformCanvas.getContext("2d");
const sourceText = el("source-text");
const targetText = el("target-text");
const targetLang = el("target-lang");
const voiceSelect = el("voice-select");
const autoChain = el("auto-chain");
const statusBar = el("status-bar");
const ttsPlayer = el("tts-player");
const audioOut = el("audio-out");
const downloadWav = el("download-wav");

let audioCtx = null;
let mediaStream = null;
let processorNode = null;
let recordedChunks = [];
let isRecording = false;
let timerInterval = null;
let recSeconds = 0;

function setStatus(msg) {
  statusBar.textContent = msg;
}

// --- 16 kHz Mono WAV Encoder ---
function downsampleTo16k(float32Buffer, inputRate) {
  if (inputRate === 16000) return float32Buffer;
  const ratio = inputRate / 16000;
  const newLen = Math.round(float32Buffer.length / ratio);
  const result = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32Buffer.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += float32Buffer[j];
    result[i] = sum / Math.max(1, end - start);
  }
  return result;
}

function encodeWav16k(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => [...str].forEach((c, i) => view.setUint8(off + i, c.charCodeAt(0)));

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);       // PCM
  view.setUint16(22, 1, true);       // Mono
  view.setUint32(24, 16000, true);   // Sample rate
  view.setUint32(28, 32000, true);   // Byte rate
  view.setUint16(32, 2, true);       // Block align
  view.setUint16(34, 16, true);      // Bits per sample
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

function drawWaveform(data) {
  const w = waveformCanvas.width;
  const h = waveformCanvas.height;
  ctx2d.fillStyle = "#0b1019";
  ctx2d.fillRect(0, 0, w, h);
  ctx2d.strokeStyle = isRecording ? "#3b82f6" : "#253147";
  ctx2d.lineWidth = 2;
  ctx2d.beginPath();
  const step = Math.ceil(data.length / w);
  for (let x = 0; x < w; x++) {
    const val = data[x * step] || 0;
    const y = (0.5 + val * 0.45) * h;
    x === 0 ? ctx2d.moveTo(x, y) : ctx2d.lineTo(x, y);
  }
  ctx2d.stroke();
}

async function startRecording() {
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(mediaStream);
  processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
  recordedChunks = [];

  processorNode.onaudioprocess = (e) => {
    if (!isRecording) return;
    const channel = e.inputBuffer.getChannelData(0);
    recordedChunks.push(new Float32Array(channel));
    drawWaveform(channel);
  };

  source.connect(processorNode);
  processorNode.connect(audioCtx.destination);

  isRecording = true;
  recSeconds = 0;
  recTimer.textContent = "00:00";
  timerInterval = setInterval(() => {
    recSeconds++;
    const mm = String(Math.floor(recSeconds / 60)).padStart(2, "0");
    const ss = String(recSeconds % 60).padStart(2, "0");
    recTimer.textContent = `${mm}:${ss}`;
  }, 1000);

  micBtn.classList.add("recording");
  micLabel.textContent = "Stop Recording";
  setStatus("Listening… Speak in Burmese or English.");
}

async function stopRecording() {
  isRecording = false;
  clearInterval(timerInterval);
  micBtn.classList.remove("recording");
  micLabel.textContent = "Click to Speak";

  processorNode?.disconnect();
  mediaStream?.getTracks().forEach((t) => t.stop());

  const totalLen = recordedChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let pos = 0;
  for (const chunk of recordedChunks) {
    merged.set(chunk, pos);
    pos += chunk.length;
  }
  const resampled = downsampleTo16k(merged, audioCtx.sampleRate);
  await audioCtx.close();

  const wavBlob = encodeWav16k(resampled);
  await processAudioBlob(wavBlob, "mic_16k.wav");
}

micBtn.addEventListener("click", () => {
  if (!isRecording) startRecording().catch((e) => setStatus("Mic error: " + e.message));
  else stopRecording();
});

// --- Pipeline Execution ---
async function processAudioBlob(blob, filename) {
  setStatus("1/3 Transcribing speech with Nara SAR (CPU)…");
  const form = new FormData();
  form.append("file", blob, filename);

  const res = await fetch("/api/asr", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    setStatus("ASR Error: " + (data.detail || "Failed"));
    return;
  }

  sourceText.value = data.transcript || "";
  if (!sourceText.value.trim()) {
    setStatus("No speech detected.");
    return;
  }
  if (autoChain.checked) {
    await runTranslation(true);
  } else {
    setStatus("Transcription complete. Click 'Translate →' when ready.");
  }
}

async function runTranslation(triggerTTS = false) {
  const text = sourceText.value.trim();
  if (!text) return;

  targetText.value = "";
  setStatus(`2/3 Translating to ${targetLang.value} via Hy-MT3-7B…`);

  const res = await fetch("/api/translate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, target_lang: targetLang.value }),
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const evt = JSON.parse(line.slice(6));
      if (evt.error) {
        setStatus("Translation error: " + evt.error);
        return;
      }
      if (evt.token) targetText.value += evt.token;
    }
  }

  targetText.value = targetText.value.trim();
  saveHistory(text, targetText.value, targetLang.value);

  if (triggerTTS && targetText.value) {
    await runTTS();
  } else {
    setStatus("Translation complete.");
  }
}

async function runTTS() {
  const text = targetText.value.trim();
  if (!text) return;

  const selected = voiceSelect.value;
  const engine = selected === "howard-gpu" ? "howard-gpu" : "nara-mini";
  const voice = engine === "nara-mini" ? selected : "shoon";

  setStatus(`3/3 Synthesizing speech (${selected})…`);
  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, voice, engine }),
  });
  const data = await res.json();
  if (!res.ok) {
    setStatus("TTS Error: " + (data.detail || "Failed"));
    return;
  }

  ttsPlayer.hidden = false;
  audioOut.src = data.audio_url;
  downloadWav.href = data.audio_url;
  audioOut.play().catch(() => {});
  setStatus("Done.");
}

// --- UI Events ---
el("translate-btn").addEventListener("click", () => runTranslation(false));
el("speak-btn").addEventListener("click", runTTS);
el("copy-btn").addEventListener("click", () => {
  navigator.clipboard.writeText(targetText.value);
  setStatus("Copied translation to clipboard.");
});
el("swap-dir-btn").addEventListener("click", () => {
  targetLang.value = targetLang.value === "English" ? "Burmese" : "English";
});

// Drag & Drop Upload
const dropzone = el("dropzone");
const fileInput = el("file-input");
el("browse-btn").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) processAudioBlob(e.target.files[0], e.target.files[0].name);
});
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files[0]) processAudioBlob(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
});

// --- Telemetry & GPU Unload ---
async function refreshTelemetry() {
  try {
    const res = await fetch("/api/system/status");
    const s = await res.json();
    const vPct = s.gpu.vram_total_gb ? (s.gpu.vram_used_gb / s.gpu.vram_total_gb) * 100 : 0;
    const rPct = s.ram_total_gb ? (s.ram_used_gb / s.ram_total_gb) * 100 : 0;

    el("vram-fill").style.width = `${Math.min(100, vPct)}%`;
    el("vram-val").textContent = s.gpu.available
      ? `${s.gpu.vram_used_gb} / ${s.gpu.vram_total_gb} GB`
      : "No CUDA";
    el("ram-fill").style.width = `${Math.min(100, rPct)}%`;
    el("ram-val").textContent = `${s.ram_used_gb} / ${s.ram_total_gb} GB`;

    const badge = el("mt-badge");
    badge.textContent = s.models.mt_loaded ? `Hy-MT3: ${s.models.mt_backend}` : "Hy-MT3: Standby";
    badge.classList.toggle("ready", s.models.mt_loaded);
  } catch {}
}
el("unload-gpu-btn").addEventListener("click", async () => {
  await fetch("/api/system/unload-gpu", { method: "POST" });
  refreshTelemetry();
  setStatus("GPU VRAM freed.");
});
setInterval(refreshTelemetry, 3500);
refreshTelemetry();

// --- Local History ---
function saveHistory(src, tgt, lang) {
  const items = JSON.parse(localStorage.getItem("nara_hy_history") || "[]");
  items.unshift({ src, tgt, lang, at: new Date().toLocaleTimeString() });
  localStorage.setItem("nara_hy_history", JSON.stringify(items.slice(0, 20)));
  renderHistory();
}

function renderHistory() {
  const list = el("history-list");
  const items = JSON.parse(localStorage.getItem("nara_hy_history") || "[]");
  list.innerHTML = items.map((item, idx) => `
    <div class="history-item" data-idx="${idx}">
      <div class="history-meta">${item.at} · → ${item.lang}</div>
      <div>${item.src}</div>
      <div style="color:#93c5fd">${item.tgt}</div>
    </div>
  `).join("");
  list.querySelectorAll(".history-item").forEach((node) => {
    node.addEventListener("click", () => {
      const item = items[Number(node.dataset.idx)];
      sourceText.value = item.src;
      targetText.value = item.tgt;
      targetLang.value = item.lang;
    });
  });
}
el("clear-history-btn").addEventListener("click", () => {
  localStorage.removeItem("nara_hy_history");
  renderHistory();
});
renderHistory();
drawWaveform(new Float32Array(256));
```

---

### 8. One-Click Windows Launcher (`run.bat`)

```bat
@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_TELEMETRY=1

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo Starting Nara-Hy Studio at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1
```

> **Why `--workers 1`?** Keeping a single Uvicorn worker ensures only **one** copy of `Hy-MT3-7B` is loaded into your 12 GB VRAM, while `asyncio.to_thread` + `gpu_semaphore` keep the UI responsive and CPU ONNX tasks fast across your multi-core CPU + 64 GB RAM.

---

### 9. Quick Start on Your Windows PC

1. Create the folder layout above and set up your CUDA virtual environment (`pip install torch ...` + `pip install -r requirements.txt` + optional CUDA `llama-cpp-python`).
2. Download the models locally once:
   - **Recommended (GGUF `Q5_K_M`, fastest on Windows 12 GB VRAM):**
     ```powershell
     python setup_models.py --mt-backend gguf
     ```
   - **Blueprint NF4 (`transformers>=5.6.0` + `bitsandbytes`):**
     ```powershell
     python setup_models.py --mt-backend transformers
     ```
3. Double-click **`run.bat`**—your browser opens automatically to `http://127.0.0.1:8000`.