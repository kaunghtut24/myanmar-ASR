"""Preflight diagnostics for a local Nara-Hy Studio install.

Run with the project virtual environment:

    .venv\\Scripts\\python scripts\\check_env.py

Exit code is 0 when all required checks pass, 1 otherwise. Optional backends
(torch/CUDA, llama-cpp-python, Howard) are reported but do not fail the check.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _status(ok: bool, label: str, detail: str = "") -> bool:
    mark = "OK  " if ok else "FAIL"
    line = f"[{mark}] {label}"
    if detail:
        line += f" - {detail}"
    print(line)
    return ok


def _info(label: str, detail: str) -> None:
    print(f"[INFO] {label} - {detail}")


def _module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_python() -> bool:
    version = sys.version_info
    ok = version >= (3, 12)
    return _status(ok, "Python >= 3.12", f"{version.major}.{version.minor}.{version.micro}")


def check_venv() -> bool:
    ok = sys.prefix != sys.base_prefix
    return _status(ok, "Virtual environment active", sys.prefix)


def check_core_deps() -> bool:
    required = ["fastapi", "uvicorn", "pydantic", "numpy", "soundfile", "scipy", "onnxruntime"]
    missing = [name for name in required if not _module(name)]
    return _status(not missing, "Core Python dependencies", "missing: " + ", ".join(missing))


def check_ffmpeg() -> bool:
    path = shutil.which("ffmpeg")
    _status(path is not None, "ffmpeg on PATH", path or "install with: scoop install ffmpeg")
    return True


def check_torch() -> None:
    if not _module("torch"):
        _info("PyTorch", "not installed (optional: transformers NF4 + Howard GPU TTS)")
        return
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            bf16 = torch.cuda.is_bf16_supported()
            _info(
                "PyTorch CUDA",
                f"{name}; {free / 1024**3:.1f} GB free / {total / 1024**3:.1f} GB; "
                f"BF16={'yes' if bf16 else 'no'}; torch={torch.__version__}",
            )
        else:
            _info("PyTorch", f"{torch.__version__} installed but CUDA is unavailable")
    except Exception as exc:  # pragma: no cover - diagnostic path
        _info("PyTorch", f"import failed: {exc}")


def check_optional_backends() -> None:
    _info(
        "GGUF backend",
        "llama-cpp-python installed" if _module("llama_cpp") else "not installed (optional)",
    )
    _info(
        "Transformers backend",
        "transformers installed" if _module("transformers") else "not installed (optional)",
    )


def check_models() -> bool:
    checks = {
        "Nara SAR (transcribe.py)": MODELS / "nara-sar" / "transcribe.py",
        "Nara SAR (INT8 ONNX)": MODELS / "nara-sar" / "onnx" / "acoustic.onnx",
        "Nara Mini v1 (synthesize.py)": MODELS / "nara-mini-v1" / "synthesize.py",
        "Nara Mini v1 (shoon voice)": MODELS / "nara-mini-v1" / "onnx" / "shoon" / "encoder.onnx",
    }
    all_ok = True
    for label, path in checks.items():
        all_ok &= _status(path.exists(), label, "" if path.exists() else f"missing {path}")

    ggufs = sorted((MODELS / "hy-mt3-7b-gguf").glob("*.gguf"))
    if ggufs:
        _info("Hy-MT3 GGUF", ggufs[0].name)
    else:
        _info(
            "Hy-MT3 GGUF",
            "none found (run: python setup_models.py --mt-backend gguf)",
        )

    howard = (MODELS / "howard-0.6b" / "model.safetensors").exists()
    _info("Howard-0.6B", "present" if howard else "not installed (optional)")
    return all_ok


def main() -> int:
    print("Nara-Hy Studio environment check")
    print(f"Project root: {ROOT}\n")
    results = [
        check_python(),
        check_venv(),
        check_core_deps(),
        check_ffmpeg(),
    ]
    check_torch()
    check_optional_backends()
    print()
    models_ok = check_models()

    print()
    if all(results) and models_ok:
        print("Result: ready.")
        return 0

    if all(results):
        print("Result: code environment OK, models not fully downloaded.")
        print("Run: python setup_models.py")
        return 1

    print("Result: environment needs attention (see FAIL lines above).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
