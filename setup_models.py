#!/usr/bin/env python3
"""Download the local model set used by Nara-Hy Studio.

This is the only network-dependent step in the project. Models are written to
``models/`` (gitignored) and are verified afterwards. Re-running is safe: the
Hugging Face cache skips files that are already complete.

Examples
--------
    python setup_models.py                          # STT + TTS + GGUF Q4_K_M
    python setup_models.py --mt-backend transformers
    python setup_models.py --include-howard
    python setup_models.py --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = ROOT / "models"

NARA_SAR_REPO = "YeeNyunn/nara-sar"
NARA_SAR_FILES = (
    "transcribe.py",
    "sar.json",
    "sar_acoustic.py",
    "sar_decoder.py",
    "sar_syllables.py",
    "tokenizer.model",
    "language.lm",
    "onnx/acoustic.onnx",
)
NARA_SAR_FP32_FILE = "onnx/acoustic-fp32.onnx"
NARA_SAR_ESTIMATE_GB = 0.5
NARA_SAR_FP32_ESTIMATE_GB = 1.5

NARA_MINI_REPO = "YeeNyunn/nara-mini-v1"
NARA_VOICES = ("shoon", "thazin", "ko-banyar", "htet-myat")
NARA_MINI_ESTIMATE_GB = 0.8

MT_REPO = "tencent/Hy-MT3-7B"
MT_ESTIMATE_GB = 16.0
GGUF_REPO = "tencent/Hy-MT3-7B-GGUF"
GGUF_FILES = {
    "Q4_K_M": "Hy-MT3-7B-Q4_K_M.gguf",
    "Q8_0": "Hy-MT3-7B-Q8_0.gguf",
    "IQ2": "Hy-MT3-7B-IQ2.gguf",
}
GGUF_ESTIMATE_GB = {
    "Q4_K_M": 5.2,
    "Q8_0": 8.8,
    "IQ2": 4.0,
}

HOWARD_REPO = "aungzaythant/Howard-0.6B"
HOWARD_ESTIMATE_GB = 2.5

DISK_BUFFER_GB = 2.0


@dataclass(frozen=True)
class Check:
    """One post-download file expectation."""

    label: str
    path: Path
    min_bytes: int = 1
    any_glob: str | None = None


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]


def configure_hf_env() -> bool:
    """Set non-interactive/telemetry-off defaults; enable hf_transfer if present."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        return True
    return False


def estimate_plan_gb(args: argparse.Namespace) -> float:
    total = 0.0
    if not args.skip_stt:
        total += NARA_SAR_ESTIMATE_GB
        if args.include_fp32:
            total += NARA_SAR_FP32_ESTIMATE_GB
    if not args.skip_tts:
        total += NARA_MINI_ESTIMATE_GB
    if not args.skip_mt:
        if args.mt_backend == "gguf":
            total += GGUF_ESTIMATE_GB[args.gguf_quant]
        else:
            total += MT_ESTIMATE_GB
    if args.include_howard:
        total += HOWARD_ESTIMATE_GB
    return round(total, 2)


def pick_gguf(files: list[str] | tuple[str, ...], quant: str) -> str | None:
    """Prefer the exact verified filename, then a unique quant substring match."""
    quant = quant.upper()
    exact = GGUF_FILES.get(quant)
    if exact and exact in files:
        return exact

    matches = [
        name
        for name in files
        if name.lower().endswith(".gguf") and quant.lower() in name.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def find_local_gguf(directory: Path, quant: str) -> Path | None:
    exact = GGUF_FILES.get(quant.upper())
    if exact:
        candidate = directory / exact
        if candidate.is_file():
            return candidate
    matches = sorted(directory.glob(f"*{quant}*.gguf")) if directory.exists() else []
    return matches[0] if matches else None


def build_checks(args: argparse.Namespace, models_dir: Path) -> list[Check]:
    checks: list[Check] = []
    if not args.skip_stt:
        sar_dir = models_dir / "nara-sar"
        for name in NARA_SAR_FILES:
            checks.append(Check(f"nara-sar/{name}", sar_dir / name))
        if args.include_fp32:
            checks.append(
                Check(f"nara-sar/{NARA_SAR_FP32_FILE}", sar_dir / NARA_SAR_FP32_FILE)
            )
    if not args.skip_tts:
        mini_dir = models_dir / "nara-mini-v1"
        checks.append(Check("nara-mini-v1/synthesize.py", mini_dir / "synthesize.py"))
        for name in ("frontend/__init__.py", "frontend/nara_frontend.py", "frontend/english.py"):
            checks.append(
                Check(
                    f"nara-mini-v1/{name}",
                    mini_dir / name,
                    # __init__.py is legitimately empty.
                    min_bytes=0 if name.endswith("__init__.py") else 1,
                )
            )
        for voice in NARA_VOICES:
            voice_dir = mini_dir / "onnx" / voice
            for name in ("encoder.onnx", "decoder.onnx", "voice.json"):
                checks.append(Check(f"nara-mini-v1/onnx/{voice}/{name}", voice_dir / name))
    if not args.skip_mt:
        if args.mt_backend == "gguf":
            gguf_dir = models_dir / "hy-mt3-7b-gguf"
            local = find_local_gguf(gguf_dir, args.gguf_quant)
            if local is None:
                checks.append(
                    Check(
                        f"hy-mt3-7b-gguf/*{args.gguf_quant}*.gguf",
                        gguf_dir / GGUF_FILES[args.gguf_quant],
                    )
                )
            else:
                checks.append(Check(f"{local.parent.name}/{local.name}", local, 100 * 1024 * 1024))
        else:
            local_dir = models_dir / "hy-mt3-7b"
            checks.append(Check("hy-mt3-7b/config.json", local_dir / "config.json"))
            checks.append(
                Check(
                    "hy-mt3-7b/*.safetensors",
                    local_dir / "model.safetensors",
                    min_bytes=100 * 1024 * 1024,
                    any_glob="*.safetensors",
                )
            )
    if args.include_howard:
        howard_dir = models_dir / "howard-0.6b"
        checks.append(
            Check(
                "howard-0.6b/*.safetensors",
                howard_dir / "model.safetensors",
                min_bytes=50 * 1024 * 1024,
                any_glob="*.safetensors",
            )
        )
    return checks


def check_ok(check: Check) -> bool:
    if check.any_glob:
        parent = check.path.parent
        if not parent.exists():
            return False
        return any(
            path.is_file() and path.stat().st_size >= check.min_bytes
            for path in parent.glob(check.any_glob)
        )
    return check.path.is_file() and check.path.stat().st_size >= check.min_bytes


def verify_checks(checks: list[Check]) -> bool:
    print("\nVerification")
    print("-" * 72)
    all_ok = True
    for check in checks:
        ok = check_ok(check)
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {check.label}")
    return all_ok


def retry(label: str, action, attempts: int):
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # network errors, rate limits, transient I/O
            last_error = exc
            if attempt == attempts:
                break
            wait = min(30, 5 * attempt)
            print(f"  ! {label} failed ({exc}); retrying in {wait}s ({attempt}/{attempts})")
            time.sleep(wait)
    raise RuntimeError(f"{label} failed after {attempts} attempt(s): {last_error}")


def download_file(repo_id: str, filename: str, target: Path, attempts: int) -> Path:
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=True)
    print(f"  - {filename}")
    path = retry(
        filename,
        lambda: hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target),
        ),
        attempts,
    )
    return Path(path)


def download_snapshot(
    repo_id: str,
    target: Path,
    attempts: int,
    allow_patterns: list[str] | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    return Path(
        retry(
            f"snapshot {repo_id}",
            lambda: snapshot_download(
                repo_id=repo_id,
                local_dir=str(target),
                allow_patterns=allow_patterns,
            ),
            attempts,
        )
    )


def install_model_requirements(target: Path, enabled: bool) -> None:
    requirements = target / "requirements.txt"
    if not requirements.is_file():
        return
    if not enabled:
        print(
            f"  note: {requirements.relative_to(ROOT)} exists; rerun with "
            "--install-requirements to install it."
        )
        return

    print(f"  installing {requirements.relative_to(ROOT)} (best effort)")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements)],
            check=False,
        )
    except OSError as exc:
        print(f"  warning: could not run pip: {exc}")
        return
    if proc.returncode != 0:
        print(
            f"  warning: model requirements exited with {proc.returncode}; "
            "the project core requirements may already cover them."
        )


def download_stt(models_dir: Path, args: argparse.Namespace) -> None:
    print("\n[STT] Nara SAR (CPU, ONNX INT8)")
    target = models_dir / "nara-sar"
    files = list(NARA_SAR_FILES)
    if args.include_fp32:
        files.append(NARA_SAR_FP32_FILE)
    for filename in files:
        download_file(NARA_SAR_REPO, filename, target, args.retries)
    install_model_requirements(target, args.install_requirements)


def download_tts(models_dir: Path, args: argparse.Namespace) -> None:
    print("\n[TTS] Nara Mini v1 (CPU, ONNX, four voices)")
    target = models_dir / "nara-mini-v1"
    # The repo also ships training weights and per-voice .nara packages
    # (~2 GB). The runtime only needs the ONNX voices and frontend code.
    download_snapshot(
        NARA_MINI_REPO,
        target,
        args.retries,
        allow_patterns=[
            "synthesize.py",
            "frontend/*",
            "onnx/*",
            "requirements.txt",
            "config.json",
            "inference_config.json",
            "LICENSE",
            "NOTICE",
            "README.md",
            "SHA256SUMS",
        ],
    )
    install_model_requirements(target, args.install_requirements)


def download_gguf(models_dir: Path, args: argparse.Namespace) -> None:
    print(f"\n[MT] Hy-MT3-7B GGUF ({args.gguf_quant}, GPU via llama.cpp)")
    target = models_dir / "hy-mt3-7b-gguf"
    chosen: str | None = None
    try:
        from huggingface_hub import list_repo_files

        files = list_repo_files(GGUF_REPO)
    except Exception as exc:
        print(f"  note: could not list repo files ({exc}); using the known filename")
    else:
        chosen = pick_gguf(files, args.gguf_quant)
        if chosen is None:
            available = sorted(name for name in files if name.endswith(".gguf"))
            raise RuntimeError(
                f"No unique GGUF match for {args.gguf_quant}. Available: "
                + ", ".join(available)
            )

    if chosen is None:
        chosen = GGUF_FILES[args.gguf_quant]
    download_file(GGUF_REPO, chosen, target, args.retries)


def download_transformers(models_dir: Path, args: argparse.Namespace) -> None:
    print("\n[MT] Hy-MT3-7B Transformers NF4 (GPU)")
    target = models_dir / "hy-mt3-7b"
    download_snapshot(MT_REPO, target, args.retries)


def download_howard(models_dir: Path, args: argparse.Namespace) -> None:
    print("\n[TTS] Howard-0.6B (optional GPU voice)")
    target = models_dir / "howard-0.6b"
    download_snapshot(HOWARD_REPO, target, args.retries)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify the local models used by Nara-Hy Studio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python setup_models.py\n"
            "  python setup_models.py --mt-backend transformers\n"
            "  python setup_models.py --include-howard --include-fp32\n"
            "  python setup_models.py --skip-tts --gguf-quant Q8_0\n"
            "  python setup_models.py --dry-run\n"
        ),
    )
    parser.add_argument(
        "--mt-backend",
        choices=("gguf", "transformers"),
        default="gguf",
        help="translation backend to download (default: gguf)",
    )
    parser.add_argument(
        "--gguf-quant",
        choices=tuple(GGUF_FILES),
        default="Q4_K_M",
        help="GGUF quantization (default: Q4_K_M; Q8_0 needs more VRAM)",
    )
    parser.add_argument(
        "--include-howard",
        action="store_true",
        help="also download the optional experimental Howard-0.6B GPU voice",
    )
    parser.add_argument(
        "--include-fp32",
        action="store_true",
        help="also download the Nara SAR FP32 acoustic model (~1.5 GB)",
    )
    parser.add_argument("--skip-stt", action="store_true", help="skip Nara SAR")
    parser.add_argument("--skip-tts", action="store_true", help="skip Nara Mini v1")
    parser.add_argument("--skip-mt", action="store_true", help="skip translation")
    parser.add_argument(
        "--install-requirements",
        action="store_true",
        help="install any requirements.txt shipped inside downloaded model repos",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"destination directory (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the download plan and disk estimate without downloading",
    )
    parser.add_argument(
        "--ignore-disk-check",
        action="store_true",
        help="download even when free disk space looks insufficient",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="attempts per file or snapshot on network errors (default: 3)",
    )
    args = parser.parse_args(argv)
    if args.retries < 1:
        parser.error("--retries must be >= 1")
    return args


def print_plan(args: argparse.Namespace, models_dir: Path, total_gb: float) -> None:
    print("Nara-Hy Studio model setup")
    print("=" * 72)
    print(f"Destination : {models_dir}")
    print(
        "Components  : "
        + ", ".join(
            [
                *([] if args.skip_stt else ["Nara SAR"]),
                *([] if args.skip_tts else ["Nara Mini v1"]),
                *(
                    []
                    if args.skip_mt
                    else [
                        f"Hy-MT3 {args.gguf_quant}"
                        if args.mt_backend == "gguf"
                        else "Hy-MT3 NF4"
                    ]
                ),
                *(["Howard-0.6B"] if args.include_howard else []),
            ]
        )
    )
    print(f"Estimated   : ~{total_gb:.1f} GB (+ {DISK_BUFFER_GB:.0f} GB working space)")


def main(argv: list[str] | None = None) -> int:
    configure_console()
    args = parse_args(argv)
    models_dir = args.models_dir.expanduser().resolve()
    total_gb = estimate_plan_gb(args)

    print_plan(args, models_dir, total_gb)

    if args.skip_stt and args.skip_tts and args.skip_mt and not args.include_howard:
        print("\nNothing selected. Nothing to download.")
        return 0

    probe = models_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / (1024**3)
    print(f"Free disk   : {free_gb:.1f} GB")

    required_gb = total_gb + DISK_BUFFER_GB
    disk_ok = free_gb >= required_gb
    if not disk_ok:
        message = (
            f"Not enough free disk space: need about {required_gb:.1f} GB, "
            f"have {free_gb:.1f} GB."
        )
        if args.ignore_disk_check:
            print(f"WARNING: {message} Continuing because --ignore-disk-check was set.")
        elif not args.dry_run:
            print(f"ERROR: {message}")
            print("Free some space or rerun with --ignore-disk-check.")
            return 1

    if args.dry_run:
        print("\nDry run only. Download steps:")
        if not args.skip_stt:
            print(f"  Nara SAR       -> {models_dir / 'nara-sar'}")
        if not args.skip_tts:
            print(f"  Nara Mini v1   -> {models_dir / 'nara-mini-v1'}")
        if not args.skip_mt:
            target = (
                models_dir / "hy-mt3-7b-gguf"
                if args.mt_backend == "gguf"
                else models_dir / "hy-mt3-7b"
            )
            print(f"  Hy-MT3         -> {target}")
        if args.include_howard:
            print(f"  Howard-0.6B    -> {models_dir / 'howard-0.6b'}")
        print("\nNo files were written.")
        return 0 if disk_ok or args.ignore_disk_check else 1

    if configure_hf_env():
        print("hf_transfer  : enabled")
    else:
        print("hf_transfer  : not installed (optional: pip install hf_transfer)")

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("\nERROR: huggingface_hub is not installed.")
        print("Install the project requirements first:")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        return 1

    models_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    steps = []
    if not args.skip_stt:
        steps.append(("Nara SAR", lambda: download_stt(models_dir, args)))
    if not args.skip_tts:
        steps.append(("Nara Mini v1", lambda: download_tts(models_dir, args)))
    if not args.skip_mt:
        if args.mt_backend == "gguf":
            steps.append(("Hy-MT3 GGUF", lambda: download_gguf(models_dir, args)))
        else:
            steps.append(("Hy-MT3 NF4", lambda: download_transformers(models_dir, args)))
    if args.include_howard:
        steps.append(("Howard-0.6B", lambda: download_howard(models_dir, args)))

    for name, step in steps:
        try:
            step()
        except KeyboardInterrupt:
            print("\nInterrupted. Re-run the same command to resume.")
            return 130
        except Exception as exc:
            print(f"\nERROR: {name} failed: {exc}")
            failures.append(name)

    checks = build_checks(args, models_dir)
    verified = verify_checks(checks)

    print("\nNext steps")
    print("-" * 72)
    print(f"  1. {Path(sys.executable).name} scripts/check_env.py")
    print("  2. run.bat   (or: .\\scripts\\dev.ps1)")

    if failures:
        print("\nSome downloads failed: " + ", ".join(failures))
        print("Re-run the same command to resume.")
        return 1
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
