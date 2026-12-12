"""GPU telemetry with graceful fallbacks.

Prefers PyTorch's CUDA counters (which include the CUDA context), and falls
back to `nvidia-smi` when PyTorch is not installed. Never imports torch at
module load so the ASR/TTS/GGUF stack can run without it.
"""

from __future__ import annotations

import subprocess
import sys

from backend.schemas import GpuInfo


def _creation_flags() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _torch_gpu_info() -> GpuInfo | None:
    try:
        import torch
    except Exception:
        return None

    try:
        if not torch.cuda.is_available():
            return None
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_bytes = total_bytes - free_bytes
        return GpuInfo(
            available=True,
            name=torch.cuda.get_device_name(0),
            vram_used_gb=round(used_bytes / (1024**3), 2),
            vram_total_gb=round(total_bytes / (1024**3), 2),
            free_vram_gb=round(free_bytes / (1024**3), 2),
        )
    except Exception:
        return None


def _nvidia_smi_gpu_info() -> GpuInfo:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return GpuInfo()

    if proc.returncode != 0:
        return GpuInfo()

    line = next((item.strip() for item in proc.stdout.splitlines() if item.strip()), "")
    if not line:
        return GpuInfo()

    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 4:
        return GpuInfo()

    name = parts[0]
    try:
        total_mb, used_mb, free_mb = (float(value) for value in parts[-3:])
    except ValueError:
        return GpuInfo()

    return GpuInfo(
        available=True,
        name=name,
        vram_used_gb=round(used_mb / 1024, 2),
        vram_total_gb=round(total_mb / 1024, 2),
        free_vram_gb=round(free_mb / 1024, 2),
    )


def get_gpu_info() -> GpuInfo:
    """Return a best-effort CUDA telemetry snapshot (never raises)."""
    info = _torch_gpu_info()
    if info is not None:
        return info
    return _nvidia_smi_gpu_info()


def cuda_available() -> bool:
    return get_gpu_info().available
