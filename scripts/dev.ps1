# Development server for Nara-Hy Studio.
# Usage: .\scripts\dev.ps1 [-Port 8000] [-NoReload]

param(
    [int]$Port = 8000,
    [switch]$NoReload
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python. Create it with: uv venv --python 3.12 .venv"
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

Set-Location $root

$args = @(
    "-m", "uvicorn", "backend.app:app",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--workers", "1"
)

if (-not $NoReload) {
    $args += "--reload"
}

Write-Host "Starting Nara-Hy Studio at http://127.0.0.1:$Port ..."
& $python @args
