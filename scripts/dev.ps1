# Development server for Nara-Hy Studio.
# Usage:
#   .\scripts\dev.ps1                 # reload on backend changes, port 8000
#   .\scripts\dev.ps1 -Port 8010
#   .\scripts\dev.ps1 -NoReload
#   .\scripts\dev.ps1 -Open           # open the browser once /healthz is ready

[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [switch]$NoReload,
    [switch]$Open
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$url = "http://127.0.0.1:$Port"

if (-not (Test-Path $python)) {
    Write-Host "[dev] Python virtual environment not found:" -ForegroundColor Red
    Write-Host "      $python"
    Write-Host "      Create it with: py -3.12 -m venv .venv"
    exit 1
}

& $python -c "import fastapi, uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[dev] Core dependencies are missing." -ForegroundColor Red
    Write-Host "      $python -m pip install -r requirements.txt"
    exit 1
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

Set-Location $root

$uvicornArgs = @(
    "-m", "uvicorn", "backend.app:app",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--workers", "1"
)

if (-not $NoReload) {
    $uvicornArgs += @("--reload", "--reload-dir", "backend")
}

Write-Host ""
Write-Host "[dev] Nara-Hy Studio -> $url" -ForegroundColor Cyan
Write-Host "[dev] Reload: $(if ($NoReload) { 'off' } else { 'on (backend/)' })"
Write-Host "[dev] Press Ctrl+C to stop."
Write-Host ""

if ($Open) {
    $job = Start-Job -ScriptBlock {
        param($TargetUrl)
        for ($i = 0; $i -lt 60; $i++) {
            try {
                Invoke-WebRequest -UseBasicParsing "$TargetUrl/healthz" -TimeoutSec 1 | Out-Null
                Start-Process "$TargetUrl/"
                return
            } catch {
                Start-Sleep -Milliseconds 500
            }
        }
    } -ArgumentList $url
    $job | Out-Null
}

& $python @uvicornArgs
exit $LASTEXITCODE
