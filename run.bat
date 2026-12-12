@echo off
setlocal EnableExtensions
title Nara-Hy Studio

chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

cd /d "%~dp0"

set "PYTHON=.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo [Nara-Hy Studio] Python virtual environment not found.
    echo.
    echo Create it with Python 3.12:
    echo     py -3.12 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

"%PYTHON%" -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
    echo [Nara-Hy Studio] Core Python dependencies are missing.
    echo.
    echo Install them with:
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

set "HOST=127.0.0.1"
if not defined NARA_HY_PORT set "NARA_HY_PORT=8000"
set "PORT=%NARA_HY_PORT%"
set "APP_URL=http://%HOST%:%PORT%"

if not exist "models\nara-sar" (
    echo [Nara-Hy Studio] Tip: models are not downloaded yet.
    echo     .venv\Scripts\python.exe setup_models.py
    echo.
)

echo Starting Nara-Hy Studio at %APP_URL% ...
echo Press Ctrl+C to stop.
echo.

if /I not "%NARA_HY_NO_BROWSER%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$ok=$false; for ($i=0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing '%APP_URL%/healthz' -TimeoutSec 1 | Out-Null; $ok=$true; break } catch { Start-Sleep -Milliseconds 500 } }; if ($ok) { Start-Process '%APP_URL%/' }"
)

"%PYTHON%" -m uvicorn backend.app:app --host %HOST% --port %PORT% --workers 1
set "EXITCODE=%ERRORLEVEL%"

if not "%EXITCODE%"=="0" (
    echo.
    echo [Nara-Hy Studio] Server stopped with exit code %EXITCODE%.
    echo Check the log above for details.
    pause
)

exit /b %EXITCODE%
