@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist "%~dp0runtime\python.exe" (
    echo [ChronoFuse] runtime\python.exe is missing. Run setup.bat first.
    exit /b 1
)

rem Daily launch stays offline. The worker is started by the GUI with the same flags.
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_DATASETS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"
set "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128"
set "PYTHONUNBUFFERED=1"

"%~dp0runtime\python.exe" -m app.gui
exit /b %ERRORLEVEL%
