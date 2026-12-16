@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

rem ChronoFuse first-run setup. Network is required. Later launches stay offline.
rem Pins: Python 3.10.11 embeddable, torch 2.4.1+cu121, torchvision 0.19.1+cu121,
rem numpy 1.26.4, PySide6 6.7.3.
rem Weight: official OpenMMLab 150k checkpoint (there is no 800k release file).
rem SHA256 was computed from that download. Its first 8 hex digits are 52f77c2c.

set "ROOT=%~dp0"
set "RUNTIME=%ROOT%runtime"
set "WHEELHOUSE=%ROOT%wheelhouse"
set "MODELS=%ROOT%models"
set "PY_VER=3.10.11"
set "PY_ZIP_NAME=python-%PY_VER%-embed-amd64.zip"
set "PY_URL=https://www.python.org/ftp/python/%PY_VER%/%PY_ZIP_NAME%"
set "PY_SHA256=608619F8619075629C9C69F361352A0DA6ED7E62F83A0E19C63E0EA32EB7629D"
rem The 3.10-specific bootstrap URL was removed after CPython 3.10 reached EOL.
rem The current get-pip.py still supports Python >= 3.10.
set "GET_PIP_URL=https://bootstrap.pypa.io/get-pip.py"
set "WEIGHT_NAME=realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth"
set "WEIGHT_URL=https://download.openmmlab.com/mmediting/restorers/real_basicvsr/%WEIGHT_NAME%"
set "WEIGHT_SHA256=52F77C2C835AAA3FE675B3959B2F85010A6C6F63F77F7E279394646E55A4E376"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
set "FFMPEG_DIR=%ROOT%third_party\ffmpeg"
set "FFMPEG_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
set "FFMPEG_FALLBACK_URL=https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
set "PYTHON=%RUNTIME%\python.exe"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
rem Embeddable Python ignores PYTHONPATH while python310._pth exists.
rem ".." is the project root, so "import vendor" resolves.

where curl.exe >nul 2>&1
if errorlevel 1 (
    echo [ChronoFuse] curl.exe was not found. Windows 10/11 includes it.
    exit /b 1
)

if not exist "%RUNTIME%" mkdir "%RUNTIME%"
if not exist "%WHEELHOUSE%" mkdir "%WHEELHOUSE%"
if not exist "%MODELS%" mkdir "%MODELS%"
if not exist "%FFMPEG_DIR%" mkdir "%FFMPEG_DIR%"
if not exist "%ROOT%app\gui" mkdir "%ROOT%app\gui"
if not exist "%ROOT%app\worker" mkdir "%ROOT%app\worker"
if not exist "%ROOT%jobs" mkdir "%ROOT%jobs"
if not exist "%ROOT%logs" mkdir "%ROOT%logs"

call :ensure_python
if errorlevel 1 exit /b 1
call :ensure_pip
if errorlevel 1 exit /b 1
call :ensure_packages
if errorlevel 1 exit /b 1
call :ensure_weight
if errorlevel 1 exit /b 1
call :ensure_ffmpeg
if errorlevel 1 exit /b 1
call :verify_stack
if errorlevel 1 exit /b 1

echo ready> "%RUNTIME%\.setup-ok"
echo [ChronoFuse] Setup finished. Daily use does not need a network.
exit /b 0

:ensure_python
if exist "%PYTHON%" goto :fix_pth
echo [ChronoFuse] Downloading embeddable Python %PY_VER%
set "PY_PART=%WHEELHOUSE%\%PY_ZIP_NAME%.partial"
curl.exe -L --fail --retry 3 --retry-all-errors -o "%PY_PART%" "%PY_URL%"
if errorlevel 1 (
    echo [ChronoFuse] Failed to download Python.
    exit /b 1
)
call :sha256 "%PY_PART%" "%PY_SHA256%"
if errorlevel 1 (
    echo [ChronoFuse] Python zip hash mismatch. The file was deleted.
    del /f /q "%PY_PART%" >nul 2>&1
    exit /b 1
)
tar.exe -xf "%PY_PART%" -C "%RUNTIME%"
if errorlevel 1 (
    echo [ChronoFuse] Failed to extract Python.
    exit /b 1
)
move /y "%PY_PART%" "%WHEELHOUSE%\%PY_ZIP_NAME%" >nul
:fix_pth
> "%RUNTIME%\python310._pth" (
    echo python310.zip
    echo .
    echo ..
    echo Lib\site-packages
    echo import site
)
exit /b 0

:ensure_pip
"%PYTHON%" -m pip --version >nul 2>&1
if not errorlevel 1 exit /b 0
echo [ChronoFuse] Installing pip
set "GET_PIP=%WHEELHOUSE%\get-pip.py"
curl.exe -L --fail --retry 3 --retry-all-errors -o "%GET_PIP%" "%GET_PIP_URL%"
if errorlevel 1 (
    echo [ChronoFuse] Failed to download get-pip.py
    exit /b 1
)
"%PYTHON%" "%GET_PIP%" --no-warn-script-location
if errorlevel 1 (
    echo [ChronoFuse] pip installation failed.
    exit /b 1
)
exit /b 0

:ensure_packages
"%PYTHON%" -c "import numpy,torch,torchvision,PySide6; assert numpy.__version__=='1.26.4'; assert torch.__version__.startswith('2.4.1'); assert torchvision.__version__.startswith('0.19.1')" >nul 2>&1
if not errorlevel 1 exit /b 0
echo [ChronoFuse] Downloading pinned wheels into wheelhouse\
"%PYTHON%" -m pip download numpy==1.26.4 PySide6==6.7.3 -d "%WHEELHOUSE%"
if errorlevel 1 exit /b 1
"%PYTHON%" -m pip download torch==2.4.1+cu121 torchvision==0.19.1+cu121 --index-url "%TORCH_INDEX%" -d "%WHEELHOUSE%"
if errorlevel 1 exit /b 1
echo [ChronoFuse] Installing from the local wheelhouse
"%PYTHON%" -m pip install --no-index --find-links "%WHEELHOUSE%" numpy==1.26.4 torch==2.4.1+cu121 torchvision==0.19.1+cu121 PySide6==6.7.3
if errorlevel 1 (
    echo [ChronoFuse] Package installation failed.
    exit /b 1
)
"%PYTHON%" -m pip install --no-index --find-links "%WHEELHOUSE%" --force-reinstall --no-deps numpy==1.26.4
if errorlevel 1 exit /b 1
exit /b 0

:ensure_weight
set "WEIGHT=%MODELS%\%WEIGHT_NAME%"
if exist "%WEIGHT%" (
    call :sha256 "%WEIGHT%" "%WEIGHT_SHA256%"
    if not errorlevel 1 exit /b 0
    echo [ChronoFuse] Existing weight hash mismatch. Downloading again.
    del /f /q "%WEIGHT%" >nul 2>&1
)
echo [ChronoFuse] Downloading RealBasicVSR weights
set "WEIGHT_PART=%WEIGHT%.partial"
curl.exe -L --fail --retry 3 --retry-all-errors -o "%WEIGHT_PART%" "%WEIGHT_URL%"
if errorlevel 1 (
    echo [ChronoFuse] Failed to download weights.
    exit /b 1
)
call :sha256 "%WEIGHT_PART%" "%WEIGHT_SHA256%"
if errorlevel 1 (
    echo [ChronoFuse] Weight hash mismatch. The partial file was deleted.
    del /f /q "%WEIGHT_PART%" >nul 2>&1
    exit /b 1
)
move /y "%WEIGHT_PART%" "%WEIGHT%" >nul
exit /b 0

:ensure_ffmpeg
if exist "%FFMPEG_DIR%\ffmpeg.exe" (
    echo [ChronoFuse] ffmpeg already present.
    exit /b 0
)
echo [ChronoFuse] Downloading ffmpeg for Windows
set "FFMPEG_ZIP=%WHEELHOUSE%\ffmpeg-win64.zip.partial"
set "FFMPEG_EXTRACT=%WHEELHOUSE%\ffmpeg-extract"
set "FFMPEG_PS1=%WHEELHOUSE%\install-ffmpeg.ps1"
> "%FFMPEG_PS1%" (
echo $ErrorActionPreference = 'Stop'
echo $dest = $env:FFMPEG_DIR
echo $zip = $env:FFMPEG_ZIP
echo $extract = $env:FFMPEG_EXTRACT
echo $urls = @^($env:FFMPEG_URL, $env:FFMPEG_FALLBACK_URL^)
echo if ^(Test-Path -LiteralPath $zip^) { Remove-Item -LiteralPath $zip -Force }
echo if ^(Test-Path -LiteralPath $extract^) { Remove-Item -LiteralPath $extract -Recurse -Force }
echo $downloaded = $false
echo $lastError = $null
echo foreach ^($url in $urls^) {
echo   try {
echo     Write-Host ^("[ChronoFuse] Fetching " + $url^)
echo     Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
echo     $downloaded = $true
echo     break
echo   } catch {
echo     $lastError = $_
echo     Write-Host ^("[ChronoFuse] Download failed: " + $_.Exception.Message^)
echo     if ^(Test-Path -LiteralPath $zip^) { Remove-Item -LiteralPath $zip -Force }
echo   }
echo }
echo if ^(-not $downloaded^) {
echo   throw ^("Could not download ffmpeg. Last error: $lastError"^)
echo }
echo New-Item -ItemType Directory -Force -Path $extract ^| Out-Null
echo Expand-Archive -LiteralPath $zip -DestinationPath $extract -Force
echo $ffmpeg = Get-ChildItem -LiteralPath $extract -Filter 'ffmpeg.exe' -Recurse -File ^| Select-Object -First 1
echo $ffprobe = Get-ChildItem -LiteralPath $extract -Filter 'ffprobe.exe' -Recurse -File ^| Select-Object -First 1
echo if ^(-not $ffmpeg -or -not $ffprobe^) { throw 'The zip did not contain ffmpeg.exe and ffprobe.exe.' }
echo New-Item -ItemType Directory -Force -Path $dest ^| Out-Null
echo Copy-Item -LiteralPath $ffmpeg.FullName -Destination ^(Join-Path $dest 'ffmpeg.exe'^) -Force
echo Copy-Item -LiteralPath $ffprobe.FullName -Destination ^(Join-Path $dest 'ffprobe.exe'^) -Force
echo Remove-Item -LiteralPath $extract -Recurse -Force
echo Remove-Item -LiteralPath $zip -Force
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%FFMPEG_PS1%"
set "FFMPEG_PS_ERROR=%ERRORLEVEL%"
del /f /q "%FFMPEG_PS1%" >nul 2>&1
if not "%FFMPEG_PS_ERROR%"=="0" (
    echo [ChronoFuse] Failed to download or install ffmpeg.
    echo [ChronoFuse] Check your network, then run setup.bat again.
    echo [ChronoFuse] Or place ffmpeg.exe and ffprobe.exe in:
    echo [ChronoFuse]   %FFMPEG_DIR%
    if exist "%FFMPEG_ZIP%" del /f /q "%FFMPEG_ZIP%" >nul 2>&1
    if exist "%FFMPEG_EXTRACT%" rd /s /q "%FFMPEG_EXTRACT%" >nul 2>&1
    exit /b 1
)
if not exist "%FFMPEG_DIR%\ffmpeg.exe" (
    echo [ChronoFuse] ffmpeg.exe is missing after install.
    exit /b 1
)
if not exist "%FFMPEG_DIR%\ffprobe.exe" (
    echo [ChronoFuse] ffprobe.exe is missing after install.
    exit /b 1
)
echo [ChronoFuse] ffmpeg installed to third_party\ffmpeg\
exit /b 0

:verify_stack
echo [ChronoFuse] Checking imports, CUDA, checkpoint keys, and ffmpeg
"%PYTHON%" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo [ChronoFuse] PyTorch is installed, but CUDA is not available.
    echo [ChronoFuse] Install a current NVIDIA driver for the RTX 4060, then run setup.bat again.
    exit /b 1
)
"%PYTHON%" -m vendor.realbasicvsr "%MODELS%\%WEIGHT_NAME%"
if errorlevel 1 (
    echo [ChronoFuse] Import or checkpoint check failed.
    exit /b 1
)
if not exist "%FFMPEG_DIR%\ffmpeg.exe" (
    echo [ChronoFuse] ffmpeg.exe was not found under third_party\ffmpeg.
    exit /b 1
)
if not exist "%FFMPEG_DIR%\ffprobe.exe" (
    echo [ChronoFuse] ffprobe.exe was not found under third_party\ffmpeg.
    exit /b 1
)
exit /b 0

:sha256
set "HASH_FILE=%~1"
set "HASH_EXPECTED=%~2"
set "HASH_ACTUAL="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "(Get-FileHash -LiteralPath '%HASH_FILE%' -Algorithm SHA256).Hash"`) do set "HASH_ACTUAL=%%H"
if /I "!HASH_ACTUAL!"=="%HASH_EXPECTED%" exit /b 0
echo [ChronoFuse] SHA256 mismatch for %HASH_FILE%
echo [ChronoFuse] expected %HASH_EXPECTED%
echo [ChronoFuse] actual   !HASH_ACTUAL!
exit /b 1
