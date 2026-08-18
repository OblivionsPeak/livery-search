@echo off
REM Create a standalone venv for Livery Search.
REM Only needed if you don't want to share the photo-culler environment.
REM Requires Python 3.12 (not 3.13+ — torch wheels lag the newest releases).
cd /d "%~dp0"

py -3.12 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.12 not found. Install it, then re-run this script.
  pause
  exit /b 1
)

echo Creating venv...
py -3.12 -m venv venv || (echo venv creation failed & pause & exit /b 1)

echo Installing torch with CUDA 12.8 ^(RTX 50-series^)...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python.exe -m pip install -r requirements.txt

echo.
echo Done. Run run.bat to build the index and start the app.
pause
