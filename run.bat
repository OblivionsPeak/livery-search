@echo off
REM Livery Search — start the local web UI on http://localhost:4770
cd /d "%~dp0"

REM Prefer this project's own venv; fall back to the photo-culler venv, which already
REM carries a CUDA-matched torch + open_clip and saves a ~3GB reinstall.
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\photo-culler\venv\Scripts\python.exe"

if not exist "%PY%" (
  echo No Python environment found.
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)

if not exist "%~dp0data\embeddings.npy" (
  echo No index found - building it now. This takes a few minutes the first time.
  "%PY%" -m liverysearch.embed
)

"%PY%" app.py
pause
