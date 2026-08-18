@echo off
REM Re-scan the iRacing paint folder and encode anything new.
REM Incremental: already-indexed liveries are skipped, so this is fast.
cd /d "%~dp0"

set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\photo-culler\venv\Scripts\python.exe"

"%PY%" -m liverysearch.embed %*
pause
