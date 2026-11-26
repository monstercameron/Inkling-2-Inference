@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The project Python environment is missing. See README.md for setup.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" launch.py %*
if errorlevel 1 (
  pause
  exit /b 1
)
