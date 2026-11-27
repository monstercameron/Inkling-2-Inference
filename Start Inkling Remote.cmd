@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" remote\launch.py %*
if errorlevel 1 pause
