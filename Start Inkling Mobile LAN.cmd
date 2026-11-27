@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" tools\lan_https.py start --mobile
if errorlevel 1 pause
