@echo off
setlocal
cd /d "%~dp0"
.venv\Scripts\python.exe -m pytest tests evals/deterministic -v
pause
