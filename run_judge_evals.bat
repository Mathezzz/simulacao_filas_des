@echo off
setlocal
cd /d "%~dp0"
.venv\Scripts\python.exe -m pytest evals/llm_judge -m llm_judge -v
pause
