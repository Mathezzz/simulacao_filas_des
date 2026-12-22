@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Ambiente virtual .venv nao encontrado. Execute setup.bat primeiro.
    pause
    exit /b 1
)

echo Iniciando LangGraph API Server (langgraph.json) na porta 2024...
start "LangGraph Dev Server" cmd /c ".venv\Scripts\langgraph.exe dev --no-browser --port 2024"

echo Aguardando servidor LangGraph inicializar...
timeout /t 4 /nobreak >nul

echo Iniciando Frontend Streamlit...
.venv\Scripts\streamlit.exe run app.py
