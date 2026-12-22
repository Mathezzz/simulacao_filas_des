@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Criando ambiente virtual .venv...
where uv >nul 2>&1
if %errorlevel%==0 (
    uv venv .venv --python 3.12
    echo [2/4] Instalando dependencias com uv...
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
) else (
    python -m venv .venv
    echo [2/4] Instalando dependencias com pip...
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo [3/4] Verificando .env...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo .env criado a partir de .env.example. Preencha sua chave de API.
) else (
    echo .env ja existe.
)

echo [4/4] Instalando hooks do pre-commit...
.venv\Scripts\pre-commit.exe install

echo Setup concluido! Execute run.bat para iniciar o servidor LangGraph e o Streamlit.
pause
