# Simulação de Filas com Eventos Discretos (LangGraph + SimPy + Streamlit)

Agente de simulação de eventos discretos (**DES**) construído com **LangGraph** (exposto via `langgraph.json`), motor de simulação em **Python (`SimPy`)** análogo ao modelo de objetos do JaamSim (`EntityGenerator → Queue → Server → EntitySink`) e frontend interativo em **Streamlit** com acompanhamento de execução em tempo real e **Human-in-the-Loop (HITL)**.

## Arquitetura

- **Motor DES (`src/sim/engine.py`)**: simulação de eventos discretos em `SimPy` com sementes independentes (`PCG64`), suporte a warm-up (`InitializationDuration`), múltiplos geradores, estações em série, servidores paralelos ($c \ge 1$) e chegadas em lote.
- **Schema Intermediário (`src/models/process_schema.py`)**: modelo Pydantic v2 com unidades explícitas e proveniência (`data_observed`, `user_confirmed`, `provisional_assumption`).
- **Profiling & Estatística (`src/data/`)**: leitura de CSV/XLSX, diagnóstico de qualidade, derivação de interchegadas e durações de serviço, detecção de sazonalidade/turnos, ajuste comparativo (`scipy.stats` + distribuição empírica) e verificação de estabilidade ($\rho = \lambda / (c\mu)$).
- **Orquestração LangGraph (`src/agent/` + `langgraph.json`)**: nós especializados com streaming de progresso (`get_stream_writer`) e pausas HITL (`interrupt` / `Command(resume=...)`).
- **Relatórios (`src/reporting/`)**: saída estruturada em `process_model.json`, logs de execução, métricas JSON e relatório HTML/Markdown com verificação pela Lei de Little ($L = \lambda W$) e análise de gargalos.

## Execução Rápida (Windows)

1. Execute `setup.bat` para criar o `.venv`, instalar dependências e configurar o `pre-commit`.
2. Confira suas chaves no arquivo `.env` (padrão: `openrouter` com `google/gemini-2.5-flash-lite`).
3. Execute `run.bat` para subir o servidor `langgraph dev` (porta `2024`) e o frontend `Streamlit`.

## Testes e Evals

- **Testes + Evals determinísticos** (executados automaticamente no `pre-commit`):
  ```powershell
  run_tests.bat
  ```
- **Evals `LLM-as-a-Judge`** (sob demanda):
  ```powershell
  run_judge_evals.bat
  ```

Consulte também [docs/FONTES_TESTES_E_DADOS.md](docs/FONTES_TESTES_E_DADOS.md) para os links das questões de prova de Teoria das Filas e datasets públicos de sistemas discretos usados como referência nos testes.
