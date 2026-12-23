# Simulação de Filas com Eventos Discretos (LangGraph + SimPy + Streamlit)

[![CI](https://github.com/Mathezzz/simulacao_filas_des/actions/workflows/ci.yml/badge.svg)](https://github.com/Mathezzz/simulacao_filas_des/actions/workflows/ci.yml)

Agente de simulação de eventos discretos (**DES**) construído com **LangGraph** (exposto via `langgraph.json`), motor de simulação em **Python (`SimPy`)** análogo ao modelo de objetos do JaamSim (`EntityGenerator → Queue → Server → EntitySink`) e frontend interativo em **Streamlit** com acompanhamento em tempo real e **Human-in-the-Loop (HITL)**.

## Funcionalidades Principais

- **Motor DES (`src/sim/engine.py`, `src/sim/compiler.py`)**:
  - Execução em `SimPy` com sementes independentes (`PCG64`), controle de warm-up (`InitializationDuration`) e cálculo de média e IC 95% entre réplicas.
  - Suporte a fila simples ($M/M/1$), servidores paralelos ($M/M/c$), múltiplas fontes, estações em série, chegadas em lote (`batch_size`), filas com prioridade não-preemptiva (`PRIORITY`), política mista de 2 servidores (`priority_overflow`), roteamento condicional (`Branch` em `routes`), abandono por paciência (`renege_distribution`) e dimensionamento automático por SLA (`src/sim/sizing.py`).
- **Entrada por Dados ou Texto (`Text-to-ProcessModel`)**:
  - Aceita arquivos `.csv`/`.xlsx` ou descrição textual livre / questão de fila sem arquivo, extraindo o modelo preliminar e acionando HITL para lacunas materiais.
- **Schema Intermediário (`src/models/process_schema.py`)**:
  - Modelo Pydantic v2 com unidades explícitas (`s`, `min`, `h`, `d`) e proveniência (`data_observed`, `user_confirmed`, `provisional_assumption`).
- **Profiling Estatístico (`src/data/`)**:
  - Leitura de `.csv` e `.xlsx`, diagnóstico de qualidade (nulos, duplicatas, horários inválidos, dados agregados), cálculo de interchegadas/tempos de serviço, detecção de sazonalidade horária e ajuste comparativo (`exponential`, `lognormal`, `gamma`, `constant` + fallback `empirical`).
- **Orquestração LangGraph + HITL (`src/agent/` + `langgraph.json`)**:
  - Exposto como grafo `queue_sim_agent` via `langgraph dev` (porta `2024`).
  - Pausas HITL (`interrupt` / `Command(resume=...)`) para confirmação do mapeamento de colunas, perguntas priorizadas (uma por vez) e aprovação do modelo antes de simular.
- **Frontend Streamlit (`app.py`)**:
  - Layout `1:4` com etapas verticais ao vivo à esquerda e logs dos nós à direita.
  - Alerta HITL com toast, sinalização sonora (Web Audio API) e foco/scroll automático na área de ação.
  - Gráficos interativos (`Plotly`) com unidades explícitas e tooltips explicativos, além de download de `process_model.json`, `relatorio_simulacao.html` e `relatorio_simulacao.md`.
- **Observabilidade e Tokens (`src/utils/logger.py`)**:
  - Logs gerais e de nós em `logs/app.log` (`[NODE]`, `[AI]`) e consumo detalhado de tokens/latência por chamada LLM em `logs/ai_usage.jsonl`.

## Execução Rápida (Windows)

1. Execute `setup.bat` para criar o `.venv`, instalar dependências e configurar o `pre-commit`.
2. Copie `.env.example` para `.env` e configure sua chave (padrão: `openrouter` com `google/gemini-2.5-flash-lite`).
3. Execute `run.bat` para iniciar o servidor `langgraph dev` (porta `2024`) e abrir o frontend `Streamlit`.

## Testes, Evals e Fontes

- **Testes + Evals determinísticos** (executados automaticamente no `pre-commit`):
  ```powershell
  run_tests.bat
  ```
  Inclui testes unitários, integração HITL, validação analítica ($M/M/1$, $M/M/2$, Lei de Little), fila com prioridade não-preemptiva, política `priority_overflow` e evals em `evals/deterministic/`.
- **Evals `LLM-as-a-Judge`** (sob demanda):
  ```powershell
  run_judge_evals.bat
  ```
- **Fontes e Datasets**: consulte [docs/FONTES_TESTES_E_DADOS.md](docs/FONTES_TESTES_E_DADOS.md) para os links das questões de prova de Teoria das Filas e datasets públicos usados como referência.
