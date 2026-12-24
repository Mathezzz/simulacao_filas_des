# Simulação de Filas com Eventos Discretos (LangGraph + SimPy + Streamlit)

[![CI](https://github.com/Mathezzz/simulacao_filas_des/actions/workflows/ci.yml/badge.svg)](https://github.com/Mathezzz/simulacao_filas_des/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-HITL-green.svg)](https://langchain-ai.github.io/langgraph/)
[![SimPy](https://img.shields.io/badge/SimPy-DES-orange.svg)](https://simpy.readthedocs.io/)

Assistente inteligente para **modelar, validar e simular sistemas de filas** (atendimento, suporte, triagem, guichês) combinando **LangGraph** (com Human-in-the-Loop), motor de eventos discretos em **Python (`SimPy`)** e frontend interativo em **Streamlit**.

---

## Sumário

- [Demo ao Vivo & Screenshots](#demo-ao-vivo--screenshots)
- [O que o projeto faz](#o-que-o-projeto-faz)
- [Arquitetura e Fluxo](#arquitetura-e-fluxo)
- [Principais Funcionalidades](#principais-funcionalidades)
- [Quickstart (Instalação e Execução)](#quickstart-instalação-e-execução)
- [Configuração (`.env`)](#configuração-env)
- [Exemplos de Uso](#exemplos-de-uso)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Observabilidade e Logs](#observabilidade-e-logs)
- [Testes e Evals](#testes-e-evals)

---

## Demo ao Vivo & Screenshots

- **Aplicação publicada (Cloud Run)**: https://agente-sim-fila.automaclube.com

![Resultados e KPIs da Simulação](docs/assets/demo_kpis_resultados.png)

![Gráficos Comparativos e Análise Executiva](docs/assets/demo_graficos_analise.png)

---

## O que o projeto faz

Em vez de construir modelos de simulação manualmente do zero ou deixar uma IA inventar resultados matemáticos:

1. **Entrada flexível**: você envia dados operacionais (`.csv`/`.xlsx`) **ou** apenas descreve o problema em texto livre (ex.: *"Clientes chegam a cada 6 min e o atendimento leva 5 min com 1 servidor"*).
2. **Análise estatística real**: deriva intervalos entre chegadas e durações de serviço a partir dos dados, detecta sazonalidade por hora e ajusta distribuições candidatas (ou empírica) sem forçar premissas.
3. **Human-in-the-Loop (HITL)**: quando falta alguma informação crítica, o agente pausa e pergunta **uma questão por vez** com alerta visual, *toast* e sinalização sonora na interface.
4. **Simulação em `SimPy`**: após confirmação, executa réplicas independentes, compara cenários (`+1`, `+2` servidores) e calcula o **dimensionamento automático** se houver meta de SLA.
5. **Relatório auditável**: gera gráficos interativos, intervalos de confiança, verificação pela **Lei de Little** ($L = \lambda W$), recomendações de gargalos e downloads em **HTML, Markdown e JSON**.

---

## Arquitetura e Fluxo

```mermaid
flowchart TD
    A["Entrada: Texto Livre ou CSV/XLSX"] --> B{"Tem arquivo?"}
    B -- "Sim" --> C["Perfil dos Dados + Ajuste Estatístico"]
    B -- "Não" --> D["Text-to-ProcessModel (Extração IA)"]
    C --> E["Modelo Preliminar + Lacunas"]
    D --> E
    E --> F["HITL: Perguntas & Aprovação do Modelo"]
    F --> G["Validação Analítica (Estabilidade ρ)"]
    G --> H["Simulação SimPy (Caso Base + Cenários + Auto-Sizing SLA)"]
    H --> I["Relatório HTML/MD + JSON + Recomendações"]
```

---

## Principais Funcionalidades

- **Motor DES em Python (`SimPy`)**:
  - Fila simples ($M/M/1$), servidores paralelos ($M/M/c$), múltiplas fontes, estações em série e chegadas em lote (`batch_size`).
  - Filas com **prioridade não-preemptiva** (`PRIORITY`) e política mista de 2 servidores (`priority_overflow`: 1 servidor normal + 1 preferencial para prioridade com fallback para normais).
  - **Roteamento condicional (`Branch`)** com probabilidades/retrabalho e **abandono por paciência (`Reneging`)**.
  - **Dimensionamento Automático (`Auto-Sizing`)**: encontra o menor número de servidores no gargalo para atingir metas de espera média, P95 ou taxa de abandono.
- **Orquestração LangGraph (`langgraph.json`)**:
  - Exposto via `langgraph dev` (porta `2024`) com streaming dos nós ao vivo e retomada de `interrupt()` via `Command(resume=...)`.
- **Frontend Streamlit**:
  - Painel `1:4` com etapas verticais à esquerda e logs de execução dos nós à direita.
  - Gráficos `Plotly` com unidades explícitas e tooltips explicativos.

---

## Quickstart (Instalação e Execução)

### Pré-requisitos
- **Python 3.11+** (recomendado 3.12)
- Chave de API de um provedor LLM (padrão: **OpenRouter** com `google/gemini-2.5-flash-lite`; também suporta **Gemini**, **Groq** ou **Ollama** local).

### Opção 1 — Atalho Rápido no Windows (`.bat`)

```powershell
# 1. Cria .venv, instala dependências, gera .env e configura pre-commit
setup.bat

# 2. Preencha sua chave no arquivo .env e execute:
run.bat
```

O script `run.bat` inicia o servidor `langgraph dev` na porta `2024` e abre automaticamente o frontend **Streamlit** no navegador.

### Opção 2 — Passo a Passo Manual

```powershell
git clone https://github.com/Mathezzz/simulacao_filas_des.git
cd simulacao_filas_des

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# Terminal 1: Servidor LangGraph
langgraph dev --no-browser --port 2024

# Terminal 2: Frontend Streamlit
streamlit run app.py
```

---

## Configuração (`.env`)

Crie o arquivo `.env` a partir de `.env.example`:

```env
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sua_chave_aqui
OPENROUTER_MODEL=google/gemini-2.5-flash-lite
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

JUDGE_MODEL=google/gemini-2.5-flash-lite
LANGGRAPH_API_URL=http://localhost:2024
```

---

## Exemplos de Uso

### 1. Modo Texto Livre (sem arquivo)
1. Na barra lateral, mantenha *"Dataset de Exemplo"* em `Nenhum (enviar arquivo)`.
2. Em **Descrição do Processo**, informe:
   > *"Clientes chegam a cada 6 min e o atendimento dura 5 min com 1 servidor."*
3. *(Opcional)* Preencha **Meta SLA: Espera Média Máxima = `3.0`** min para ativar o dimensionamento automático.
4. Clique em **Iniciar Simulação** e aprove o modelo preliminar no HITL.

### 2. Modo Dados Operacionais (`.csv` ou `.xlsx`)
1. Selecione um dataset de exemplo (`atendimento_simples.csv` ou `processo_duas_etapas.xlsx`) ou faça upload do seu arquivo.
2. Confirme o mapeamento das colunas de chegada e serviço no primeiro HITL.
3. Responda às perguntas pendentes (ex.: quantidade de servidores) e aprove a simulação.

---

## Estrutura do Projeto

```text
simulacao_filas_des/
├── .github/workflows/ci.yml   # CI determinístico (ruff + pytest)
├── app.py                     # Frontend Streamlit (stepper 1:4, HITL e gráficos)
├── langgraph.json             # Exposição do grafo LangGraph (queue_sim_agent)
├── src/
│   ├── agent/                 # Estado, nós (Text-to-Model, HITL, relatório) e grafo
│   ├── data/                  # Profiler CSV/XLSX e ajuste estatístico de distribuições
│   ├── models/                # Schema Pydantic (ProcessModel, SLATarget, RouteOption)
│   ├── providers/             # Cliente multi-LLM (OpenRouter, Gemini, Groq, Ollama)
│   ├── reporting/             # Gerador de relatórios HTML/Markdown e diagrama Mermaid
│   ├── sim/                   # Motor SimPy, compilador, cenários e Auto-Sizing
│   └── utils/                 # Logging estruturado e rastreamento de tokens
├── tests/                     # Testes unitários e de integração
├── evals/
│   ├── deterministic/         # Evals objetivos de DES (no pre-commit e CI)
│   └── llm_judge/             # Evals LLM-as-a-Judge (sob demanda)
├── data/samples/              # Datasets de exemplo (.csv e .xlsx)
└── docs/                      # Referências de questões de prova e datasets públicos
```

---

## Observabilidade e Logs

- **`logs/app.log`**: histórico pesquisável de execução por nó (`[NODE]`) e resumo das chamadas de IA (`[AI]`).
- **`logs/ai_usage.jsonl`**: registro estruturado em JSONL com `timestamp`, `caller`, `provider`, `model`, `prompt_tokens`, `completion_tokens`, `total_tokens` e `latency_ms`.

---

## Testes e Evals

- **Testes + Evals Determinísticos** (executados automaticamente no `pre-commit` e no **GitHub Actions**):
  ```powershell
  run_tests.bat
  # ou: pytest tests evals/deterministic -v
  ```
- **Evals `LLM-as-a-Judge`** (sob demanda, avaliam clareza, cobertura dos parâmetros e recomendações):
  ```powershell
  run_judge_evals.bat
  # ou: pytest evals/llm_judge -m llm_judge -v
  ```
- **Fontes de Questões de Prova e Datasets Públicos**: consulte [docs/FONTES_TESTES_E_DADOS.md](docs/FONTES_TESTES_E_DADOS.md).
