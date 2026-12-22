from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.types import interrupt

from src.agent.state import ExecutionStep, SimulationAgentState
from src.data.distributions import (
    detect_hourly_seasonality,
    extract_interarrivals_minutes,
    extract_service_times_minutes,
    fit_best_distribution,
)
from src.data.profiler import load_tabular_file, profile_dataframe
from src.models.process_schema import (
    ArrivalSource,
    AssumptionRecord,
    DistributionSpec,
    PendingQuestion,
    ProcessModel,
    Provenance,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.providers.llm import get_chat_model, invoke_with_logging
from src.reporting.report_builder import build_reports
from src.sim.compiler import validate_and_compile_model
from src.sim.scenarios import run_base_and_scenarios
from src.utils.logger import get_app_logger


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_trace(state: SimulationAgentState, node: str, status: str, summary: str) -> list[ExecutionStep]:
    get_app_logger("simulacao_des.graph").info("[NODE] node=%s status=%s summary=%s", node, status, summary)
    trace = list(state.get("execution_trace") or [])
    trace.append({"node": node, "status": status, "summary": summary, "timestamp": _now_iso()})
    return trace


def profile_data_node(state: SimulationAgentState) -> dict[str, Any]:
    file_path = state.get("file_path", "")
    sheet_name = state.get("sheet_name")
    df = load_tabular_file(file_path, sheet_name=sheet_name)
    profile = profile_dataframe(df, file_name=file_path)
    return {
        "data_profile": profile,
        "column_mapping": profile["suggested_mapping"],
        "execution_trace": _append_trace(
            state, "profile_data", "completed", f"Arquivo lido: {profile['rows']} linhas, {len(profile['columns'])} colunas."
        ),
    }


def confirm_mapping_hitl_node(state: SimulationAgentState) -> dict[str, Any]:
    profile = state.get("data_profile", {})
    mapping = state.get("column_mapping", {})
    response = interrupt(
        {
            "type": "confirm_mapping",
            "message": "Confirme ou ajuste o mapeamento de colunas identificado nos dados.",
            "columns": profile.get("columns", []),
            "suggested_mapping": mapping,
            "warnings": profile.get("warnings", []),
            "sample": profile.get("sample", []),
        }
    )
    confirmed_mapping = response.get("mapping", mapping) if isinstance(response, dict) else mapping
    return {
        "column_mapping": confirmed_mapping,
        "execution_trace": _append_trace(
            state, "confirm_mapping_hitl", "completed", "Mapeamento de colunas confirmado pelo usuário."
        ),
    }


def analyze_distributions_node(state: SimulationAgentState) -> dict[str, Any]:
    df = load_tabular_file(state["file_path"], sheet_name=state.get("sheet_name"))
    mapping = state.get("column_mapping", {})

    arr_col = mapping.get("arrival_time")
    start_col = mapping.get("service_start")
    end_col = mapping.get("service_end")
    dur_col = mapping.get("service_duration")

    notes: list[str] = []
    iat_spec: DistributionSpec | None = None
    svc_spec: DistributionSpec | None = None
    seasonality: dict[str, Any] = {}

    if arr_col and arr_col in df.columns:
        iats, iat_notes = extract_interarrivals_minutes(df, arr_col)
        notes.extend(iat_notes)
        seasonality = detect_hourly_seasonality(df, arr_col)
        if len(iats) >= 5:
            iat_spec = fit_best_distribution(iats, unit=TimeUnit.MINUTES)

    svcs, svc_notes = extract_service_times_minutes(df, start_col=start_col, end_col=end_col, duration_col=dur_col)
    notes.extend(svc_notes)
    if len(svcs) >= 5:
        svc_spec = fit_best_distribution(svcs, unit=TimeUnit.MINUTES)

    report = {
        "interarrival": iat_spec.model_dump() if iat_spec else None,
        "service": svc_spec.model_dump() if svc_spec else None,
        "seasonality": seasonality,
        "notes": notes,
    }
    return {
        "distribution_report": report,
        "execution_trace": _append_trace(
            state,
            "analyze_distributions",
            "completed",
            f"Ajuste concluído: chegada={iat_spec.family if iat_spec else 'ausente'}, serviço={svc_spec.family if svc_spec else 'ausente'}.",
        ),
    }


def draft_process_model_node(state: SimulationAgentState) -> dict[str, Any]:
    dist_rep = state.get("distribution_report", {})
    desc = state.get("process_description", "Processo de atendimento em fila")

    iat_raw = dist_rep.get("interarrival")
    svc_raw = dist_rep.get("service")

    questions: list[PendingQuestion] = []
    assumptions: list[AssumptionRecord] = []

    if iat_raw:
        iat_spec = DistributionSpec(**iat_raw)
    else:
        iat_spec = DistributionSpec(
            family="exponential",
            params={"mean": 5.0},
            unit=TimeUnit.MINUTES,
            provenance=Provenance.PROVISIONAL_ASSUMPTION,
        )
        questions.append(
            PendingQuestion(
                id="q_interarrival_mean",
                question="Não há timestamps de chegada suficientes. Qual o intervalo médio entre chegadas (em minutos)?",
                impact="high",
                field_path="sources[0].interarrival_distribution.params.mean",
                suggested_options=["2.0", "5.0", "10.0"],
                default_value=5.0,
            )
        )

    if svc_raw:
        svc_spec = DistributionSpec(**svc_raw)
    else:
        svc_spec = DistributionSpec(
            family="exponential",
            params={"mean": 4.0},
            unit=TimeUnit.MINUTES,
            provenance=Provenance.PROVISIONAL_ASSUMPTION,
        )
        questions.append(
            PendingQuestion(
                id="q_service_mean",
                question="Não há dados de duração de serviço suficientes. Qual o tempo médio de atendimento (em minutos)?",
                impact="high",
                field_path="stations[0].service_distribution.params.mean",
                suggested_options=["3.0", "4.0", "6.0"],
                default_value=4.0,
            )
        )

    # Pergunta de alta prioridade sobre número de servidores se ainda não confirmado
    hitl_hist = state.get("hitl_history") or []
    answered_ids = {h.get("id") for h in hitl_hist}

    servers_val = 1
    for h in hitl_hist:
        if h.get("id") == "q_servers":
            servers_val = max(1, int(h.get("answer", 1)))
        elif h.get("id") == "q_interarrival_mean":
            iat_spec = DistributionSpec(
                family="exponential",
                params={"mean": float(h["answer"])},
                unit=TimeUnit.MINUTES,
                provenance=Provenance.USER_CONFIRMED,
            )
        elif h.get("id") == "q_service_mean":
            svc_spec = DistributionSpec(
                family="exponential",
                params={"mean": float(h["answer"])},
                unit=TimeUnit.MINUTES,
                provenance=Provenance.USER_CONFIRMED,
            )

    if "q_servers" not in answered_ids:
        questions.append(
            PendingQuestion(
                id="q_servers",
                question="Quantos servidores/atendentes paralelos operam nesta fila?",
                impact="high",
                field_path="stations[0].servers",
                suggested_options=["1", "2", "3", "4"],
                default_value=1,
            )
        )

    assumptions.append(
        AssumptionRecord(
            key="disciplina_fila",
            description="Regra de atendimento da fila",
            value="FIFO",
            provenance=Provenance.PROVISIONAL_ASSUMPTION,
        )
    )
    assumptions.append(
        AssumptionRecord(
            key="horizonte_e_warmup",
            description="Horizonte de simulação e warm-up padrão",
            value="480 min (warm-up 60 min), 20 réplicas",
            provenance=Provenance.PROVISIONAL_ASSUMPTION,
        )
    )

    pending = [q for q in questions if q.id not in answered_ids]
    model = ProcessModel(
        name="Modelo_Fila_Operacional",
        description=desc,
        sources=[
            ArrivalSource(
                name="Gerador_Principal",
                interarrival_distribution=iat_spec,
                provenance=iat_spec.provenance,
            )
        ],
        stations=[
            StationSpec(
                name="Atendimento",
                servers=servers_val,
                service_distribution=svc_spec,
                provenance=Provenance.USER_CONFIRMED if "q_servers" in answered_ids else svc_spec.provenance,
            )
        ],
        simulation=SimulationConfig(horizon=480.0, warmup_duration=60.0, replications=20),
        assumptions=assumptions,
        pending_questions=pending,
    )

    return {
        "process_model": model.model_dump(mode="json"),
        "execution_trace": _append_trace(
            state,
            "draft_process_model",
            "completed",
            f"Modelo preliminar montado ({len(pending)} pergunta(s) pendente(s)).",
        ),
    }


def clarify_and_confirm_hitl_node(state: SimulationAgentState) -> dict[str, Any]:
    model = ProcessModel(**state["process_model"])
    hitl_hist = list(state.get("hitl_history") or [])

    if model.pending_questions:
        q = model.pending_questions[0]
        ans = interrupt(
            {
                "type": "question",
                "question_id": q.id,
                "question": q.question,
                "impact": q.impact,
                "suggested_options": q.suggested_options,
                "default_value": q.default_value,
            }
        )
        answer_val = ans.get("answer", q.default_value) if isinstance(ans, dict) else ans
        hitl_hist.append({"id": q.id, "question": q.question, "answer": answer_val})
        return {
            "hitl_history": hitl_hist,
            "model_confirmed": False,
            "execution_trace": _append_trace(
                state, "clarify_and_confirm_hitl", "completed", f"Resposta registrada para {q.id}: {answer_val}"
            ),
        }

    # Todas as perguntas respondidas -> pedir aprovação final do modelo
    approval = interrupt(
        {
            "type": "confirm_model",
            "message": "Revise o modelo e as premissas antes de executar a simulação.",
            "process_model": state["process_model"],
        }
    )
    approved = approval.get("approved", True) if isinstance(approval, dict) else bool(approval)
    return {
        "model_confirmed": approved,
        "execution_trace": _append_trace(
            state, "clarify_and_confirm_hitl", "completed", "Modelo aprovado pelo usuário para simulação."
        ),
    }


def compile_and_validate_des_node(state: SimulationAgentState) -> dict[str, Any]:
    model = ProcessModel(**state["process_model"])
    compiled = validate_and_compile_model(model)
    return {
        "compiled_summary": compiled,
        "execution_trace": _append_trace(
            state,
            "compile_and_validate_des",
            "completed",
            f"Modelo validado (estável={compiled['is_system_stable']}, rho_max={compiled['max_rho']:.2f}).",
        ),
    }


def run_simulations_node(state: SimulationAgentState) -> dict[str, Any]:
    model = ProcessModel(**state["process_model"])
    results = run_base_and_scenarios(model)
    return {
        "simulation_results": results,
        "execution_trace": _append_trace(
            state,
            "run_simulations",
            "completed",
            f"Simulação concluída: Caso Base + {len(results.get('scenarios', {}))} cenário(s).",
        ),
    }


def generate_report_node(state: SimulationAgentState) -> dict[str, Any]:
    model = ProcessModel(**state["process_model"])
    sim_results = state["simulation_results"]
    base = sim_results["base"]
    s = base["simulation"]["summary"]
    compiled = base["compiled"]

    prompt = (
        f"Você é um engenheiro de simulação de eventos discretos explicando resultados para um gestor.\n"
        f"Processo: {model.description}\n"
        f"Caso Base: estável={compiled['is_system_stable']}, rho_max={compiled['max_rho']:.2f}, "
        f"gargalo={compiled['bottleneck_station']}, espera_media={s['avg_wait']['mean']:.2f} {model.simulation.base_unit.value}, "
        f"p95_espera={s['p95_wait']['mean']:.2f}, fila_media={s['avg_queue_length']['mean']:.2f}, "
        f"utilizacao={s['utilization']['mean']*100:.1f}%.\n"
        f"Cenários testados: {list(sim_results.get('scenarios', {}).keys())}.\n"
        f"Explique todos os parâmetros em linguagem acessível e recomende claramente o que expandir e para quanto."
    )

    try:
        llm = get_chat_model(temperature=0.2)
        exec_summary = str(invoke_with_logging(llm, prompt, caller="generate_report_node").content)
    except Exception:
        exec_summary = (
            f"No caso base, a utilização foi de {s['utilization']['mean']*100:.1f}% "
            f"com espera média de {s['avg_wait']['mean']:.2f} {model.simulation.base_unit.value} "
            f"(P95={s['p95_wait']['mean']:.2f}) e fila média de {s['avg_queue_length']['mean']:.2f} entidades. "
            f"Estação gargalo identificada: {compiled['bottleneck_station']}."
        )

    md_text, html_text = build_reports(model, sim_results, exec_summary)
    return {
        "executive_summary": exec_summary,
        "report_md": md_text,
        "report_html": html_text,
        "execution_trace": _append_trace(
            state, "generate_report", "completed", "Relatório HTML/Markdown e recomendações gerados."
        ),
    }
