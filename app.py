from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
import streamlit_shadcn_ui as ui
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agent.graph import build_graph

load_dotenv()

st.set_page_config(page_title="Simulação de Filas DES (LangGraph + SimPy)", layout="wide")

PIPELINE_NODES = [
    ("profile_data", "1. Perfil dos Dados"),
    ("confirm_mapping_hitl", "2. HITL: Mapeamento"),
    ("analyze_distributions", "3. Ajuste Estatístico"),
    ("draft_process_model", "4. Modelo Preliminar"),
    ("clarify_and_confirm_hitl", "5. HITL: Perguntas & Aprovação"),
    ("compile_and_validate_des", "6. Validação DES"),
    ("run_simulations", "7. Simulação & Cenários"),
    ("generate_report", "8. Relatório Final"),
]


@st.cache_resource
def _get_local_graph():
    return build_graph(checkpointer=MemorySaver())


def _check_langgraph_server(url: str) -> bool:
    try:
        import httpx

        resp = httpx.get(f"{url.rstrip('/')}/ok", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _run_step(payload: Any, thread_id: str, api_url: str, use_server: bool) -> dict[str, Any]:
    if use_server:
        from langgraph_sdk import get_sync_client

        client = get_sync_client(url=api_url)
        # Garante thread existente
        try:
            client.threads.get(thread_id)
        except Exception:
            client.threads.create(thread_id=thread_id)

        run_input = payload if not isinstance(payload, Command) else None
        command_payload = {"resume": payload.resume} if isinstance(payload, Command) else None

        last_values: dict[str, Any] = {}
        for chunk in client.runs.stream(
            thread_id,
            "queue_sim_agent",
            input=run_input,
            command=command_payload,
            stream_mode="values",
        ):
            if chunk.event == "values" and isinstance(chunk.data, dict):
                last_values = chunk.data
        return last_values

    graph = _get_local_graph()
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(payload, config)


def _notify_hitl_attention(interrupt_key: str) -> None:
    """Dispara toast, sinal sonoro (Web Audio API) e foco automático na área HITL."""
    if st.session_state.get("last_notified_interrupt") == interrupt_key:
        return
    st.session_state.last_notified_interrupt = interrupt_key
    st.toast("⏸ Ação humana necessária para continuar a simulação!", icon="🔔")
    components.html(
        """
        <script>
        (function() {
            try {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const now = ctx.currentTime;
                [587.33, 880.0].forEach((freq, i) => {
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sine";
                    osc.frequency.setValueAtTime(freq, now + i * 0.14);
                    gain.gain.setValueAtTime(0.15, now + i * 0.14);
                    gain.gain.exponentialRampToValueAtTime(0.001, now + i * 0.14 + 0.25);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(now + i * 0.14);
                    osc.stop(now + i * 0.14 + 0.25);
                });
            } catch (e) {}
            try {
                const doc = window.parent.document;
                const target = doc.getElementById("hitl-action-section");
                if (target) {
                    target.scrollIntoView({ behavior: "smooth", block: "center" });
                    setTimeout(() => {
                        const focusable = target.parentElement?.querySelector("input, select, textarea, button");
                        if (focusable) focusable.focus();
                    }, 350);
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def _render_stepper(trace: list[dict[str, Any]], has_interrupt: bool) -> None:
    completed_nodes = {t["node"] for t in trace if t.get("status") == "completed"}
    st.subheader("Acompanhamento da Execução (LangGraph)")
    col_steps, col_logs = st.columns([1, 4])

    with col_steps:
        st.caption("Etapas")
        next_marked = False
        for node_id, label in PIPELINE_NODES:
            if node_id in completed_nodes:
                st.success(f"✔ {label}")
            elif not next_marked:
                next_marked = True
                if has_interrupt:
                    st.warning(f"⏸ {label}")
                else:
                    st.info(f"⏳ {label}")
            else:
                st.caption(f"○ {label}")

    with col_logs:
        st.caption("Logs de Execução dos Nós")
        if trace:
            st.dataframe(pd.DataFrame(trace), use_container_width=True, height=380)
        else:
            st.info("Aguardando início da execução dos nós...")


def _inject_blue_theme() -> None:
    st.markdown(
        """
        <style>
        .ac-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.18);
        }
        .ac-hero h1 { color: #FFFFFF !important; margin: 0 0 0.25rem 0; font-size: 1.65rem; }
        .ac-hero p { color: #DBEAFE; margin: 0; font-size: 0.95rem; }
        div[data-testid="stSidebar"] { border-right: 1px solid #DBEAFE; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_blue_theme()
    st.markdown(
        """
        <div class="ac-hero">
            <h1>Simulação de Filas com Eventos Discretos</h1>
            <p>LangGraph + SimPy • Modelagem estatística, Human-in-the-Loop e dimensionamento inteligente</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_url = os.getenv("LANGGRAPH_API_URL", "http://localhost:2024")
    server_online = _check_langgraph_server(api_url)

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = {}

    with st.sidebar:
        st.header("Configuração")
        status_label = (
            "🟢 Agente IA: Conectado (API)" if server_online else "🟢 Agente IA: Ativo (Integrado)"
        )
        ui.badges(badge_list=[(status_label, "secondary")], class_name="mb-2")
        use_sample = st.selectbox(
            "Dataset de Exemplo",
            ["Nenhum (enviar arquivo)", "atendimento_simples.csv", "processo_duas_etapas.xlsx"],
        )
        uploaded = st.file_uploader("Ou envie CSV / XLSX", type=["csv", "xlsx", "xls"])
        process_desc = st.text_area(
            "Descrição do Processo (ou questão de fila)",
            value="Atendimento de clientes em fila única com registro de chegada, início e fim.",
        )
        sla_max_wait = st.number_input(
            "Meta SLA: Espera Média Máxima (min, 0 = desativado)",
            min_value=0.0,
            value=0.0,
            step=1.0,
        )

        if st.button("Novo Experimento", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.agent_state = {}
            st.rerun()

        start_btn = st.button("Iniciar Simulação", type="primary", use_container_width=True)

    if start_btn:
        file_path = ""
        if uploaded is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "sim_des_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(uploaded.name).name
            dest = tmp_dir / safe_name
            dest.write_bytes(uploaded.getvalue())
            file_path = str(dest)
        elif use_sample != "Nenhum (enviar arquivo)":
            file_path = str(Path("data/samples") / use_sample)

        if not file_path and not process_desc.strip():
            st.error("Informe uma descrição do processo ou selecione um arquivo CSV/XLSX.")
        else:
            init_payload: dict[str, Any] = {"process_description": process_desc}
            if file_path:
                init_payload["file_path"] = file_path
            if sla_max_wait > 0:
                init_payload["sla_max_avg_wait"] = float(sla_max_wait)
            with st.spinner("Executando etapas iniciais no LangGraph..."):
                st.session_state.agent_state = _run_step(
                    init_payload,
                    st.session_state.thread_id,
                    api_url,
                    server_online,
                )
            st.rerun()

    state = st.session_state.agent_state
    if not state:
        st.info("Configure o dataset e clique em **Iniciar Simulação** na barra lateral.")
        return

    interrupt_list = state.get("__interrupt__", [])
    _render_stepper(state.get("execution_trace", []), bool(interrupt_list))

    # --- HITL ---
    if interrupt_list:
        intr = interrupt_list[0]
        payload = intr.value if hasattr(intr, "value") else intr.get("value", intr)
        itype = payload.get("type")
        intr_key = f"{itype}:{payload.get('question_id', '')}:{len(state.get('execution_trace', []))}"

        st.divider()
        st.markdown('<div id="hitl-action-section"></div>', unsafe_allow_html=True)
        st.subheader("Interação Humana Necessária (HITL)")
        _notify_hitl_attention(intr_key)

        if itype == "confirm_mapping":
            st.write(payload.get("message"))
            if payload.get("warnings"):
                for w in payload["warnings"]:
                    st.warning(w)
            if payload.get("sample"):
                st.dataframe(pd.DataFrame(payload["sample"]), use_container_width=True)

            cols_avail = ["(nenhuma)", *payload.get("columns", [])]
            sugg = payload.get("suggested_mapping", {})
            new_map: dict[str, str | None] = {}
            c1, c2, c3, c4 = st.columns(4)
            for idx, field in enumerate(["arrival_time", "service_start", "service_end", "service_duration"]):
                with [c1, c2, c3, c4][idx]:
                    default = sugg.get(field) or "(nenhuma)"
                    sel = st.selectbox(field, cols_avail, index=cols_avail.index(default) if default in cols_avail else 0)
                    new_map[field] = None if sel == "(nenhuma)" else sel

            if st.button("Confirmar Mapeamento", type="primary"):
                with st.spinner("Ajustando distribuições..."):
                    st.session_state.agent_state = _run_step(
                        Command(resume={"mapping": new_map}),
                        st.session_state.thread_id,
                        api_url,
                        server_online,
                    )
                st.rerun()

        elif itype == "question":
            st.info(f"**Pergunta ({payload.get('impact', 'high')}):** {payload.get('question')}")
            opts = payload.get("suggested_options", [])
            ans = st.text_input("Sua resposta:", value=str(payload.get("default_value", "")))
            if opts:
                st.caption(f"Sugestões: {', '.join(opts)}")
            if st.button("Enviar Resposta", type="primary"):
                with st.spinner("Atualizando modelo..."):
                    st.session_state.agent_state = _run_step(
                        Command(resume={"answer": ans}),
                        st.session_state.thread_id,
                        api_url,
                        server_online,
                    )
                st.rerun()

        elif itype == "confirm_model":
            st.write(payload.get("message"))
            st.json(payload.get("process_model", {}))
            if st.button("Aprovar Modelo e Simular", type="primary"):
                with st.spinner("Compilando e executando simulações SimPy..."):
                    st.session_state.agent_state = _run_step(
                        Command(resume={"approved": True}),
                        st.session_state.thread_id,
                        api_url,
                        server_online,
                    )
                st.rerun()
        return

    # --- Resultados Finais ---
    if "simulation_results" in state:
        st.divider()
        st.subheader("Resultados da Simulação (Caso Base vs Cenários)")
        sim_res = state["simulation_results"]
        unit = sim_res["base"]["simulation"].get("unit", "min")
        wait_col = f"Espera Média ({unit})"
        p95_col = f"Espera P95 ({unit})"
        util_col = "Utilização dos Servidores (%)"

        entries = [sim_res["base"], *sim_res.get("scenarios", {}).values()]
        rows = []
        for e in entries:
            if e.get("error"):
                continue
            s = e["simulation"]["summary"]
            rows.append(
                {
                    "Cenário": e["name"],
                    wait_col: s["avg_wait"]["mean"],
                    p95_col: s["p95_wait"]["mean"],
                    "Fila Média (entidades)": s["avg_queue_length"]["mean"],
                    util_col: s["utilization"]["mean"] * 100,
                }
            )
        df_res = pd.DataFrame(rows)
        base_sum = sim_res["base"]["simulation"]["summary"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            ui.metric_card(
                title=f"Espera Média ({unit})",
                content=f"{base_sum['avg_wait']['mean']:.2f}",
                description="Caso Base",
                key="kpi_wait",
            )
        with k2:
            ui.metric_card(
                title=f"Espera P95 ({unit})",
                content=f"{base_sum['p95_wait']['mean']:.2f}",
                description="95% dos clientes",
                key="kpi_p95",
            )
        with k3:
            ui.metric_card(
                title="Fila Média",
                content=f"{base_sum['avg_queue_length']['mean']:.2f}",
                description="Entidades aguardando",
                key="kpi_q",
            )
        with k4:
            ui.metric_card(
                title="Utilização Servidores",
                content=f"{base_sum['utilization']['mean'] * 100:.1f}%",
                description="Taxa de ocupação",
                key="kpi_util",
            )

        st.dataframe(df_res, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"**Espera Média na Fila ({unit})**",
                help=f"Tempo médio que cada cliente/entidade aguarda na fila antes de iniciar o atendimento, medido em {unit}.",
            )
            fig_wait = px.bar(
                df_res,
                x="Cenário",
                y=wait_col,
                title=f"Espera Média na Fila ({unit}) por Cenário",
                color_discrete_sequence=["#2563EB"],
            )
            st.plotly_chart(fig_wait, use_container_width=True)
        with c2:
            st.markdown(
                "**Utilização dos Servidores / Atendentes (%)**",
                help="Percentual do tempo em que os servidores/atendentes estiveram ocupados realizando atendimentos (vs. ociosos). Valores próximos ou acima de 100% indicam saturação e gargalo.",
            )
            fig_util = px.bar(
                df_res,
                x="Cenário",
                y=util_col,
                title="Utilização dos Servidores (%) por Cenário",
                color_discrete_sequence=["#1D4ED8"],
            )
            st.plotly_chart(fig_util, use_container_width=True)

        st.subheader("Análise Executiva e Recomendações")
        st.markdown(state.get("executive_summary", ""))

        if "auto_sizing" in sim_res:
            sz = sim_res["auto_sizing"]
            st.subheader("Dimensionamento Automático (Meta de SLA)")
            if sz["target_met"]:
                st.success(
                    f"Meta atingida! Recomendação: **{sz['recommended_servers']} servidor(es)** na estação **{sz['recommended_station']}**."
                )
            else:
                st.warning("Meta de SLA não foi atingida dentro do limite de servidores testados.")
            st.dataframe(pd.DataFrame(sz["history"]), use_container_width=True)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Baixar Relatório HTML", state.get("report_html", ""), file_name="relatorio_simulacao.html", mime="text/html")
        with d2:
            st.download_button("Baixar Relatório MD", state.get("report_md", ""), file_name="relatorio_simulacao.md", mime="text/markdown")
        with d3:
            st.download_button(
                "Baixar Modelo JSON",
                json.dumps(state.get("process_model", {}), indent=2, ensure_ascii=False),
                file_name="process_model.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
