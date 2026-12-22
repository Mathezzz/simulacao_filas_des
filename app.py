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


def _render_stepper(trace: list[dict[str, Any]], has_interrupt: bool) -> None:
    completed_nodes = {t["node"] for t in trace if t.get("status") == "completed"}
    st.subheader("Acompanhamento da Execução (LangGraph)")
    cols = st.columns(len(PIPELINE_NODES))
    next_marked = False
    for idx, (node_id, label) in enumerate(PIPELINE_NODES):
        with cols[idx]:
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

    if trace:
        with st.expander("Logs de Execução dos Nós", expanded=False):
            st.dataframe(pd.DataFrame(trace), use_container_width=True)


def main() -> None:
    st.title("Simulação de Filas com Eventos Discretos (LangGraph + SimPy)")

    api_url = os.getenv("LANGGRAPH_API_URL", "http://localhost:2024")
    server_online = _check_langgraph_server(api_url)

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = {}

    with st.sidebar:
        st.header("Configuração")
        st.caption(
            f"LangGraph Server (`langgraph.json`): {'🟢 Online' if server_online else '🟡 Offline (usando modo local)'}"
        )
        use_sample = st.selectbox(
            "Dataset de Exemplo",
            ["Nenhum (enviar arquivo)", "atendimento_simples.csv", "processo_duas_etapas.xlsx"],
        )
        uploaded = st.file_uploader("Ou envie CSV / XLSX", type=["csv", "xlsx", "xls"])
        process_desc = st.text_area(
            "Descrição do Processo",
            value="Atendimento de clientes em fila única com registro de chegada, início e fim.",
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
            dest = tmp_dir / uploaded.name
            dest.write_bytes(uploaded.getvalue())
            file_path = str(dest)
        elif use_sample != "Nenhum (enviar arquivo)":
            file_path = str(Path("data/samples") / use_sample)

        if not file_path:
            st.error("Selecione um dataset de exemplo ou envie um arquivo CSV/XLSX.")
        else:
            with st.spinner("Executando etapas iniciais no LangGraph..."):
                st.session_state.agent_state = _run_step(
                    {"process_description": process_desc, "file_path": file_path},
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

        st.divider()
        st.subheader("Interação Humana Necessária (HITL)")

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
        entries = [sim_res["base"], *sim_res.get("scenarios", {}).values()]
        rows = []
        for e in entries:
            if e.get("error"):
                continue
            s = e["simulation"]["summary"]
            rows.append(
                {
                    "Cenário": e["name"],
                    "Espera Média": s["avg_wait"]["mean"],
                    "Espera P95": s["p95_wait"]["mean"],
                    "Fila Média": s["avg_queue_length"]["mean"],
                    "Utilização (%)": s["utilization"]["mean"] * 100,
                }
            )
        df_res = pd.DataFrame(rows)
        st.dataframe(df_res, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.bar(df_res, x="Cenário", y="Espera Média", title="Espera Média por Cenário"), use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(df_res, x="Cenário", y="Utilização (%)", title="Utilização (%) por Cenário"), use_container_width=True)

        st.subheader("Análise Executiva e Recomendações")
        st.markdown(state.get("executive_summary", ""))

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
