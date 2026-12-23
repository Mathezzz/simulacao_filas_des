from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    analyze_distributions_node,
    clarify_and_confirm_hitl_node,
    compile_and_validate_des_node,
    confirm_mapping_hitl_node,
    draft_process_model_node,
    generate_report_node,
    parse_text_process_node,
    profile_data_node,
    run_simulations_node,
)
from src.agent.state import SimulationAgentState


def _route_entry(state: SimulationAgentState) -> str:
    if state.get("file_path"):
        return "profile_data"
    return "parse_text_process"


def _route_after_hitl(state: SimulationAgentState) -> str:
    if state.get("model_confirmed"):
        return "compile_and_validate_des"
    return "draft_process_model"


def build_graph(checkpointer: Any = None):
    """Constrói o grafo LangGraph. Passe checkpointer=None para uso no langgraph dev."""
    builder = StateGraph(SimulationAgentState)

    builder.add_node("profile_data", profile_data_node)
    builder.add_node("confirm_mapping_hitl", confirm_mapping_hitl_node)
    builder.add_node("analyze_distributions", analyze_distributions_node)
    builder.add_node("parse_text_process", parse_text_process_node)
    builder.add_node("draft_process_model", draft_process_model_node)
    builder.add_node("clarify_and_confirm_hitl", clarify_and_confirm_hitl_node)
    builder.add_node("compile_and_validate_des", compile_and_validate_des_node)
    builder.add_node("run_simulations", run_simulations_node)
    builder.add_node("generate_report", generate_report_node)

    builder.add_conditional_edges(
        START,
        _route_entry,
        {
            "profile_data": "profile_data",
            "parse_text_process": "parse_text_process",
        },
    )
    builder.add_edge("profile_data", "confirm_mapping_hitl")
    builder.add_edge("confirm_mapping_hitl", "analyze_distributions")
    builder.add_edge("analyze_distributions", "draft_process_model")
    builder.add_edge("parse_text_process", "draft_process_model")
    builder.add_edge("draft_process_model", "clarify_and_confirm_hitl")
    builder.add_conditional_edges(
        "clarify_and_confirm_hitl",
        _route_after_hitl,
        {
            "draft_process_model": "draft_process_model",
            "compile_and_validate_des": "compile_and_validate_des",
        },
    )
    builder.add_edge("compile_and_validate_des", "run_simulations")
    builder.add_edge("run_simulations", "generate_report")
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer)


# Grafo exportado para langgraph.json (langgraph dev gerencia o checkpointer)
graph = build_graph()
