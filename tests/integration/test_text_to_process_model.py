from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agent.graph import build_graph


def test_text_to_process_model_flow_without_csv():
    """Valida entrada direta por texto (sem CSV/XLSX) usando Text-to-ProcessModel + HITL + SLA."""
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-text-only-1"}}

    res1 = graph.invoke(
        {
            "process_description": "Clientes chegam a cada 6 min e o atendimento dura 5 min com 1 servidor.",
            "sla_max_avg_wait": 4.0,
        },
        config,
    )
    assert "__interrupt__" in res1
    assert res1["__interrupt__"][0].value["type"] == "confirm_model"

    res2 = graph.invoke(Command(resume={"approved": True}), config)
    assert "simulation_results" in res2
    assert "auto_sizing" in res2["simulation_results"]
    assert res2["simulation_results"]["auto_sizing"]["target_met"] is True
    assert "report_html" in res2
