from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agent.graph import build_graph


def test_langgraph_hitl_end_to_end():
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-hitl-1"}}

    # 1. Inicia até o HITL de mapeamento
    res1 = graph.invoke(
        {
            "process_description": "Atendimento de clientes em balcão único",
            "file_path": "data/samples/atendimento_simples.csv",
        },
        config,
    )
    assert "__interrupt__" in res1
    assert res1["__interrupt__"][0].value["type"] == "confirm_mapping"

    # 2. Confirma mapeamento -> vai até primeira pergunta HITL (q_servers)
    res2 = graph.invoke(Command(resume={"mapping": res1["column_mapping"]}), config)
    assert "__interrupt__" in res2
    assert res2["__interrupt__"][0].value["question_id"] == "q_servers"

    # 3. Responde servidores=2 -> vai até confirmação final do modelo
    res3 = graph.invoke(Command(resume={"answer": 2}), config)
    assert "__interrupt__" in res3
    assert res3["__interrupt__"][0].value["type"] == "confirm_model"

    # 4. Aprova modelo -> compila, simula e gera relatório
    res4 = graph.invoke(Command(resume={"approved": True}), config)
    assert "simulation_results" in res4
    assert "report_html" in res4
    assert len(res4["execution_trace"]) >= 7
