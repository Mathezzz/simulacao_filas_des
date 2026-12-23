from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.models.process_schema import ProcessModel, ScenarioSpec
from src.sim.compiler import validate_and_compile_model
from src.sim.engine import check_littles_law, run_replications
from src.sim.sizing import auto_size_for_sla


def build_default_scenarios(model: ProcessModel) -> list[ScenarioSpec]:
    """Gera cenários comparativos automáticos a partir do caso-base."""
    if model.simulation.scenarios:
        return model.simulation.scenarios

    compiled = validate_and_compile_model(model)
    bottleneck = compiled["bottleneck_station"] or model.stations[0].name
    base_servers = next((s.servers for s in model.stations if s.name == bottleneck), 1)

    return [
        ScenarioSpec(
            name=f"+1_servidor_{bottleneck}",
            description=f"Adiciona 1 servidor paralelo na estação gargalo ({bottleneck}: {base_servers} -> {base_servers + 1}).",
            station_overrides={bottleneck: {"servers": base_servers + 1}},
        ),
        ScenarioSpec(
            name=f"+2_servidores_{bottleneck}",
            description=f"Adiciona 2 servidores paralelos na estação gargalo ({bottleneck}: {base_servers} -> {base_servers + 2}).",
            station_overrides={bottleneck: {"servers": base_servers + 2}},
        ),
    ]


def apply_scenario(model: ProcessModel, scenario: ScenarioSpec) -> ProcessModel:
    """Retorna uma cópia do ProcessModel com os overrides do cenário aplicados."""
    cloned = deepcopy(model)
    for st in cloned.stations:
        if st.name in scenario.station_overrides:
            ov = scenario.station_overrides[st.name]
            if "servers" in ov:
                st.servers = int(ov["servers"])
    return cloned


def run_base_and_scenarios(model: ProcessModel) -> dict[str, Any]:
    """Executa o caso-base e todos os cenários comparativos, registrando erros sem mascarar."""
    results: dict[str, Any] = {"base": None, "scenarios": {}}

    base_compiled = validate_and_compile_model(model)
    base_sim = run_replications(model)
    base_little = check_littles_law(
        avg_queue_len=base_sim["summary"]["avg_queue_length"]["mean"],
        arrival_rate=base_compiled["total_arrival_rate"],
        avg_wait=base_sim["summary"]["avg_wait"]["mean"],
    )
    results["base"] = {
        "name": "Caso Base",
        "description": "Configuração atual confirmada.",
        "compiled": base_compiled,
        "simulation": base_sim,
        "littles_law": base_little,
        "error": None,
    }

    for sc in build_default_scenarios(model):
        try:
            sc_model = apply_scenario(model, sc)
            sc_compiled = validate_and_compile_model(sc_model)
            sc_sim = run_replications(sc_model)
            sc_little = check_littles_law(
                avg_queue_len=sc_sim["summary"]["avg_queue_length"]["mean"],
                arrival_rate=sc_compiled["total_arrival_rate"],
                avg_wait=sc_sim["summary"]["avg_wait"]["mean"],
            )
            results["scenarios"][sc.name] = {
                "name": sc.name,
                "description": sc.description,
                "compiled": sc_compiled,
                "simulation": sc_sim,
                "littles_law": sc_little,
                "error": None,
            }
        except Exception as exc:
            results["scenarios"][sc.name] = {
                "name": sc.name,
                "description": sc.description,
                "error": str(exc),
            }

    if model.simulation.sla_target is not None:
        results["auto_sizing"] = auto_size_for_sla(model, model.simulation.sla_target)

    return results
