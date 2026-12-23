from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.models.process_schema import ProcessModel, SLATarget
from src.sim.compiler import validate_and_compile_model
from src.sim.engine import run_replications


def _check_sla(sim_summary: dict[str, Any], sla: SLATarget) -> bool:
    avg_wait = sim_summary["avg_wait"]["mean"]
    p95_wait = sim_summary["p95_wait"]["mean"]
    arrivals = max(1.0, sim_summary["total_arrivals"]["mean"])
    renege_rate = sim_summary.get("total_reneged", {}).get("mean", 0.0) / arrivals

    if sla.max_avg_wait is not None and avg_wait > sla.max_avg_wait:
        return False
    if sla.max_p95_wait is not None and p95_wait > sla.max_p95_wait:
        return False
    if sla.max_renege_rate is not None and renege_rate > sla.max_renege_rate:
        return False
    return True


def auto_size_for_sla(model: ProcessModel, sla: SLATarget) -> dict[str, Any]:
    """Incrementa servidores na estação gargalo até atender ao SLATarget ou atingir o limite."""
    working = deepcopy(model)
    history: list[dict[str, Any]] = []
    target_met = False
    recommended_station = None
    recommended_servers = None

    for step in range(sla.max_servers_to_try):
        compiled = validate_and_compile_model(working)
        sim = run_replications(working)
        summary = sim["summary"]
        met = _check_sla(summary, sla)

        bottleneck = compiled["bottleneck_station"] or working.stations[0].name
        bn_servers = next(st.servers for st in working.stations if st.name == bottleneck)

        history.append(
            {
                "step": step,
                "bottleneck_station": bottleneck,
                "servers_map": {st.name: st.servers for st in working.stations},
                "avg_wait": summary["avg_wait"]["mean"],
                "p95_wait": summary["p95_wait"]["mean"],
                "utilization": summary["utilization"]["mean"],
                "sla_met": met,
            }
        )

        if met:
            target_met = True
            recommended_station = bottleneck
            recommended_servers = bn_servers
            break

        # Incrementa 1 servidor na estação gargalo atual para a próxima iteração
        for st in working.stations:
            if st.name == bottleneck:
                st.servers += 1
                break

    return {
        "target_met": target_met,
        "recommended_station": recommended_station,
        "recommended_servers": recommended_servers,
        "sla_target": sla.model_dump(),
        "history": history,
    }
