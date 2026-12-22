from __future__ import annotations

from typing import Any

from src.models.process_schema import ProcessModel


def validate_and_compile_model(model: ProcessModel) -> dict[str, Any]:
    """Valida topologia, estabilidade analítica (rho) e retorna metadados compilados para execução SimPy."""
    base_unit = model.simulation.base_unit

    total_arrival_rate = 0.0
    for src in model.sources:
        mean_iat = src.interarrival_distribution.mean_in_unit(base_unit)
        if mean_iat is None or mean_iat <= 0:
            raise ValueError(f"Fonte '{src.name}' sem média de interchegada válida.")
        total_arrival_rate += src.batch_size / mean_iat

    station_checks: list[dict[str, Any]] = []
    bottleneck_station = None
    max_rho = -1.0

    for st in model.stations:
        mean_svc = st.service_distribution.mean_in_unit(base_unit)
        if mean_svc is None or mean_svc <= 0:
            raise ValueError(f"Estação '{st.name}' sem média de serviço válida.")
        mu = 1.0 / mean_svc
        rho = total_arrival_rate / (st.servers * mu)
        stable = rho < 1.0
        station_checks.append(
            {
                "station": st.name,
                "servers": st.servers,
                "arrival_rate": total_arrival_rate,
                "service_rate_per_server": mu,
                "rho": rho,
                "stable": stable,
            }
        )
        if rho > max_rho:
            max_rho = rho
            bottleneck_station = st.name

    return {
        "valid": True,
        "base_unit": base_unit.value,
        "total_arrival_rate": total_arrival_rate,
        "is_system_stable": all(c["stable"] for c in station_checks),
        "bottleneck_station": bottleneck_station,
        "max_rho": max_rho,
        "station_checks": station_checks,
    }
