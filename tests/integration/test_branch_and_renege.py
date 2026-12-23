from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    RouteOption,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.reporting.report_builder import build_mermaid_diagram
from src.sim.engine import run_replications


def test_queue_with_reneging():
    """Testa abandono por paciência máxima na fila (Bank Renege):
    Chegadas rápidas (IAT=2 min) e serviço lento (4 min) em 1 servidor com paciência=3 min.
    Espera-se taxa significativa de abandono (reneged > 0) e estabilidade da fila pela evasão.
    """
    model = ProcessModel(
        name="Renege_Test",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 2.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                name="Guiche",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 4.0}, unit=TimeUnit.MINUTES
                ),
                renege_distribution=DistributionSpec(
                    family="constant", params={"value": 3.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(horizon=1000.0, warmup_duration=100.0, replications=10, base_seed=55),
    )
    res = run_replications(model)
    st_sum = res["stations_summary"][0]
    assert st_sum["reneged"]["mean"] > 50
    assert 0.25 < st_sum["renege_rate"]["mean"] < 0.75
    assert "Reneged" in build_mermaid_diagram(model)


def test_conditional_branch_and_rework():
    """Testa roteamento condicional (Branch):
    Triagem envia 50% direto para Saída (None) e 50% para Revisão;
    Revisão devolve 20% para Triagem (retrabalho) e 80% para Saída.
    """
    model = ProcessModel(
        name="Branch_Rework_Test",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 6.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                name="Triagem",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 2.0}, unit=TimeUnit.MINUTES
                ),
                routes=[
                    RouteOption(target_station="Revisao", probability=0.5),
                    RouteOption(target_station=None, probability=0.5),
                ],
            ),
            StationSpec(
                name="Revisao",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 3.0}, unit=TimeUnit.MINUTES
                ),
                routes=[
                    RouteOption(target_station="Triagem", probability=0.2),
                    RouteOption(target_station=None, probability=0.8),
                ],
            ),
        ],
        simulation=SimulationConfig(horizon=2000.0, warmup_duration=200.0, replications=10, base_seed=77),
    )
    res = run_replications(model)
    st_tri, st_rev = res["stations_summary"]
    # Revisao recebe cerca de metade + retrabalho das chegadas de Triagem
    assert 0.35 < (st_rev["arrivals"]["mean"] / st_tri["arrivals"]["mean"]) < 0.75
    assert "50%" in build_mermaid_diagram(model)
