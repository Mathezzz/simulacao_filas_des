from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    SLATarget,
    StationSpec,
    TimeUnit,
)
from src.sim.sizing import auto_size_for_sla


def test_auto_size_finds_minimum_servers_for_sla():
    """Sistema com 1 servidor tem espera média > 10 min (rho=0.83).
    Com SLA max_avg_wait=3.0 min, o auto-sizing deve recomendar aumentar para 2 servidores.
    """
    model = ProcessModel(
        name="Auto_Sizing_Test",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 6.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                name="Atendimento",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            horizon=2000.0,
            warmup_duration=200.0,
            replications=10,
            base_seed=42,
            sla_target=SLATarget(max_avg_wait=3.0, max_servers_to_try=5),
        ),
    )
    res = auto_size_for_sla(model, model.simulation.sla_target)
    assert res["target_met"] is True
    assert res["recommended_station"] == "Atendimento"
    assert res["recommended_servers"] >= 2
    assert len(res["history"]) >= 2
