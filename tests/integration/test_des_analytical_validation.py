from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.sim.compiler import validate_and_compile_model
from src.sim.engine import check_littles_law, run_replications


def test_mm2_parallel_servers():
    """Valida M/M/2: lambda=0.3/min, mu=0.2/min, c=2 -> rho=0.75."""
    model = ProcessModel(
        name="MM2",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 1.0 / 0.3}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                servers=2,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(horizon=4000.0, warmup_duration=400.0, replications=15),
    )
    compiled = validate_and_compile_model(model)
    assert compiled["is_system_stable"] is True
    assert abs(compiled["max_rho"] - 0.75) < 1e-6

    res = run_replications(model)
    u = res["summary"]["utilization"]["mean"]
    assert abs(u - 0.75) < 0.05


def test_series_two_stations_bottleneck():
    """Valida 2 estações em série onde a Estação 2 é o gargalo."""
    model = ProcessModel(
        name="Series_2",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 10.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                name="Triagem",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 4.0}, unit=TimeUnit.MINUTES
                ),
            ),
            StationSpec(
                name="Atendimento",
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 8.0}, unit=TimeUnit.MINUTES
                ),
            ),
        ],
        simulation=SimulationConfig(horizon=3000.0, warmup_duration=300.0, replications=10),
    )
    compiled = validate_and_compile_model(model)
    assert compiled["bottleneck_station"] == "Atendimento"
    res = run_replications(model)
    st1, st2 = res["stations_summary"]
    assert st2["utilization"]["mean"] > st1["utilization"]["mean"]


def test_batch_arrivals_and_unstable_detection():
    """Valida chegadas em lote (batch_size=3) e detecção de sistema instável (rho > 1)."""
    model = ProcessModel(
        name="Batch_Unstable",
        sources=[
            ArrivalSource(
                batch_size=3,
                interarrival_distribution=DistributionSpec(
                    family="constant", params={"value": 5.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        stations=[
            StationSpec(
                servers=1,
                service_distribution=DistributionSpec(
                    family="constant", params={"value": 2.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(horizon=500.0, warmup_duration=50.0, replications=5),
    )
    compiled = validate_and_compile_model(model)
    # lambda = 3/5 = 0.6/min, mu = 0.5/min -> rho = 1.2 > 1
    assert compiled["is_system_stable"] is False
    assert compiled["max_rho"] > 1.0
    res = run_replications(model)
    assert res["summary"]["utilization"]["mean"] > 0.95
    little = check_littles_law(
        res["summary"]["avg_queue_length"]["mean"],
        0.6,
        res["summary"]["avg_wait"]["mean"],
    )
    # Em sistema instável, Little estacionário não precisa fechar
    assert isinstance(little["relative_error"], float)
