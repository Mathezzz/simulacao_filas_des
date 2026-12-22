from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.sim.engine import check_littles_law, run_replications


def test_mm1_analytical_and_littles_law():
    """Valida fila M/M/1 (lambda=1/5 min=0.2/min, mu=1/3 min=0.333/min, rho=0.6).
    Analítico: Wq = rho / (mu - lambda) = 0.6 / 0.1333 = 4.5 min; Lq = 0.9.
    """
    model = ProcessModel(
        name="MM1_Validation",
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                servers=1,
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 3.0}, unit=TimeUnit.MINUTES
                ),
            )
        ],
        simulation=SimulationConfig(
            base_unit=TimeUnit.MINUTES,
            horizon=5000.0,
            warmup_duration=500.0,
            replications=20,
            base_seed=100,
        ),
    )
    res = run_replications(model)
    s = res["summary"]
    assert abs(s["utilization"]["mean"] - 0.6) < 0.05
    assert 3.5 < s["avg_wait"]["mean"] < 5.8
    little = check_littles_law(
        avg_queue_len=s["avg_queue_length"]["mean"],
        arrival_rate=0.2,
        avg_wait=s["avg_wait"]["mean"],
        tol=0.15,
    )
    assert little["passed"]
