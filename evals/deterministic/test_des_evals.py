import json
from pathlib import Path

import pytest

from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    StationSpec,
    TimeUnit,
)
from src.sim.compiler import validate_and_compile_model
from src.sim.engine import run_replications

CASES_PATH = Path(__file__).parent / "des_cases.json"
CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_deterministic_des_eval(case):
    model = ProcessModel(
        name=case["id"],
        description=case["description"],
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential",
                    params={"mean": case["interarrival_mean"]},
                    unit=TimeUnit.MINUTES,
                )
            )
        ],
        stations=[
            StationSpec(
                name=st["name"],
                servers=st["servers"],
                service_distribution=DistributionSpec(
                    family="exponential",
                    params={"mean": st["service_mean"]},
                    unit=TimeUnit.MINUTES,
                ),
            )
            for st in case["stations"]
        ],
        simulation=SimulationConfig(horizon=3000.0, warmup_duration=300.0, replications=15, base_seed=42),
    )

    compiled = validate_and_compile_model(model)
    exp = case["expected"]

    assert compiled["is_system_stable"] is exp["is_stable"]
    assert exp["rho_min"] <= compiled["max_rho"] <= exp["rho_max"]
    assert compiled["bottleneck_station"] == exp["bottleneck"]

    sim = run_replications(model)
    avg_wait = sim["summary"]["avg_wait"]["mean"]
    assert exp["avg_wait_min"] <= avg_wait <= exp["avg_wait_max"]
