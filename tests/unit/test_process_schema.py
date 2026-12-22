import pytest
from pydantic import ValidationError

from src.models.process_schema import (
    ArrivalSource,
    DistributionSpec,
    ProcessModel,
    SimulationConfig,
    StationSpec,
    TimeUnit,
    convert_time,
)


def test_convert_time():
    assert convert_time(1.0, TimeUnit.HOURS, TimeUnit.MINUTES) == 60.0
    assert convert_time(120.0, TimeUnit.SECONDS, TimeUnit.MINUTES) == 2.0


def test_process_model_valid_simple():
    model = ProcessModel(
        sources=[
            ArrivalSource(
                interarrival_distribution=DistributionSpec(
                    family="exponential", params={"mean": 5.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
        stations=[
            StationSpec(
                service_distribution=DistributionSpec(
                    family="exponential", params={"mean": 4.0}, unit=TimeUnit.MINUTES
                )
            )
        ],
    )
    assert model.sources[0].interarrival_distribution.mean_in_unit(TimeUnit.MINUTES) == 5.0


def test_warmup_must_be_less_than_horizon():
    with pytest.raises(ValidationError):
        SimulationConfig(horizon=100.0, warmup_duration=100.0)
