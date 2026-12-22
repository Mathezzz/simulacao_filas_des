import numpy as np
import pandas as pd

from src.data.distributions import (
    extract_interarrivals_minutes,
    extract_service_times_minutes,
    fit_best_distribution,
)
from src.models.process_schema import TimeUnit


def test_extract_and_fit_exponential():
    rng = np.random.default_rng(42)
    iats = rng.exponential(scale=5.0, size=200)
    spec = fit_best_distribution(iats, unit=TimeUnit.MINUTES)
    assert spec.family in {"exponential", "gamma", "lognormal"}
    assert spec.sample_size == 200


def test_extract_timestamps_from_df():
    df = pd.DataFrame(
        {
            "chegada": ["2026-01-01 08:00:00", "2026-01-01 08:05:00", "2026-01-01 08:11:00"],
            "inicio": ["2026-01-01 08:00:00", "2026-01-01 08:05:00", "2026-01-01 08:11:00"],
            "fim": ["2026-01-01 08:03:00", "2026-01-01 08:09:00", "2026-01-01 08:15:00"],
        }
    )
    iats, _ = extract_interarrivals_minutes(df, "chegada")
    svcs, _ = extract_service_times_minutes(df, start_col="inicio", end_col="fim")
    assert len(iats) == 2
    assert list(svcs) == [3.0, 4.0, 4.0]
