import pandas as pd

from src.data.profiler import profile_dataframe


def test_profile_dataframe_detects_mapping_and_warnings():
    df = pd.DataFrame(
        {
            "timestamp_chegada": ["2026-01-01 08:00", "2026-01-01 08:05", "2026-01-01 08:05"],
            "atendimento_inicio": ["2026-01-01 08:01", "2026-01-01 08:06", "2026-01-01 08:06"],
            "atendimento_fim": ["2026-01-01 08:04", "2026-01-01 08:03", "2026-01-01 08:03"],
        }
    )
    prof = profile_dataframe(df, "teste.csv")
    assert prof["rows"] == 3
    assert prof["suggested_mapping"]["arrival_time"] == "timestamp_chegada"
    assert prof["suggested_mapping"]["service_start"] == "atendimento_inicio"
    assert prof["suggested_mapping"]["service_end"] == "atendimento_fim"
    assert any("duplicadas" in w for w in prof["warnings"])
    assert any("anterior ao início" in w for w in prof["warnings"])
