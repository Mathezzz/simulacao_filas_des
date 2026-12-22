from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.models.process_schema import DistributionSpec, Provenance, TimeUnit


def extract_interarrivals_minutes(df: pd.DataFrame, arrival_col: str) -> tuple[np.ndarray, list[str]]:
    """Deriva intervalos entre chegadas (em minutos) ordenados cronologicamente."""
    notes: list[str] = []
    ts = pd.to_datetime(df[arrival_col], errors="coerce").dropna().sort_values()
    if len(ts) < 2:
        return np.array([], dtype=float), ["Amostra insuficiente (<2) para calcular interchegadas."]

    diffs_min = ts.diff().dt.total_seconds().dropna() / 60.0
    # Filtrar intervalos negativos ou nulos extremos apenas registrando nota
    zero_count = int((diffs_min <= 0).sum())
    if zero_count > 0:
        notes.append(f"{zero_count} chegadas simultâneas (intervalo 0) detectadas; ajustadas para epsilon.")
    diffs_clean = np.maximum(diffs_min.to_numpy(dtype=float), 1e-4)

    # Verificar possível salto noturno/entre dias (> 4h)
    large_gaps = int((diffs_clean > 240.0).sum())
    if large_gaps > 0:
        notes.append(
            f"{large_gaps} intervalos > 4h detectados (possível fechamento entre turnos/dias)."
        )

    return diffs_clean, notes


def extract_service_times_minutes(
    df: pd.DataFrame,
    start_col: str | None = None,
    end_col: str | None = None,
    duration_col: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extrai durações de serviço em minutos a partir de (início, fim) ou coluna direta."""
    notes: list[str] = []
    if start_col and end_col and start_col in df.columns and end_col in df.columns:
        s_dt = pd.to_datetime(df[start_col], errors="coerce")
        e_dt = pd.to_datetime(df[end_col], errors="coerce")
        dur = (e_dt - s_dt).dt.total_seconds() / 60.0
        invalid = int((dur <= 0).sum())
        if invalid > 0:
            notes.append(f"{invalid} durações <= 0 descartadas no cálculo do serviço.")
        valid = dur[dur > 0].dropna().to_numpy(dtype=float)
        return valid, notes

    if duration_col and duration_col in df.columns:
        vals = pd.to_numeric(df[duration_col], errors="coerce").dropna()
        valid = vals[vals > 0].to_numpy(dtype=float)
        return valid, notes

    return np.array([], dtype=float), ["Nenhuma coluna de tempo de serviço encontrada."]


def detect_hourly_seasonality(df: pd.DataFrame, arrival_col: str) -> dict[str, Any]:
    """Verifica se a taxa de chegada varia significativamente por hora do dia."""
    ts = pd.to_datetime(df[arrival_col], errors="coerce").dropna()
    if len(ts) < 10:
        return {"has_seasonality": False, "note": "Amostra insuficiente para avaliar sazonalidade horária."}

    counts_by_hour = ts.dt.hour.value_counts().sort_index()
    if len(counts_by_hour) < 2:
        return {"has_seasonality": False, "note": "Apenas uma faixa horária observada."}

    cv = float(counts_by_hour.std() / max(counts_by_hour.mean(), 1e-9))
    return {
        "has_seasonality": cv > 0.45,
        "hourly_cv": cv,
        "peak_hour": int(counts_by_hour.idxmax()),
        "hourly_counts": {int(k): int(v) for k, v in counts_by_hour.items()},
    }


def fit_best_distribution(
    data: np.ndarray,
    unit: TimeUnit = TimeUnit.MINUTES,
    min_pvalue: float = 0.05,
) -> DistributionSpec:
    """Ajusta distribuições candidatas por MLE/KS/AIC e recorre à empírica se nenhuma aderir."""
    if len(data) < 5:
        raise ValueError("São necessárias pelo menos 5 observações para ajustar uma distribuição.")

    if float(np.std(data)) < 1e-9:
        return DistributionSpec(
            family="constant",
            params={"value": float(np.mean(data))},
            unit=unit,
            sample_size=len(data),
            fit_method="exact_constant",
            provenance=Provenance.DATA_OBSERVED,
        )

    candidates: list[tuple[str, dict[str, float], float, float, float]] = []
    n = len(data)

    # 1. Exponencial
    loc_e, scale_e = stats.expon.fit(data, floc=0)
    ks_stat, ks_p = stats.kstest(data, "expon", args=(loc_e, scale_e))
    ll = float(np.sum(stats.expon.logpdf(data, loc=loc_e, scale=scale_e)))
    aic = 2 * 1 - 2 * ll
    candidates.append(("exponential", {"mean": float(scale_e)}, float(ks_stat), float(ks_p), float(aic)))

    # 2. Lognormal
    s_ln, loc_ln, scale_ln = stats.lognorm.fit(data, floc=0)
    ks_stat, ks_p = stats.kstest(data, "lognorm", args=(s_ln, loc_ln, scale_ln))
    ll = float(np.sum(stats.lognorm.logpdf(data, s=s_ln, loc=loc_ln, scale=scale_ln)))
    aic = 2 * 2 - 2 * ll
    candidates.append(
        (
            "lognormal",
            {"mu": float(np.log(scale_ln)), "sigma": float(s_ln), "mean": float(np.mean(data))},
            float(ks_stat),
            float(ks_p),
            float(aic),
        )
    )

    # 3. Gamma
    a_g, loc_g, scale_g = stats.gamma.fit(data, floc=0)
    ks_stat, ks_p = stats.kstest(data, "gamma", args=(a_g, loc_g, scale_g))
    ll = float(np.sum(stats.gamma.logpdf(data, a=a_g, loc=loc_g, scale=scale_g)))
    aic = 2 * 2 - 2 * ll
    candidates.append(
        (
            "gamma",
            {"shape": float(a_g), "scale": float(scale_g), "mean": float(a_g * scale_g)},
            float(ks_stat),
            float(ks_p),
            float(aic),
        )
    )

    # Seleciona menor AIC entre as que passam no KS (p >= min_pvalue)
    passing = [c for c in candidates if c[3] >= min_pvalue]
    if passing:
        best = min(passing, key=lambda x: x[4])
        return DistributionSpec(
            family=best[0],  # type: ignore[arg-type]
            params=best[1],
            unit=unit,
            sample_size=n,
            fit_method="MLE + KS + AIC",
            ks_stat=best[2],
            ks_pvalue=best[3],
            aic=best[4],
            provenance=Provenance.DATA_OBSERVED,
        )

    # Fallback para distribuição empírica (não força paramétrica)
    return DistributionSpec(
        family="empirical",
        params={"mean": float(np.mean(data))},
        unit=unit,
        empirical_values=[float(v) for v in data[:2000]],
        sample_size=n,
        fit_method="empirical_fallback (nenhuma paramétrica passou no KS)",
        limitations=["Nenhuma distribuição paramétrica aderiu com p >= 0.05; usada distribuição empírica."],
        provenance=Provenance.DATA_OBSERVED,
    )
