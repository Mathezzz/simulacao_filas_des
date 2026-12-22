from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def list_excel_sheets(file_path: str | Path) -> list[str]:
    """Lista as abas disponíveis em um arquivo Excel."""
    xl = pd.ExcelFile(file_path)
    return [str(s) for s in xl.sheet_names]


def load_tabular_file(file_path: str | Path, sheet_name: str | None = None) -> pd.DataFrame:
    """Lê CSV ou XLSX com detecção básica de separador."""
    p = Path(file_path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(p, sep=None, engine="python")
        except Exception:
            return pd.read_csv(p)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(p, sheet_name=sheet_name or 0)
    raise ValueError(f"Formato de arquivo não suportado: {suffix}")


def _suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    lower_map = {c.lower(): c for c in columns}

    def find_first(keywords: list[str]) -> str | None:
        for kw in keywords:
            for lc, orig in lower_map.items():
                if kw in lc:
                    return orig
        return None

    return {
        "arrival_time": find_first(["chegada", "arrival", "entrada", "timestamp_chegada", "created"]),
        "service_start": find_first(["inicio", "start", "atendimento_inicio"]),
        "service_end": find_first(["fim", "end", "termino", "conclusao"]),
        "service_duration": find_first(["duracao", "duration", "tempo_servico", "service_time"]),
        "station": find_first(["estacao", "station", "etapa", "stage"]),
        "entity_type": find_first(["tipo", "entity", "categoria", "servico"]),
    }


def profile_dataframe(df: pd.DataFrame, file_name: str = "dataset") -> dict[str, Any]:
    """Gera perfil completo, sugestões de mapeamento e alertas de qualidade."""
    warnings: list[str] = []
    n_rows, n_cols = df.shape

    null_counts = {str(col): int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    if null_counts:
        warnings.append(f"Colunas com valores ausentes: {null_counts}")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"{dup_count} linhas duplicadas detectadas.")

    suggested = _suggest_column_mapping([str(c) for c in df.columns])

    # Checar inconsistência start > end quando ambos existem
    s_col, e_col = suggested.get("service_start"), suggested.get("service_end")
    if s_col and e_col:
        s_dt = pd.to_datetime(df[s_col], errors="coerce")
        e_dt = pd.to_datetime(df[e_col], errors="coerce")
        invalid_order = int(((e_dt - s_dt).dt.total_seconds() < 0).sum())
        if invalid_order > 0:
            warnings.append(f"{invalid_order} registros com fim do atendimento anterior ao início.")

    # Detectar possível dado agregado por hora (ex.: coluna de contagem/volume sem timestamps individuais)
    col_names_lower = " ".join(str(c).lower() for c in df.columns)
    if any(k in col_names_lower for k in ["qtd", "quantidade", "volume", "contagem", "count"]) and not suggested.get(
        "arrival_time"
    ):
        warnings.append(
            "Os dados parecem agregados por período (sem timestamps individuais de chegada); "
            "não é possível recuperar fielmente a variabilidade individual."
        )

    dtypes = {str(c): str(df[c].dtype) for c in df.columns}
    sample_records = df.head(5).fillna("").astype(str).to_dict(orient="records")

    return {
        "file_name": file_name,
        "rows": n_rows,
        "columns": [str(c) for c in df.columns],
        "dtypes": dtypes,
        "suggested_mapping": suggested,
        "warnings": warnings,
        "sample": sample_records,
    }
