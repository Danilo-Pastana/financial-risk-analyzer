from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {"company_name", "status_label", "year", *[f"X{i}" for i in range(1, 19)]}
FEATURE_COLUMNS = [f"X{i}" for i in range(1, 19)]


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(sorted(missing))}")
    df = df.copy()
    df["status_label"] = df["status_label"].astype(str).str.strip().str.lower()
    invalid = set(df["status_label"].dropna().unique()) - {"alive", "failed"}
    if invalid:
        raise ValueError(f"Rótulos inesperados em status_label: {sorted(invalid)}")
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["target"] = df["status_label"].map({"alive": 0, "failed": 1})
    if df["target"].isna().any():
        raise ValueError("Existem rótulos ausentes ou inválidos.")
    if df["company_name"].isna().any():
        raise ValueError("company_name contém valores ausentes; não é possível controlar grupos.")
    return df
