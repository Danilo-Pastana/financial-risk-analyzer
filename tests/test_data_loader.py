from pathlib import Path
import pandas as pd
import pytest
from src.data_loader import load_dataset


def test_loads_project_dataset():
    path = Path(__file__).parents[1] / "data" / "dataset.csv"
    df = load_dataset(path)
    assert {"target", "company_name", "year"}.issubset(df.columns)
    assert set(df.target.unique()) == {0, 1}


def test_rejects_missing_required_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"company_name": ["A"], "status_label": ["alive"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        load_dataset(path)
