import pandas as pd
from src.modeling import split_by_company


def test_company_groups_do_not_overlap():
    rows = []
    for i in range(120):
        for year in range(3):
            rows.append({"company_name": f"C{i}", "target": i % 2, "year": 2000 + year})
    df = pd.DataFrame(rows)
    train, val, test = split_by_company(df, seed=7)
    groups = [set(x.company_name) for x in (train, val, test)]
    assert not (groups[0] & groups[1])
    assert not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])
