import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

COLUMNS = (
    [f"X{i}" for i in range(1, 17)]
    + [f"Y{i}" for i in range(1, 17)]
    + [f"P{i}" for i in range(1, 17)]
    + ["Powerall"]
)

def load_dataset(scenario: str) -> pd.DataFrame:
    path = DATA_DIR / f"{scenario}_Data.csv"
    df = pd.read_csv(path, header=None)
    df.columns = COLUMNS
    
    return df

def split_development_data(data, feature_cols, *, test_size, random_state):
    layout_groups = data.groupby(
        ["scenario", *feature_cols], dropna=False, sort=False
    ).ngroup()

    group_table = (
        data[["scenario"]]
        .assign(layout_group=layout_groups)
        .drop_duplicates("layout_group")
    )

    fit_groups, test_groups = train_test_split(
        group_table["layout_group"],
        stratify=group_table["scenario"],
        test_size=test_size,
        random_state=random_state,
    )

    fit_data = data.loc[layout_groups.isin(fit_groups)].reset_index(drop=True)
    interpolation = data.loc[layout_groups.isin(test_groups)].reset_index(drop=True)
    return fit_data, interpolation