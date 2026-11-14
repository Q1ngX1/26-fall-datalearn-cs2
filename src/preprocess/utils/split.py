"""Load and split the raw Tier 1 CSV for preprocessing."""

from pathlib import Path

import pandas as pd

RAW_DATA_DIR = Path(__file__).resolve().parents[3] / 'data' / 'raw'


def load_tier1_tables():
    source = RAW_DATA_DIR / 'cs2_tier1_games.csv'

    # Keep IDs, blank cells, and other field values as stored in the source.
    tier1 = pd.read_csv(source, dtype=str, keep_default_na=False)
    row_types = tier1['is_total'].str.strip().str.casefold()
    invalid_types = row_types.loc[~row_types.isin(['false', 'true'])]
    if not invalid_types.empty:
        raise ValueError(f'Unexpected is_total values: {invalid_types.value_counts().to_dict()}')

    return tier1.loc[row_types.eq('false')].copy(), tier1.loc[row_types.eq('true')].copy()
