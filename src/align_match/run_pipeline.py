"""Export the phase-one records corresponding to William's map selection."""

from pathlib import Path

import pandas as pd

from utils.selection import load_selected_maps


TEAM_DISPLAY_NAMES = {'BETBOOM TEAM': 'BetBoom Team'}


def main():
    root = Path(__file__).resolve().parent
    source = root.parent / 'preprocess' / 'output'
    games = pd.read_csv(source / 'tier1_games_cleaned.csv', dtype=str, keep_default_na=False)
    series = pd.read_csv(source / 'tier1_series_cleaned.csv', dtype=str, keep_default_na=False)
    selected = load_selected_maps(root.parents[1])

    if (not games['game_id'].is_unique or games['game_id'].eq('').any()
            or not series['match_id'].is_unique or series['match_id'].eq('').any()):
        raise ValueError('Expected unique, populated phase-one map and series keys.')

    phase_one_match_ids = games.set_index('game_id')['match_id']
    mismatches = ~selected['game_id'].map(phase_one_match_ids).eq(selected['match_id'])
    if mismatches.any():
        raise ValueError(f"Missing maps or conflicting match IDs: {selected.loc[mismatches, 'game_id'].tolist()}")

    games = games.loc[games['game_id'].isin(selected['game_id'])]
    match_ids = games['match_id'].unique()
    missing_series = sorted(set(match_ids) - set(series['match_id']))
    if missing_series:
        raise ValueError(f'Missing series for selected maps: {missing_series}')
    series = series.loc[series['match_id'].isin(match_ids)]

    output = root / 'output'
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('tier1_games_aligned.csv', games), ('tier1_series_aligned.csv', series)]:
        rows = rows.replace({column: TEAM_DISPLAY_NAMES for column in ('team1', 'team2')})
        rows.to_csv(output / filename, index=False, encoding='utf-8', lineterminator='\n')
        print(f'{filename}: {len(rows):,} rows × {len(rows.columns)} columns')


if __name__ == '__main__':
    main()
