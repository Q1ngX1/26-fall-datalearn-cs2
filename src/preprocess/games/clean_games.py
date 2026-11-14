"""Apply map-specific repairs, labels, and player coverage before export."""

import pandas as pd

from games.map_repairs import fill_verified_map_results
from games.player_coverage import add_player_coverage
from utils.bestof import map_winner_labels, write_cleaned


# Official result differs from the score played on the server.
ADJUDICATED_MAP_ROUNDS = {('1560068', '119736'): 23}


def clean_games(games, consistent_formats, inferred_formats, output_dir):
    games = fill_verified_map_results(games)
    labels = map_winner_labels(games)
    games.insert(games.columns.get_loc('team1_win') + 1, 'team1_map_win', labels)
    adjusted_rounds = pd.Series(
        [ADJUDICATED_MAP_ROUNDS.get(key) for key in zip(games['match_id'], games['game_id'])],
        index=games.index, dtype='Int64',
    )
    score_rounds = games[['score1_game', 'score2_game']].apply(pd.to_numeric, errors='coerce').sum(axis=1)
    rounds = score_rounds.where(labels.notna()).astype('Int64')
    position = games.columns.get_loc('team1_map_win') + 1
    games.insert(position, 'map_round_count', adjusted_rounds.fillna(rounds))
    games.insert(position + 1, 'map_result_adjudicated', adjusted_rounds.notna())
    print(f'Map labels: {labels.notna().sum():,} present, {labels.isna().sum():,} missing')
    games = add_player_coverage(games)
    return write_cleaned(games, consistent_formats, inferred_formats, output_dir / 'tier1_games_cleaned.csv')
