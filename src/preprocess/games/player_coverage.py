"""Fill missing player display names and count lineup coverage on map rows."""

import pandas as pd

from utils.split import RAW_DATA_DIR


PERFORMANCE_FIELDS = ('kills', 'deaths', 'assists', 'adr', 'kast', 'kddiff')
# Match-lineup evidence is recorded in games_report.md.
VERIFIED_DISPLAY_NAMES = {'1318': 'ViTaL', '5312': 'ViTaL', '26751': 'd0jca'}


def add_player_coverage(games):
    source = RAW_DATA_DIR / 'players.csv'
    players = pd.read_csv(source, dtype=str, keep_default_na=False)
    players = players.loc[players['player_id'].str.strip().ne('')]
    names = players.set_index('player_id', verify_integrity=True)['player_name']
    names = names.loc[names.str.strip().ne('')]

    games = games.copy()
    position = games.columns.get_loc('team1_player1_id')
    for team in ('team1', 'team2'):
        slots = [f'{team}_player{slot}' for slot in range(1, 6)]
        known_ids = pd.DataFrame(index=games.index)
        has_performance = pd.DataFrame(index=games.index)
        names_filled = 0
        verified_names_filled = 0
        for slot in slots:
            player_id = games[f'{slot}_id'].str.strip()
            display_name = player_id.map(names)
            fill = games[slot].str.strip().eq('') & display_name.notna()
            games.loc[fill, slot] = display_name.loc[fill]
            names_filled += int(fill.sum())
            verified_name = player_id.map(VERIFIED_DISPLAY_NAMES)
            fill_verified = games[slot].str.strip().eq('') & verified_name.notna()
            games.loc[fill_verified, slot] = verified_name.loc[fill_verified]
            verified_names_filled += int(fill_verified.sum())

            known_ids[slot] = player_id.ne('')
            stats = games[[f'{slot}_{field}' for field in PERFORMANCE_FIELDS]]
            has_performance[slot] = stats.apply(pd.to_numeric, errors='coerce').notna().any(axis=1)

        games.insert(position, f'{team}_known_player_id_count', known_ids.sum(axis=1))
        games.insert(position + 1, f'{team}_player_performance_count', has_performance.sum(axis=1))
        position += 2
        print(f'{team} display names filled from players.csv: {names_filled:,}')
        print(f'{team} display names filled from verified lineups: {verified_names_filled:,}')

    return games
