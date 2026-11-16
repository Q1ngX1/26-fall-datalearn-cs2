"""Compare the cleaned Tier 1 outputs with William's committed handoff."""

from io import BytesIO
from pathlib import Path
import subprocess

import pandas as pd

from team_ids import normalize_team_name

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'src' / 'preprocess' / 'output'
WILLIAM_REVISION = '4e02025'
SIDES = (1, 2)


def william_table(name):
    blob = f'{WILLIAM_REVISION}:11.13 William/cs2_wanted_{name}.csv'
    return pd.read_csv(BytesIO(subprocess.check_output(['git', 'show', blob], cwd=ROOT)))


def main():
    games = pd.read_csv(OUTPUT / 'tier1_games_cleaned.csv')
    series = pd.read_csv(OUTPUT / 'tier1_series_cleaned.csv')
    wanted, players, teams, events = [william_table(name) for name in ('games', 'players', 'teams', 'tournaments')]
    maps = wanted.loc[~wanted['is_total']]
    assert games['game_id'].is_unique and games['game_id'].notna().all()
    assert series['match_id'].is_unique and series['match_id'].notna().all()
    assert not games['bestof_result_conflict'].any()
    required = ['map_id', 'map_name', 'score1_game', 'score2_game', 'team1_map_win', 'map_round_count']
    assert games[required].notna().all().all()
    assert games['team1_map_win'].eq(games['score1_game'].gt(games['score2_game']).astype(int)).all()
    joined = games.merge(series, on='match_id', validate='many_to_one', suffixes=('', '_series'))
    assert len(joined) == len(games)
    for side in SIDES:
        for field in (f'team{side}_id', f'team{side}', f'team{side}_canonical_id'):
            assert joined[field].notna().all() and joined[field].eq(joined[f'{field}_series']).all()
    assert games['team1_canonical_id'].ne(games['team2_canonical_id']).all()
    overlap = maps.merge(games, on='game_id', suffixes=('_remote', '_local'), validate='one_to_one')
    assert len(overlap) == len(maps)
    for field in ('match_id', 'datetime', 'team1_id', 'team2_id'):
        assert overlap[f'{field}_remote'].eq(overlap[f'{field}_local']).all()
    print('Core rows (maps, series), wanted rows, wanted maps:', len(games), len(series), len(wanted), len(maps))
    print('Wanted summaries matched by match_id:', wanted.loc[wanted['is_total'], 'match_id'].isin(series['match_id']).sum())
    for field in ('team1', 'team2', 'score1_game', 'score2_game', 'map_name', 'bestOf', 'team1_win'):
        left, right = overlap[f'{field}_remote'], overlap[f'{field}_local']
        print(field, 'different game IDs:', overlap.loc[~(left.eq(right) | (left.isna() & right.isna())), 'game_id'].tolist())
    print('William team1_win differs from local map label:', overlap['team1_win_remote'].ne(overlap['team1_map_win']).sum())

    def name_key(values):
        return values.fillna('').map(normalize_team_name)

    player_ids = {side: [f'team{side}_player{i}_id' for i in range(1, 6)] for side in SIDES}
    slots = []
    for side, columns in player_ids.items():
        for field in columns:
            assert overlap[f'{field}_remote'].eq(overlap[f'{field}_local']).all()
        columns = ['game_id', 'datetime', f'team{side}', *columns]
        frame = games.loc[games['game_id'].isin(maps['game_id']), columns]
        frame = frame.rename(columns={f'team{side}': 'team_name'})
        remote_names = maps.set_index('game_id')[f'team{side}']
        frame['william_team_name'] = frame['game_id'].map(remote_names)
        slots.append(frame.melt(id_vars=['game_id', 'datetime', 'team_name', 'william_team_name'], value_name='player_id'))
    slots = pd.concat(slots, ignore_index=True).reset_index(names='slot')
    players = players.assign(team_key=name_key(players['team_name']))
    print('Player rows, unique IDs:', len(players), players['player_id'].nunique())
    print('Wanted slots with player ID in remote table:', slots['player_id'].isin(players['player_id']).sum(), '/', len(slots))
    for name_column in ('team_name', 'william_team_name'):
        candidates = slots.assign(team_key=name_key(slots[name_column])).merge(players, on=['player_id', 'team_key'])
        day = pd.to_datetime(candidates['datetime']).dt.normalize()
        active = candidates.loc[day.between(pd.to_datetime(candidates['first_match_date']),
                                            pd.to_datetime(candidates['last_match_date']))]
        matches = active['slot'].value_counts()
        print(name_column, 'player/team/date matches (zero, one, many):',
              len(slots) - len(matches), matches.eq(1).sum(), matches.gt(1).sum())

    totals = teams.loc[teams['row_type'].eq('total')]
    assert name_key(totals['team_name']).is_unique
    team_keys = set(name_key(totals['team_name']))
    lineups = teams.loc[teams['row_type'].eq('lineup')]
    lineup_keys = {
        (normalize_team_name(row.team_name), tuple(sorted(int(value) for value in row.player_ids.split('|'))))
        for row in lineups.itertuples(index=False)
    }
    print('Team rows (total, lineup), distinct lineup keys:', len(totals), len(lineups), len(lineup_keys))
    for label, frame in [('full', games), ('wanted', games.loc[games['game_id'].isin(maps['game_id'])])]:
        print(label, 'team total matches by side:', [name_key(frame[f'team{side}']).isin(team_keys).sum() for side in SIDES])
        lineup_matches = 0
        for side, ids in player_ids.items():
            complete = frame.dropna(subset=ids)
            for name, *roster in complete[[f'team{side}', *ids]].itertuples(index=False, name=None):
                lineup_matches += (normalize_team_name(name), tuple(sorted(map(int, roster)))) in lineup_keys
        print(label, 'lineup matches by team and exact five IDs:', lineup_matches, '/', len(frame) * 2)
        print(label, 'event matches:', frame['tournament'].isin(events['tournament']).sum(), '/', len(frame))
    assert events['tournament'].is_unique and events[['tournament', 'weight']].notna().all().all()


if __name__ == '__main__':
    main()
