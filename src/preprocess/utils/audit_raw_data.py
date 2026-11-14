"""Reproduce the raw CSV statistics reported in the preprocessing README."""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd


GAME_FILES = ['cs2_all_tiers_games.csv', *(f'cs2_tier{i}_games.csv' for i in range(1, 4))]
LOOKUP_FILES = ['players.csv', 'teams.csv', 'tournaments.csv']
PLAYER_SLOTS = [f'team{team}_player{slot}' for team in (1, 2) for slot in range(1, 6)]
PLAYER_FIELDS = {
    'name': '', 'id': '_id', 'kills': '_kills', 'deaths': '_deaths',
    'assists': '_assists', 'adr': '_adr', 'kast': '_kast', 'kddiff': '_kddiff',
}
MISSING_TOKENS = {'', 'na', 'n/a', 'nan', 'null', 'none', '<na>'}


def player_columns(field):
    return [slot + PLAYER_FIELDS[field] for slot in PLAYER_SLOTS]


def report_file(name, raw, missing):
    print(f'\n=== {name}: {len(raw):,} rows x {len(raw.columns)} columns ===')
    print('Fields:', ', '.join(raw.columns))
    print('Exact duplicate rows:', raw.duplicated().sum())
    print('Missing tokens:', dict(Counter(raw.to_numpy()[missing.to_numpy()])))

    if name in LOOKUP_FILES:
        key = raw.columns[0]
        print('Duplicate nonmissing keys:', raw.loc[~missing[key], key].duplicated().sum())
        print('Missing cells by field:', missing.sum().to_dict())
        if missing.any(axis=1).any():
            print('Affected keys (up to 10):', raw.loc[missing.any(axis=1), key].head(10).tolist())
        return

    print('is_total counts:', raw['is_total'].value_counts().to_dict())
    for flag, block in missing.groupby(raw['is_total']):
        print(f'\nis_total={flag}: {len(block):,} rows, '
              f'{block.any(axis=1).sum():,} affected rows, {block.to_numpy().sum():,} missing cells')
        field_counts = block.sum()
        print('Missing cells by field (including zero counts):')
        print(field_counts.to_string())
        print('Player field totals across the ten slots:')
        for field in PLAYER_FIELDS:
            slots = block[player_columns(field)]
            print(f'  {field}: {slots.to_numpy().sum():,} cells, {slots.any(axis=1).sum():,} rows')


def report_tier1(games, lookups):
    maps = games.loc[games['is_total'].str.casefold().eq('false').fillna(False)]
    print('\n=== Tier 1 map checks ===')
    print('Duplicate nonmissing game_id:', maps['game_id'].dropna().duplicated().sum())
    print('Date range:', maps['datetime'].min(), 'to', maps['datetime'].max())
    timestamps = pd.to_datetime(maps['datetime'], errors='coerce')
    print('Missing or unparseable timestamps:', timestamps.isna().sum())
    shared_timestamp = maps.duplicated(['match_id', 'datetime'], keep=False) & timestamps.notna()
    print('Series with shared map timestamps:', maps.loc[shared_timestamp, 'match_id'].nunique())
    print('bestOf values:', maps['bestOf'].value_counts(dropna=False).to_dict())

    scores = maps[['score1_game', 'score2_game']].apply(pd.to_numeric, errors='coerce')
    left, right = scores['score1_game'], scores['score2_game']
    valid_scores = (scores.ge(0) & scores.mod(1).eq(0)).all(axis=1) & left.ne(right)
    known_map = maps[['map_id', 'map_name']].notna().all(axis=1)
    source_win = maps['team1_win'].str.casefold().map({'1': True, '0': False, 'true': True, 'false': False})
    print('Invalid or missing scores:', (~valid_scores).sum())
    print('Missing map ID or name:', (~known_map).sum())
    print('Missing map identity and at least one score:', (~known_map & scores.isna().any(axis=1)).sum())
    print('Rows with only one of map_id and map_name missing:', maps['map_id'].isna().ne(maps['map_name'].isna()).sum())
    print('Rows with exactly one map score missing:', maps[['score1_game', 'score2_game']].isna().sum(axis=1).eq(1).sum())
    print('team1_win disagreements with valid map scores:', (valid_scores & source_win.notna() & source_win.ne(left.gt(right))).sum())

    complete_players = maps[[slot + PLAYER_FIELDS[field] for slot in PLAYER_SLOTS
                             for field in ('id', 'kills', 'deaths', 'assists', 'adr', 'kast')]].notna().all(axis=1)
    required = ['game_id', 'match_id', 'team1_id', 'team2_id']
    usable = known_map & valid_scores & timestamps.notna() & maps[required].notna().all(axis=1)
    print('Maps with usable keys and scores:', usable.sum())
    print('Usable maps with all player IDs and five performance fields:', (usable & complete_players).sum())
    print('Player coverage by year:')
    print(pd.crosstab(timestamps.dt.year, complete_players).rename(columns={False: 'incomplete', True: 'complete'}).to_string())

    absent = maps.isna()
    co_missing = all(absent[slot + '_kills'].equals(absent[slot + PLAYER_FIELDS[field]])
                     for slot in PLAYER_SLOTS for field in ('name', 'deaths', 'assists', 'adr', 'kast', 'kddiff'))
    print('Player name and all six stats missing in the same slots:', co_missing)
    print('Slots with player ID but missing kills:', sum((~absent[slot + '_id'] & absent[slot + '_kills']).sum() for slot in PLAYER_SLOTS))
    print('Slots with kills but missing player ID:', sum((absent[slot + '_id'] & ~absent[slot + '_kills']).sum() for slot in PLAYER_SLOTS))
    for field in ('id', 'kills', 'deaths', 'assists', 'adr', 'kast', 'kddiff'):
        original = maps[player_columns(field)]
        numeric = original.apply(pd.to_numeric, errors='coerce')
        print(f'{field}: {numeric.eq(0).sum().sum():,} observed zeroes, '
              f'{(original.notna() & numeric.isna()).sum().sum():,} invalid numeric cells, '
              f'range [{numeric.min().min()}, {numeric.max().max()}]')

    for file, columns, key in [
        ('players.csv', player_columns('id'), 'player_id'),
        ('teams.csv', ['team1_id', 'team2_id'], 'team_id'),
        ('tournaments.csv', ['tournament'], 'tournament'),
    ]:
        values = maps[columns].stack().dropna()
        print(f'{file}: {(~values.isin(lookups[file][key])).sum():,} unmatched nonmissing Tier 1 keys')


DEFAULT_RAW_DIR = Path(__file__).resolve().parents[3] / 'data' / 'raw'


def audit_raw_data(raw_dir=DEFAULT_RAW_DIR):
    raw_frames = {}
    clean_frames = {}
    for name in GAME_FILES + LOOKUP_FILES:
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(f'Expected CSV not found: {path}')
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        stripped = raw.apply(lambda column: column.str.strip())
        missing = stripped.apply(lambda column: column.str.casefold().isin(MISSING_TOKENS))
        report_file(name, raw, missing)
        raw_frames[name] = raw
        clean_frames[name] = stripped.mask(missing)

    all_tiers = raw_frames[GAME_FILES[0]]
    tier_frames = [raw_frames[name] for name in GAME_FILES[1:]]
    same_schema = all(list(frame.columns) == list(all_tiers.columns) for frame in tier_frames)
    print('\nAll four game files share the same ordered fields:', same_schema)
    if same_schema:
        combined = pd.concat(tier_frames, ignore_index=True)
        print('All tiers equals the three tier files combined (including row multiplicity):',
              Counter(all_tiers.itertuples(index=False, name=None)) == Counter(combined.itertuples(index=False, name=None)))

    report_tier1(clean_frames['cs2_tier1_games.csv'], clean_frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR,
                        help='Directory with the seven Kaggle CSVs (default: repository data/raw).')
    args = parser.parse_args()
    try:
        audit_raw_data(args.raw_dir)
    except FileNotFoundError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
