"""Shared Tier 1 format resolution and cleaned CSV export."""

import pandas as pd


# Match-level format confirmations from HLTV. See series/series_report.md for the sources.
VERIFIED_FORMATS = {'1518000': 1, '1518003': 1}

# Verified BO3s mislabeled as BO1 in Kaggle v10. See series/series_report.md.
VERIFIED_BO3_CORRECTIONS = {
    '10080161', '1820216', '1263575', '1263578',
    '934500', '934501', '934502', '934503', '934504', '934505',
    '10066736', '10066737', '10066738', '799131', '799132',
    '10066673', '10066672', '10066128', '10066122', '10066123',
}

def normalize_best_of(values):
    numbers = pd.to_numeric(values.str.strip(), errors='coerce')
    return numbers.where(numbers.isin([1, 3, 5])).astype('Int64')


def map_winner_labels(maps):
    scores = maps[['score1_game', 'score2_game']].apply(pd.to_numeric, errors='coerce')
    left, right = scores['score1_game'], scores['score2_game']
    valid = (scores.ge(0) & scores.mod(1).eq(0)).all(axis=1) & left.ne(right)
    return left.gt(right).astype('Int64').where(valid)


def infer_multimap_formats(games, series, recorded_ids):
    metadata = ['team1_id', 'team2_id', 'score1_match', 'score2_match', 'games_played']
    summary_groups = series.loc[series['match_id'].ne('') & ~series['match_id'].isin(recorded_ids)].groupby('match_id')
    inferred = {}
    for match_id, maps in games.loc[games['match_id'].isin(summary_groups.groups)].groupby('match_id'):
        if len(maps) < 2 or maps['game_id'].str.strip().eq('').any() or maps['game_id'].duplicated().any():
            continue

        summary = summary_groups.get_group(match_id)
        match_metadata = pd.concat([maps[metadata], summary[metadata]], ignore_index=True)
        score_fields = metadata[2:]
        match_metadata[score_fields] = match_metadata[score_fields].apply(pd.to_numeric, errors='coerce')
        if (match_metadata.isna().any().any()
                or match_metadata[metadata[:2]].eq('').any().any()
                or not match_metadata.nunique().eq(1).all()):
            continue

        labels = map_winner_labels(maps)
        wins1, wins2 = labels.eq(1).sum(), labels.eq(0).sum()
        result = match_metadata.iloc[0]
        winner_wins = max(wins1, wins2)
        if (labels.notna().all() and wins1 != wins2 and winner_wins in (2, 3)
                and len(maps) == result['games_played']
                and (wins1, wins2) == (result['score1_match'], result['score2_match'])):
            inferred[match_id] = 2 * winner_wins - 1

    return pd.Series(inferred, dtype='Int64')


def write_cleaned(frame, consistent_formats, inferred_formats, destination):
    original = frame['bestOf']
    normalized = normalize_best_of(original)
    from_recorded = normalized.fillna(frame['match_id'].map(consistent_formats))
    from_verified = from_recorded.fillna(frame['match_id'].map(VERIFIED_FORMATS).astype('Int64'))
    cleaned = from_verified.fillna(frame['match_id'].map(inferred_formats))
    remaining = cleaned.isna()
    series_wins = frame[['score1_match', 'score2_match']].apply(pd.to_numeric, errors='coerce')
    games_played = pd.to_numeric(frame['games_played'], errors='coerce')
    comparable = cleaned.notna() & series_wins.notna().all(axis=1) & games_played.notna()
    conflict = (series_wins.max(axis=1).ne((cleaned + 1) // 2)
                | games_played.gt(cleaned)
                | games_played.ne(series_wins.sum(axis=1)))
    output = frame.drop(columns='is_total').assign(bestOf=cleaned)
    output.insert(output.columns.get_loc('bestOf') + 1, 'bestof_result_conflict',
                  conflict.astype('boolean').where(comparable))
    output.to_csv(destination, index=False, encoding='utf-8', lineterminator='\n')

    print(f'{destination.name}: {len(frame):,} rows')
    print(f'Blank bestOf values before cleaning: {original.str.strip().eq("").sum()}')
    print(f'Nonblank unsupported values: {(original.str.strip().ne("") & normalized.isna()).sum()}')
    print(f'Values filled from recorded formats: {(normalized.isna() & from_recorded.notna()).sum()}')
    print(f'Values filled from verified match pages: {(from_recorded.isna() & from_verified.notna()).sum()}')
    print(f'Values inferred from complete series results: {(from_verified.isna() & ~remaining).sum()}')
    print(f'Missing bestOf values after cleaning: {remaining.sum()}')
    if remaining.any():
        match_ids = frame.loc[remaining, 'match_id'].drop_duplicates()
        print('Unresolved match IDs:', ', '.join(match_ids))
    return output


def resolve_formats(games, series):
    for frame in (games, series):
        mislabeled = (frame['match_id'].isin(VERIFIED_BO3_CORRECTIONS)
                      & normalize_best_of(frame['bestOf']).eq(1))
        frame.loc[mislabeled, 'bestOf'] = '3'
        print(f'Verified BO1-to-BO3 corrections: {mislabeled.sum()} rows')

    evidence = pd.concat([games[['match_id', 'bestOf']], series[['match_id', 'bestOf']]], ignore_index=True)
    evidence['bestOf'] = normalize_best_of(evidence['bestOf'])
    evidence = evidence.loc[evidence['match_id'].str.strip().ne('')].dropna(subset=['bestOf'])
    formats_by_match = evidence.groupby('match_id')['bestOf']
    format_counts = formats_by_match.nunique()
    consistent_formats = formats_by_match.first().loc[format_counts.eq(1)]
    known_ids = format_counts.index.union(pd.Index(VERIFIED_FORMATS))
    inferred_formats = infer_multimap_formats(games, series, known_ids)

    print(f'Conflicting series formats: {format_counts.gt(1).sum()}')
    print('Inferred formats by match_id:', inferred_formats.to_dict())
    return consistent_formats, inferred_formats
