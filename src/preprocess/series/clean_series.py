"""Export the Tier 1 series table with the resolved series formats."""

# Each pair lists the retained and removed summary game_id. See series_report.md.
REVIEWED_DUPLICATES = {
    '7287899': ('-153225', '-153223'),
    '7298940': ('-153267', '-153266'),
}


def deduplicate_series(series):
    removed = []
    duplicates = series.loc[series['match_id'].duplicated(keep=False)]
    for match_id, group in duplicates.groupby('match_id', sort=False):
        decision = REVIEWED_DUPLICATES.get(match_id)
        if decision is None or sorted(group['game_id']) != sorted(decision):
            raise ValueError(f'Unexpected duplicate summaries for match_id {match_id}')
        removed.extend(group.index[group['game_id'].eq(decision[1])])
    print(f'Removed {len(removed)} duplicate series summaries')
    return series.drop(index=removed)


def clean_series(series):
    series = deduplicate_series(series)
    # This summary lacks both final scores and has no map rows. See series_report.md.
    missing_result = series['match_id'].eq('10095505')
    print(f'Removed {missing_result.sum()} reviewed series summaries with no final result')
    series = series.loc[~missing_result]
    return series.drop(columns=['game_id', 'score1_game', 'score2_game', 'map_id', 'map_name'])
