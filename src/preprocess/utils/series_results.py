"""Apply reviewed result corrections and export the remaining review queue."""

import pandas as pd


# Sources and match details are recorded in series/series_report.md.
BUDAPEST_BO1_IDS = {str(match_id) for match_id in range(5711839, 5711847)}


def repair_series_results(games, series):
    for frame in (games, series):
        budapest = frame['match_id'].isin(BUDAPEST_BO1_IDS)
        frame.loc[budapest, 'bestOf'] = '1'
        team1_wins = pd.to_numeric(frame.loc[budapest, 'score1_match'])
        frame.loc[budapest, 'team1_win'] = team1_wins.eq(1).astype(int).astype(str)

        nrg_voca = frame['match_id'].eq('7298927')
        frame.loc[nrg_voca, ['score1_match', 'score2_match', 'team1_win']] = ['2.0', '0.0', '1']


def write_series_review_queue(series, games, destination):
    missing_format = series['bestOf'].isna()
    conflict = series['bestof_result_conflict'].fillna(False)
    fields = ['match_id', 'datetime', 'tournament', 'team1', 'team2',
              'bestOf', 'score1_match', 'score2_match', 'games_played']
    queue = series.loc[missing_format | conflict, fields].copy()
    queue['issue'] = pd.Series('format_result_conflict', index=queue.index)
    queue.loc[missing_format.loc[queue.index], 'issue'] = 'missing_bestof'
    queue['map_rows'] = queue['match_id'].map(games['match_id'].value_counts()).fillna(0).astype(int)
    queue.to_csv(destination, sep='\t', index=False, encoding='utf-8', lineterminator='\n')
