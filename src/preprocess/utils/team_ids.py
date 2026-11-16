"""Map each Tier 1 series participant to a shared team ID."""

import unicodedata
from uuid import NAMESPACE_URL, uuid5

import pandas as pd


def normalize_team_name(name):
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def add_team_ids(games, series, crosswalk_path):
    participants = []
    for side in (1, 2):
        columns = ['match_id', f'team{side}_id', f'team{side}']
        participants.append(series[columns].set_axis(['match_id', 'source_team_id', 'source_team_name'], axis=1))
    crosswalk = pd.concat(participants, ignore_index=True)
    crosswalk['team_name_key'] = crosswalk['source_team_name'].map(normalize_team_name)
    if (crosswalk['source_team_id'].str.strip().eq('').any()
            or crosswalk['source_team_id'].duplicated().any()
            or crosswalk['team_name_key'].eq('').any()):
        raise ValueError('Expected one named participant per Tier 1 source team ID')

    # The source spells this team both ways. See series_report.md for the evidence.
    reviewed_alias = crosswalk['team_name_key'].eq('betboom team')
    crosswalk['mapping_basis'] = 'normalized_name'
    crosswalk.loc[reviewed_alias, 'mapping_basis'] = 'verified_case_alias'
    canonical_ids = {
        key: str(uuid5(NAMESPACE_URL, f'cs2-tier1-team:{key}'))
        for key in crosswalk['team_name_key'].unique()
    }
    crosswalk['canonical_team_id'] = crosswalk['team_name_key'].map(canonical_ids)
    by_source_id = crosswalk.set_index('source_team_id')

    for frame in (series, games):
        for side in (1, 2):
            source_column = f'team{side}_id'
            source_ids = frame[source_column]
            if (not source_ids.map(by_source_id['match_id']).eq(frame['match_id']).all()
                    or not source_ids.map(by_source_id['source_team_name']).eq(frame[f'team{side}']).all()):
                raise ValueError(f'Tier 1 participant does not match the crosswalk for {source_column}')
            frame.insert(frame.columns.get_loc(source_column) + 1, f'team{side}_canonical_id',
                         source_ids.map(by_source_id['canonical_team_id']))
        if frame['team1_canonical_id'].eq(frame['team2_canonical_id']).any():
            raise ValueError('Team ID mapping placed both sides of a match on the same team')

    crosswalk.sort_values('source_team_id').to_csv(
        crosswalk_path, sep='\t', index=False, encoding='utf-8', lineterminator='\n',
    )
    print(f'Team crosswalk: {len(crosswalk):,} source IDs, {len(canonical_ids):,} canonical IDs')
