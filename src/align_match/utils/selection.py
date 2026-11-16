"""Read and validate the map selection recorded in William's handoff."""

from io import BytesIO
import subprocess

import pandas as pd


WILLIAM_REVISION = '4e0202503047624c7095fe20ca99cb600369252d'
WILLIAM_PATH = '11.13 William/cs2_wanted_games.csv'


def load_selected_maps(repository):
    blob = f'{WILLIAM_REVISION}:{WILLIAM_PATH}'
    try:
        data = subprocess.check_output(['git', 'show', blob], cwd=repository)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f'Cannot read {blob}. Fetch the remote history and retry.') from error

    handoff = pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False,
                          usecols=['is_total', 'game_id', 'match_id'])
    row_type = handoff['is_total'].str.strip().str.casefold()
    if not row_type.isin(['true', 'false']).all():
        raise ValueError('Unexpected is_total value in the handoff.')

    maps = handoff.loc[row_type.eq('false'), ['game_id', 'match_id']]
    if (maps.empty or maps.eq('').any().any() or not maps['game_id'].is_unique):
        raise ValueError('Expected a nonempty selection with unique map IDs and populated series IDs.')
    return maps
