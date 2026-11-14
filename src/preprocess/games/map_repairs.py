"""Verified Tier 1 map repairs. Evidence is recorded in games_report.md."""

# (match_id, game_id) -> (map_name, Kaggle map_id, Team 1 rounds, Team 2 rounds)
VERIFIED_MAPS = {
    ('6908080', '125742'): ('Ancient', '24', '11', '13'),
    ('5167054', '124602'): ('Overpass', '4', '9', '13'),
    ('3051906', '123280'): ('Inferno', '5', '13', '2'),
    ('3051908', '123275'): ('Dust2', '6', '13', '3'),
    ('3037941', '123241'): ('Inferno', '5', '13', '9'),
    ('2933834', '123196'): ('Mirage', '8', '9', '13'),
    ('2398118', '122403'): ('Ancient', '24', '11', '13'),
    ('1541155', '119517'): ('Inferno', '5', '13', '2'),
    ('1526582', '119200'): ('Ancient', '24', '13', '7'),
    ('1518000', '119136'): ('Mirage', '8', '13', '11'),
    ('1435171', '118866'): ('Nuke', '2', '8', '13'),
    ('1435173', '118848'): ('Inferno', '5', '13', '9'),
    ('1252299', '118221'): ('Anubis', '23', '13', '7'),
    ('1240288', '118158'): ('Anubis', '23', '13', '9'),
    ('1102175', '117667'): ('Inferno', '5', '5', '13'),
    ('844176', '116863'): ('Mirage', '8', '4', '13'),
    ('841904', '116857'): ('Overpass', '4', '5', '13'),
    ('841469', '116851'): ('Overpass', '4', '14', '16'),
    ('839543', '116836'): ('Ancient', '24', '13', '3'),
    ('787383', '116714'): ('Vertigo', '9', '13', '8'),
    ('792767', '116603'): ('Overpass', '4', '7', '13'),
    ('780417', '116581'): ('Ancient', '24', '13', '1'),
    ('747511', '116540'): ('Inferno', '5', '13', '11'),
    ('640014', '116055'): ('Overpass', '4', '13', '10'),
    ('610310', '115994'): ('Nuke', '2', '3', '13'),
}

# Existing scores stay in place for these map identity repairs.
VERIFIED_MAP_IDENTITIES = {
    ('7311740', '155563'): ('Cache', '1'),
    ('7311740', '155568'): ('Nuke', '2'),
    ('7306265', '154964'): ('Anubis', '23'),
    ('7306265', '154965'): ('Ancient', '24'),
    ('7306273', '154966'): ('Ancient', '24'),
    ('7306273', '154967'): ('Inferno', '5'),
    ('6279564', '125304'): ('Dust2', '6'),
    ('6279564', '125306'): ('Inferno', '5'),
    ('2054268', '121690'): ('Nuke', '2'),
    ('1816341', '120727'): ('Nuke', '2'),
    ('1463733', '118897'): ('Inferno', '5'),
    ('1463733', '118898'): ('Ancient', '24'),
    ('1240289', '118172'): ('Dust2', '6'),
    ('1240289', '118177'): ('Vertigo', '9'),
    ('1240289', '118179'): ('Mirage', '8'),
    ('1123908', '117875'): ('Overpass', '4'),
    ('1123908', '117879'): ('Vertigo', '9'),
    ('1123908', '117881'): ('Ancient', '24'),
    ('1135543', '117823'): ('Nuke', '2'),
}

# Exact original and verified score pairs, ordered as Team 1 and Team 2.
VERIFIED_SCORE_CORRECTIONS = {
    ('1463733', '118897'): ((0, 1), ('11', '13')),
    ('1463733', '118898'): ((0, 1), ('7', '13')),
}


def fill_verified_map_results(games):
    columns = ['map_name', 'map_id', 'score1_game', 'score2_game']
    games = games.copy()
    for (match_id, game_id), values in (VERIFIED_MAPS | VERIFIED_MAP_IDENTITIES).items():
        match = games['match_id'].eq(match_id) & games['game_id'].eq(game_id)
        if match.sum() != 1:
            raise ValueError(f'Expected one map row for {match_id}/{game_id}')
        for column, value in zip(columns, values):
            current = games.loc[match, column].iloc[0]
            if current == '':
                games.loc[match, column] = value
            elif current != value and (column == 'map_name' or float(current) != int(value)):
                raise ValueError(f'Conflicting {column} for {match_id}/{game_id}: {current}')
    scores = ['score1_game', 'score2_game']
    for (match_id, game_id), (original, verified) in VERIFIED_SCORE_CORRECTIONS.items():
        match = games['match_id'].eq(match_id) & games['game_id'].eq(game_id)
        current = tuple(games.loc[match, scores].iloc[0].astype(float))
        if current == original:
            games.loc[match, scores] = list(verified)
        elif current != tuple(map(int, verified)):
            raise ValueError(f'Unexpected map score for {match_id}/{game_id}: {current}')
    return games
