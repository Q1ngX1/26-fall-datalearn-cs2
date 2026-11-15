"""Validate the latest aligned source and overlay documented repairs in memory.

The original archive is immutable. Only the explicitly aligned map/series rows
are overlaid; player performance is never copied from a series or imputed.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .data import STATS, bool_values, completed_mr12_score, normalize_name

ALIGNED_FILES = {
    "maps": "tier1_games_aligned.csv",
    "series": "tier1_series_aligned.csv",
    "players": "cs2_players_aligned.csv",
    "teams": "cs2_teams_aligned.csv",
    "events": "cs2_tournaments_aligned.csv",
}


def canonical_registry(maps, series):
    rows = pd.concat([
        frame[[f"team{s}", f"team{s}_canonical_id"]].set_axis(["source_name", "provided_canonical_id"], axis=1)
        for frame in (maps, series) for s in (1, 2)
    ], ignore_index=True).drop_duplicates()
    if rows.isna().any().any():
        raise ValueError("Missing aligned team name/canonical ID")
    rows["normalized_name"] = rows.source_name.map(normalize_name)
    if rows.groupby("normalized_name").provided_canonical_id.nunique().gt(1).any():
        raise ValueError("One normalized team name has conflicting canonical IDs")
    if rows.groupby("provided_canonical_id").normalized_name.nunique().gt(1).any():
        raise ValueError("Canonical ID merges different organization names; needs explicit review")
    rows["identity_status"] = "supplied_canonical_id_name_consistent_external_org_evidence_unverified"
    mapping = rows.drop_duplicates("normalized_name").set_index("normalized_name").provided_canonical_id.to_dict()
    return mapping, rows


def load_aligned_source(folder: Path, archive: dict):
    tables = {key: pd.read_csv(folder/name) for key, name in ALIGNED_FILES.items()}
    maps, series = tables["maps"], tables["series"]
    for field in ("map_result_adjudicated","bestof_result_conflict"):
        maps[field] = bool_values(maps[field])
    series["bestof_result_conflict"] = bool_values(series.bestof_result_conflict)
    raw, legacy = archive["raw"].copy(), archive["wanted"].copy()
    raw["is_total"] = bool_values(raw.is_total)
    legacy["is_total"] = bool_values(legacy.is_total)
    if maps.duplicated(["match_id", "game_id"]).any() or series.match_id.duplicated().any():
        raise ValueError("Duplicate aligned map/series keys")
    if set(maps.match_id) != set(series.match_id):
        raise ValueError("Aligned map and series populations differ")
    expected_appearances=10*len(series)
    if tables["players"].matches_played.sum()!=expected_appearances:
        raise ValueError("Aligned role-phase appearance totals do not reconcile")
    for row_type in ("total","lineup"):
        if tables["teams"].loc[tables["teams"].row_type.eq(row_type),"matches_played"].sum()!=2*len(series):
            raise ValueError("Aligned team/lineup appearance totals do not reconcile")
    if tables["events"].tournament.duplicated().any() or set(tables["events"].tournament)!=set(maps.tournament):
        raise ValueError("Aligned tournament population does not reconcile")
    common = ["tournament", "datetime", "score1_match", "score2_match", "bestOf", "games_played",
              "team1_canonical_id", "team2_canonical_id"]
    comparison = maps.merge(series[["match_id"]+common], on="match_id", suffixes=("_map", "_series"), validate="many_to_one")
    for field in common:
        a, b = comparison[field+"_map"], comparison[field+"_series"]
        if not (a.eq(b) | (a.isna() & b.isna())).all():
            raise ValueError(f"Aligned map/series context conflict: {field}")
    identity_map, registry = canonical_registry(maps, series)
    score_ok = completed_mr12_score(maps.score1_game, maps.score2_game)
    if not score_ok.all():
        raise ValueError("Aligned map scores are missing or inconsistent with declared MR12/OT rules")
    if not maps.map_round_count.eq(maps.score1_game+maps.score2_game).all():
        raise ValueError("Aligned round count does not equal map score total")
    if not maps.team1_map_win.eq(maps.score1_game.gt(maps.score2_game).astype(int)).all():
        raise ValueError("Aligned map-win flag disagrees with map scores")
    all_slots = [f"team{s}_player{k}_id" for s in (1, 2) for k in range(1, 6)]
    if not maps[all_slots].notna().all(axis=1).all() or not maps[all_slots].nunique(axis=1).eq(10).all():
        raise ValueError("Aligned target roster is not ten distinct known players")
    raw_maps = raw.loc[~raw.is_total].set_index(["match_id", "game_id"])
    aligned_index = pd.MultiIndex.from_frame(maps[["match_id", "game_id"]])
    if not aligned_index.isin(raw_maps.index).all():
        raise ValueError("Aligned target map absent from archive; supply the updated Tier 1 archive")
    original = raw_maps.loc[aligned_index].reset_index()
    # Prevent median-filled or series-level player statistics from entering history.
    protected = ["tournament", "datetime"] + all_slots + [f"team{s}_player{k}_{metric}" for s in (1, 2) for k in range(1, 6) for metric in STATS]
    for field in protected:
        a, b = original[field].reset_index(drop=True), maps[field].reset_index(drop=True)
        if not (a.eq(b) | (a.isna() & b.isna())).all():
            raise ValueError(f"Unreviewed aligned alteration of identity/timing/performance: {field}")

    for field in ("score1_game", "score2_game", "team1_win", "map_name", "bestOf"):
        raw["original_"+field] = raw[field]
    raw["alignment_source"] = "archive"
    for column in ("map_result_adjudicated", "bestof_result_conflict"):
        raw[column] = False
    ledger = []
    map_lookup = {key: i for i, key in zip(raw.index[~raw.is_total], zip(raw.loc[~raw.is_total,"match_id"],raw.loc[~raw.is_total,"game_id"]))}
    map_fields = ["map_id", "map_name", "score1_game", "score2_game", "score1_match", "score2_match",
                  "bestOf", "team1", "team2", "team1_win", "games_played"]
    # Display names/nationalities are joined from player profiles, not rewritten
    # into every historical row or interpreted as performance corrections.
    for record in maps.to_dict("records"):
        row = map_lookup[(record["match_id"], record["game_id"])]
        for field in map_fields:
            old, new = raw.at[row, field], record[field]
            if not ((pd.isna(old) and pd.isna(new)) or (pd.notna(old) and pd.notna(new) and old==new)):
                ledger.append({"table":"map", "match_id":record["match_id"], "game_id":record["game_id"],
                               "field":field, "old_value":old, "new_value":new,
                               "source_table":str(folder.name)+"/"+ALIGNED_FILES["maps"],
                               "evidence_status":"upstream_supplied_repair_external_publication_time_unverified"})
            raw.at[row, field] = new
        raw.at[row, "alignment_source"] = "aligned_map"
        for field in ("map_result_adjudicated", "bestof_result_conflict"):
            raw.at[row, field] = bool(record[field])
    series_lookup = series.set_index("match_id")
    series_fields = ["tournament", "datetime", "team1", "team2", "score1_match", "score2_match", "bestOf", "team1_win", "games_played"]
    for row in raw.index[raw.is_total & raw.match_id.isin(series_lookup.index)]:
        item = series_lookup.loc[raw.at[row,"match_id"]]
        for field in series_fields:
            old, new = raw.at[row,field],item[field]
            if not ((pd.isna(old) and pd.isna(new)) or (pd.notna(old) and pd.notna(new) and old==new)):
                ledger.append({"table":"series", "match_id":raw.at[row,"match_id"], "game_id":pd.NA,
                               "field":field, "old_value":old, "new_value":new,
                               "source_table":str(folder.name)+"/"+ALIGNED_FILES["series"],
                               "evidence_status":"upstream_supplied_repair_external_publication_time_unverified"})
            raw.at[row,field] = new
        raw.at[row,"alignment_source"] = "aligned_series"
        raw.at[row,"bestof_result_conflict"] = bool(item.bestof_result_conflict)
    target_keys = set(zip(maps.match_id, maps.game_id))
    wanted = raw.loc[(raw.is_total & raw.match_id.isin(series.match_id)) |
                     (~raw.is_total & pd.Series([key in target_keys for key in zip(raw.match_id, raw.game_id)],index=raw.index))].copy()
    old_keys = set(zip(legacy.loc[~legacy.is_total,"match_id"],legacy.loc[~legacy.is_total,"game_id"]))
    profiles = tables["players"][["player_id","player_name","nationality"]].drop_duplicates()
    if profiles.player_id.duplicated().any():
        raise ValueError("Conflicting aligned player identity profiles")
    profiles = profiles.set_index("player_id")
    for s in (1,2):
        for k in range(1,6):
            prefix=f"team{s}_player{k}"
            if not maps[prefix+"_id"].map(profiles.player_name).eq(maps[prefix]).all():
                raise ValueError("Aligned player name/profile mismatch")
            if not maps[prefix+"_id"].map(profiles.nationality).eq(maps[prefix+"_nationality"]).all():
                raise ValueError("Aligned nationality/profile mismatch")
    ledger = pd.DataFrame(ledger)
    meta = {"aligned_maps":len(maps), "aligned_series":len(series), "aligned_players":int(tables["players"].player_id.nunique()),
            "new_target_keys":len(target_keys-old_keys), "removed_target_keys":len(old_keys-target_keys),
            "filled_map_names":int((original.map_name.isna() & maps.map_name.notna()).sum()),
            "filled_map_scores":int((original[["score1_game","score2_game"]].isna().any(axis=1)&maps[["score1_game","score2_game"]].notna().all(axis=1)).sum()),
            "series_without_aligned_maps":len(set(legacy.match_id)-set(series.match_id)),
            "provided_canonical_teams":len(set(identity_map.values())), "player_performance_unchanged":True,
            "adjudicated_maps":int(bool_values(maps.map_result_adjudicated).sum()),
            "ledger_cells":len(ledger), "source_version":str(folder.name)}
    inputs = {**archive,"raw":raw,"wanted":wanted,"legacy_wanted":legacy,"raw_original":archive["raw"],**{key:tables[key] for key in ("players","teams","events")}}
    return inputs, identity_map, registry, ledger, meta
