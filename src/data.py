"""Auditable preparation of the supplied Tier 1 history and wanted target cohort.

Raw CSVs are never edited. Current-map outcomes/statistics are kept outside X.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

SOURCE = "kaggle-ektarr"
SIDES = (1, 2)
SLOTS = range(1, 6)
STATS = ("kills", "deaths", "assists", "adr", "kast", "kddiff")
MAP_NAMES = {x.casefold(): x for x in (
    "Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke",
    "Overpass", "Train", "Vertigo")}


def normalize_name(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip().casefold()


def stable_team_id(name) -> str:
    key = normalize_name(name)
    return "team:" + sha256(key.encode()).hexdigest()[:16] if key else ""


def id_strings(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna() & numeric.ge(0) & numeric.mod(1).eq(0)
    return numeric.where(valid).astype("Int64").astype("string")


def bool_values(values: pd.Series) -> pd.Series:
    mapped = values.astype("string").str.casefold().map({"true": True, "false": False})
    if mapped.isna().any():
        raise ValueError("Unrecognized is_total value; row grain must be explicit")
    return mapped.astype(bool)


def completed_mr12_score(a: pd.Series, b: pd.Series) -> pd.Series:
    """Score plausibility under MR12 + six-round OT blocks, not proof of status."""
    hi = pd.concat([a, b], axis=1).max(axis=1)
    lo = pd.concat([a, b], axis=1).min(axis=1)
    integers = a.notna() & b.notna() & a.mod(1).eq(0) & b.mod(1).eq(0)
    regulation = hi.eq(13) & lo.between(0, 11)
    overtime = hi.ge(16) & (hi - 16).mod(3).eq(0) & lo.ge(hi - 4) & lo.le(hi - 2)
    return integers & (regulation | overtime)


def load_inputs(folder: Path) -> dict[str, pd.DataFrame]:
    names = {"raw": "cs2_tier1_games.csv", "wanted": "cs2_wanted_games.csv",
             "players": "cs2_wanted_players.csv", "teams": "cs2_wanted_teams.csv",
             "events": "cs2_wanted_tournaments.csv"}
    return {key: pd.read_csv(folder / name) for key, name in names.items()}


@dataclass
class CleanData:
    maps: pd.DataFrame
    quarantine: pd.DataFrame
    players: pd.DataFrame
    teams: pd.DataFrame
    series: pd.DataFrame
    crosswalk: pd.DataFrame
    targets: pd.DataFrame
    audit: dict


def clean_data(raw: pd.DataFrame, wanted: pd.DataFrame, canonical_ids=None) -> CleanData:
    raw, wanted = raw.copy(), wanted.copy()
    raw["is_total"] = bool_values(raw.is_total)
    wanted["is_total"] = bool_values(wanted.is_total)
    wanted_maps = wanted.loc[~wanted.is_total].copy()
    wanted_keys = set(zip(wanted_maps.match_id, wanted_maps.game_id))
    raw_maps = raw.loc[~raw.is_total].copy()
    if raw_maps.duplicated(["match_id", "game_id"]).any():
        raise ValueError("Duplicate map keys need resolution before building history")
    keys = set(zip(raw_maps.match_id, raw_maps.game_id))
    if not wanted_keys <= keys:
        raise ValueError("Wanted contains maps absent from the verified Tier 1 source")
    shared = [c for c in raw.columns if c not in ("team1", "team2")]
    check = wanted_maps.merge(raw_maps, on=["match_id", "game_id"], suffixes=("_wanted", "_raw"), validate="one_to_one")
    changed = []
    for c in shared:
        if c in ("match_id", "game_id"):
            continue
        a, b = check[c + "_wanted"], check[c + "_raw"]
        if (~(a.eq(b) | (a.isna() & b.isna()))).any():
            changed.append(c)
    if changed:
        raise ValueError(f"Unexpected wanted/source value changes: {changed}")
    times = pd.to_datetime(raw.datetime, utc=True, errors="coerce")
    raw["series_start"] = times
    if raw.groupby("match_id").series_start.nunique(dropna=False).gt(1).any():
        raise ValueError("Inconsistent series timestamps; cannot infer timing from CSV order")
    m = raw_maps.copy()
    m["source_row"] = m.index
    m["series_id"] = id_strings(m.match_id)
    m["game_id_clean"] = id_strings(m.game_id)
    m["map_key"] = SOURCE + ":" + m.series_id + ":" + m.game_id_clean
    m["series_start"] = pd.to_datetime(m.datetime, utc=True, errors="coerce")
    m["map_name_clean"] = m.map_name.map(lambda x: MAP_NAMES.get(normalize_name(x).removeprefix("de_"), pd.NA))
    m["in_wanted"] = [key in wanted_keys for key in zip(m.match_id, m.game_id)]
    m["score_plausible"] = completed_mr12_score(m.score1_game, m.score2_game)
    original_flag = m.get("original_team1_win",m.team1_win)
    m["raw_label_disagrees"] = original_flag.notna() & m.score1_game.notna() & m.score2_game.notna() & original_flag.ne(m.score1_game.gt(m.score2_game).astype(int))
    m["source_y"] = m.score1_game.gt(m.score2_game).where(m.score_plausible).astype("Int64")
    m["rounds"] = m.score1_game + m.score2_game
    m["status_evidence"] = "score_consistent_only_no_external_completion_proof"
    m["venue_kind"] = "unknown"
    m["lineup_evidence"] = "retrospective_csv_no_announcement_time"
    resolver = lambda value: (canonical_ids or {}).get(normalize_name(value),stable_team_id(value))
    for side in SIDES:
        m[f"team{side}_source_name"] = m[f"team{side}"]
        m[f"team{side}_key"] = m[f"team{side}"].map(resolver)
        columns = [f"team{side}_player{k}_id" for k in SLOTS]
        for c in columns:
            m[c] = id_strings(m[c])
        m[f"roster{side}"] = m[columns].apply(lambda row: "|".join(sorted(row.dropna().tolist())), axis=1)
    ids = [f"team{s}_player{k}_id" for s in SIDES for k in SLOTS]
    m["roster_valid"] = m[ids].notna().all(axis=1) & m[ids].nunique(axis=1).eq(10)
    m["flip_teams"] = m.team1_key.gt(m.team2_key)
    m["y"] = pd.Series(np.where(m.flip_teams, 1 - m.source_y, m.source_y),index=m.index,dtype="Int64")
    reasons = pd.DataFrame({
        "missing_identity": m.series_id.isna() | m.game_id_clean.isna(),
        "missing_or_unknown_map": m.map_name_clean.isna(),
        "invalid_or_missing_score": ~m.score_plausible,
        "invalid_start": m.series_start.isna(),
        "missing_or_same_team": m.team1_key.eq("") | m.team2_key.eq("") | m.team1_key.eq(m.team2_key),
        "adjudication_requires_review":m.get("map_result_adjudicated",pd.Series(False,index=m.index)).fillna(False).astype(bool),
    })
    m["quarantine_reason"] = reasons.apply(lambda row: ";".join(row.index[row].tolist()), axis=1)
    target_manifest = m.loc[m.in_wanted, ["map_key", "series_id", "game_id_clean", "series_start", "roster_valid", "quarantine_reason"]].copy()
    target_manifest["target_eligible"] = target_manifest.quarantine_reason.eq("") & target_manifest.roster_valid
    target_manifest["target_reason"] = target_manifest.quarantine_reason
    bad_roster = ~target_manifest.roster_valid
    target_manifest.loc[bad_roster, "target_reason"] = target_manifest.loc[bad_roster, "target_reason"].str.cat(pd.Series("invalid_ten_player_roster", index=target_manifest.index[bad_roster]), sep=";").str.strip(";")
    quarantine = m.loc[m.quarantine_reason.ne("")].copy()
    m = m.loc[m.quarantine_reason.eq("")].sort_values(["series_start", "map_key"]).reset_index(drop=True)
    p = build_player_history(m)
    teams = build_team_history(m)
    series = build_series(raw, m)
    crosswalk = pd.concat([pd.DataFrame({"raw_team_id":raw[f"team{s}_id"], "source_name":raw[f"team{s}"], "team_key":raw[f"team{s}"].map(resolver)}) for s in SIDES]).drop_duplicates()
    crosswalk["identity_status"] = np.where(crosswalk.source_name.map(normalize_name).isin(canonical_ids or {}),"supplied_canonical_id_name_consistent","provisional_name_normalized")
    original_s1=raw_maps.get("original_score1_game",raw_maps.score1_game)
    original_s2=raw_maps.get("original_score2_game",raw_maps.score2_game)
    original_win=raw_maps.get("original_team1_win",raw_maps.team1_win)
    archive_conflicts=original_s1.notna()&original_s2.notna()&original_win.notna()&original_win.ne(original_s1.gt(original_s2).astype(int))
    audit = {"raw_rows":len(raw), "explicit_maps":len(raw_maps), "valid_score_maps":len(m),
             "quarantined_maps":len(quarantine), "wanted_explicit_maps":len(wanted_maps),
             "wanted_eligible_targets":int(target_manifest.target_eligible.sum()),
             "raw_map_label_conflicts":int(archive_conflicts.sum()),
             "wanted_map_label_conflicts":int(m.loc[m.in_wanted,"raw_label_disagrees"].sum()),
             "wanted_value_changes_except_team_names":changed,
             "invalid_player_kd_observations":int((~p.valid_kd).sum()),
             "kast_rounding_suspect_observations":int(p.kast_rounding_suspect.sum()),
             "wanted_source_team_name_changes":int((check.team1_wanted.ne(check.team1_raw)|check.team2_wanted.ne(check.team2_raw)).sum())}
    return CleanData(m, quarantine, p, teams, series, crosswalk, target_manifest, audit)


def build_player_history(maps: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for side in SIDES:
        for slot in SLOTS:
            prefix = f"team{side}_player{slot}"
            q = maps[["map_key", "series_id", "series_start", "map_name_clean", "rounds", "in_wanted", "roster_valid"]].copy()
            q["source_side"], q["slot"] = side, slot
            q["team_key"] = maps[f"team{side}_key"]
            q["team_name"] = maps[f"team{side}_source_name"]
            q["opponent_team_key"] = maps[f"team{3-side}_key"]
            q["roster_key"] = maps[f"roster{side}"]
            q["opponent_roster_key"] = maps[f"roster{3-side}"]
            q["player_id"] = maps[prefix+"_id"]
            q["player_name"] = maps[prefix]
            for stat in STATS:
                q[stat] = pd.to_numeric(maps[prefix+"_"+stat], errors="coerce")
            parts.append(q)
    p = pd.concat(parts, ignore_index=True)
    p["identity_valid"] = p.player_id.notna() & ~p.duplicated(["map_key", "player_id"], keep=False)
    count_scope = p.deaths.isna() | (p.deaths.between(0, p.rounds) & p.deaths.mod(1).eq(0))
    base = p.identity_valid & count_scope
    p["kddiff_conflict"] = p.kddiff.notna() & p.kills.notna() & p.deaths.notna() & p.kddiff.ne(p.kills-p.deaths)
    p["valid_kd"] = base & p.kills.between(0,5*p.rounds) & p.kills.mod(1).eq(0) & p.deaths.notna() & p.deaths.ge(0) & ~p.kddiff_conflict
    p["valid_apr"] = base & p.assists.between(0,5*p.rounds) & p.assists.mod(1).eq(0)
    p["valid_kast"] = base & p.kast.between(0,100)
    p["valid_adr"] = base & p.adr.ge(0) & np.isfinite(p.adr)
    successes = p.rounds*p.kast/100
    p["kast_rounding_suspect"] = p.valid_kast & (successes-successes.round()).abs().gt(.0005*p.rounds+1e-9)
    p["rounds_basis"] = "inferred_full_map_no_participation_rounds"
    return p.sort_values(["series_start","map_key","source_side","slot"]).reset_index(drop=True)


def build_team_history(maps: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for side in SIDES:
        q = maps[["map_key","series_id","series_start","map_name_clean","rounds","in_wanted"]].copy()
        q["team_key"], q["opponent_team_key"] = maps[f"team{side}_key"], maps[f"team{3-side}_key"]
        q["team_name"] = maps[f"team{side}_source_name"]
        q["roster_key"] = maps[f"roster{side}"]
        q["roster_valid"] = maps.roster_valid
        q["win"] = maps.source_y if side==1 else 1-maps.source_y
        parts.append(q)
    return pd.concat(parts,ignore_index=True).sort_values(["series_start","map_key","team_key"]).reset_index(drop=True)


def build_series(raw: pd.DataFrame, maps: pd.DataFrame) -> pd.DataFrame:
    s = raw.loc[raw.is_total].copy()
    fields = ["team1","team2","score1_match","score2_match","bestOf","datetime"]
    conflicts = s.groupby("match_id")[fields].nunique(dropna=False).max(axis=1).gt(1)
    s = s.drop_duplicates("match_id").copy()
    s["summary_conflict"] = s.match_id.map(conflicts)
    s["series_id"] = id_strings(s.match_id)
    s["explicit_valid_maps"] = s.series_id.map(maps.groupby("series_id").size()).fillna(0).astype(int)
    s["declared_games_played"] = s.games_played
    s["map_coverage_gap"] = s.explicit_valid_maps.ne(s.games_played)
    wins_needed = s.bestOf.floordiv(2)+1
    hi = s[["score1_match","score2_match"]].max(axis=1)
    lo = s[["score1_match","score2_match"]].min(axis=1)
    integer_scores = s.score1_match.mod(1).eq(0)&s.score2_match.mod(1).eq(0)
    s["series_score_usable"] = ~s.summary_conflict & integer_scores & hi.eq(wins_needed)&lo.ge(0)&lo.lt(wins_needed)
    wins = maps.groupby("series_id").source_y.sum()
    s["observed_map_wins1"] = s.series_id.map(wins).fillna(0).astype(int)
    s["observed_map_wins2"] = s.explicit_valid_maps-s.observed_map_wins1
    full = s.explicit_valid_maps.eq(s.score1_match+s.score2_match)&s.series_score_usable
    s["complete_map_result_conflict"] = full&(s.observed_map_wins1.ne(s.score1_match)|s.observed_map_wins2.ne(s.score2_match))
    s["series_score_usable"] &= ~s.complete_map_result_conflict
    return s[["series_id","tournament","datetime","team1","team2","bestOf","score1_match","score2_match","declared_games_played","explicit_valid_maps","summary_conflict","series_score_usable","map_coverage_gap","observed_map_wins1","observed_map_wins2","complete_map_result_conflict"]]


def attach_william_labels(players: pd.DataFrame, roles: pd.DataFrame, lineups: pd.DataFrame):
    """Conservative date-range join for retrospective EDA; never feeds Part II X."""
    p = players.loc[players.in_wanted].copy().reset_index(drop=True)
    r = roles.copy().reset_index(names="annotation_row")
    r["player_id"] = id_strings(r.player_id)
    r["annotation_team_key"] = r.team_name.map(normalize_name)
    r["start"] = pd.to_datetime(r.first_match_date, utc=True,errors="coerce")
    r["end_exclusive"] = pd.to_datetime(r.last_match_date,utc=True,errors="coerce")+pd.Timedelta(days=1)
    if r.start.isna().any() or r.end_exclusive.isna().any() or (r.start>=r.end_exclusive).any():
        raise ValueError("Invalid annotation observation-date intervals")
    known = set(r.annotation_team_key)
    aliases = {"eternal fire":"aurora gaming"} if "eternal fire" not in known else {}
    names = p.team_name.map(normalize_name)
    p["annotation_team_key"] = names.replace(aliases)
    p["annotation_alias_only"] = p.annotation_team_key.ne(names)
    p["join_row"] = p.index
    candidates = p[["join_row","player_id","annotation_team_key","series_start"]].merge(r,on=["player_id","annotation_team_key"],how="left",validate="many_to_many")
    candidates = candidates.loc[candidates.series_start.ge(candidates.start)&candidates.series_start.lt(candidates.end_exclusive)]
    counts = candidates.groupby("join_row").size()
    ambiguous_ids = counts.index[counts.gt(1)]
    unique = candidates.loc[~candidates.join_row.isin(ambiguous_ids)].set_index("join_row")
    for col in ("annotation_row","role_1","role_2","nationality","first_match_date","last_match_date"):
        p[col] = p.join_row.map(unique[col])
    p["canonical_player_name"] = p.join_row.map(unique.player_name) if "player_name" in unique else p.player_name
    p["role_join_candidates"] = p.join_row.map(counts).fillna(0).astype(int)
    p["role_label_status"] = np.select([p.role_join_candidates.eq(1),p.role_join_candidates.gt(1)], ["retrospective_team_period_scouting_estimate","ambiguous_date_range"],default="unmatched")
    p["role_primary_5"] = "unknown"
    p.loc[p.role_1.isin(["IGL","AWPer"]),"role_primary_5"] = p.role_1
    duties = p.role_1.eq("Rifleman")&p.role_2.isin(["Entry Fragger","Support","Lurker"])
    p.loc[duties,"role_primary_5"] = p.loc[duties,"role_2"]
    p["role_usable_for_pregame"] = False
    l = lineups.loc[lineups.row_type.eq("lineup")].copy()
    l["annotation_team_key"] = l.team_name.map(normalize_name)
    def roster_key(value):
        try:
            ids = [str(int(x.strip())) for x in str(value).split("|")]
            return "|".join(sorted(ids)) if len(set(ids))==5 else ""
        except (TypeError,ValueError):
            return ""
    l["roster_key"] = l.player_ids.map(roster_key)
    if l.roster_key.eq("").any() or l.duplicated(["annotation_team_key","roster_key"]).any():
        raise ValueError("Invalid or duplicate lineup annotation keys")
    lineup_matches = p[["map_key","series_id","series_start","source_side","team_key","annotation_team_key","roster_key"]].drop_duplicates()
    lineup_matches = lineup_matches.merge(l[["annotation_team_key","roster_key","native_language_comms","region"]],on=["annotation_team_key","roster_key"],how="left",validate="many_to_one")
    lineup_matches["language_status"] = "country_roster_proxy_not_verified_comms_or_native_share"
    phase_count_mismatches=None
    if "matches_played" in r:
        actual=p.loc[p.role_join_candidates.eq(1)].groupby("annotation_row").series_id.nunique()
        expected=r.set_index("annotation_row").matches_played
        phase_count_mismatches=int(actual.reindex(expected.index,fill_value=0).ne(expected).sum())
    lineup_count_mismatches=None
    if "matches_played" in l:
        actual=lineup_matches.groupby(["annotation_team_key","roster_key"]).series_id.nunique()
        expected=l.set_index(["annotation_team_key","roster_key"]).matches_played
        lineup_count_mismatches=int(actual.reindex(expected.index,fill_value=0).ne(expected).sum())
    audit = {"role_phase_rows":len(r),"unique_labeled_players":int(r.player_id.nunique()),
             "wanted_player_map_rows":len(p),"role_join_matched":int(p.role_join_candidates.eq(1).sum()),
             "role_join_ambiguous":int(p.role_join_candidates.gt(1).sum()),"role_join_unmatched":int(p.role_join_candidates.eq(0).sum()),
             "five_role_unknown":int(p.role_primary_5.eq("unknown").sum()),
             "lineup_proxy_unmatched":int(lineup_matches.native_language_comms.isna().sum()),
             "lineup_rows":len(l),"team_total_rows":int(lineups.row_type.eq("total").sum()),
             "dob_column_present":False,"language_verified_for_model":0}
    audit["role_phase_count_mismatches"]=phase_count_mismatches
    audit["lineup_count_mismatches"]=lineup_count_mismatches
    ambiguous = candidates.loc[candidates.join_row.isin(ambiguous_ids)].copy()
    return p.drop(columns="join_row"), lineup_matches, ambiguous, audit


def audit_selection(raw: pd.DataFrame, wanted: pd.DataFrame, event_list: pd.DataFrame):
    before = raw.loc[raw.tournament.isin(event_list.tournament)].copy()
    before[["team1","team2"]] = before[["team1","team2"]].replace({"Eternal Fire":"Aurora Gaming","BETBOOM TEAM":"BetBoom Team"})
    mt = before[["match_id","team1","team2"]].drop_duplicates()
    counts = mt.melt(id_vars="match_id",value_name="team").drop_duplicates(["match_id","team"]).team.value_counts()
    small, large = counts.index[counts.le(15)], counts.index[counts.ge(100)]
    protected = pd.concat([mt.loc[mt.team1.isin(large),"team2"],mt.loc[mt.team2.isin(large),"team1"]])
    excluded_teams = small.difference(protected)
    predicted_removed = mt.loc[mt[["team1","team2"]].isin(excluded_teams).any(axis=1),"match_id"]
    observed_ids = set(wanted.match_id)
    if set(before.loc[~before.match_id.isin(predicted_removed),"match_id"]) != observed_ids:
        raise ValueError("Wanted no longer matches the documented selection rule")
    before["retained"] = before.match_id.isin(observed_ids)
    summaries = before.drop_duplicates("match_id").copy()
    by_event = summaries.groupby("tournament").retained.agg(series_before="size",series_after="sum",retention="mean").reset_index()
    by_year = before.loc[~bool_values(before.is_total)].assign(year=lambda x:x.datetime.str[:4]).groupby("year").retained.agg(maps_before="size",maps_after="sum",retention="mean").reset_index()
    removed = summaries.loc[~summaries.retained,["match_id","tournament","datetime","team1","team2","bestOf"]].copy()
    removed["explicit_map_rows"] = removed.match_id.map(before.loc[~bool_values(before.is_total)].groupby("match_id").size()).fillna(0).astype(int)
    # Diagnostic only: names suggest exhibition records; external verification remains necessary.
    removed["exhibition_candidate_unverified"] = removed.team1.str.contains(r"Team (?:Germany|Buster|VACO|USA)",regex=True)&removed.team2.str.contains(r"Team (?:Poland|StRoGo|GOAT)|Stream Team",regex=True)
    maps_before = int((~bool_values(before.is_total)).sum())
    maps_after = int((~bool_values(wanted.is_total)).sum())
    recent = raw.loc[raw.datetime.ge("2025-01-01")]
    original_recent_maps = int((~bool_values(recent.is_total)).sum())
    audit = {"event_list_size":len(event_list),"series_before_team_filter":len(summaries),"series_after_team_filter":len(observed_ids),
             "series_removed":len(removed),"series_removed_fraction":len(removed)/len(summaries),
             "maps_before_team_filter":maps_before,"maps_after_team_filter":maps_after,"maps_removed":maps_before-maps_after,
             "maps_removed_fraction":(maps_before-maps_after)/maps_before,"teams_before":len(counts),"teams_excluded":len(excluded_teams),
             "small_teams_total":len(small),"small_teams_protected":len(set(small)&set(protected)),
             "excluded_team_appearances":{str(k):int(v) for k,v in counts.loc[excluded_teams].items()},
             "tier1_2025plus_maps":original_recent_maps,"event_selection_maps_removed":original_recent_maps-maps_before,
             "event_selection_removed_fraction":1-maps_before/original_recent_maps,
             "exhibition_candidate_series_unverified":int(removed.exhibition_candidate_unverified.sum()),
             "selection_uses_future_participation":True,"rule_reproduced_exactly":True}
    return audit,by_event,by_year,removed
