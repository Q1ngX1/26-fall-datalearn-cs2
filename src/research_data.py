"""Validated, analysis-specific joins over the committed research tables.

The frozen prediction release is left intact. New event metadata and the
plan's role codebook are derived here with explicit evidence fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

SOURCE_RELEASE = "4194a27b74a53309275aee6dd0ca6b5251b037c5"
DEVELOPMENT_END = "2026-07-01"
PLAN_ROLES = ["Entry", "Rifler", "IGL", "Support", "Lurker"]


def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for path in [start, *start.parents]:
        if (path / "data/prepared/feature_snapshots.csv").is_file():
            return path
    raise FileNotFoundError("Open the notebook inside a checkout containing data/prepared/.")


def role_codebook(frame):
    """Separate weapon labels from the five operational duty profiles.

    Generic Rifleman is the plan's Rifler category. AWPer establishes weapon
    use, not one of the five duty profiles. Raw annotations remain unchanged.
    All derived labels remain retrospective team-period estimates.
    """
    p = frame.copy()
    p["role_primary_plan"] = "unknown"
    valid = p.role_join_candidates.eq(1)
    p.loc[valid & p.role_1.eq("IGL"), "role_primary_plan"] = "IGL"
    rifle = valid & p.role_1.eq("Rifleman")
    p.loc[rifle, "role_primary_plan"] = "Rifler"
    duties = p.role_2.map({"Entry Fragger": "Entry", "Support": "Support", "Lurker": "Lurker"})
    p.loc[rifle & duties.notna(), "role_primary_plan"] = duties.loc[rifle & duties.notna()]
    p["weapon_role"] = np.select([valid & p.role_1.eq("AWPer"), rifle],
                                  ["AWP", "rifle"], default="unknown")
    p["role_verified_per_map"] = False
    return p


def classify_scores(frame):
    m = frame.copy()
    high = m[["score1_game", "score2_game"]].max(axis=1)
    low = m[["score1_game", "score2_game"]].min(axis=1)
    regulation = high.eq(13) & low.between(0, 11)
    overtime = high.ge(16) & (high - 13).mod(3).eq(0) & (high - low).between(2, 4)
    m["score_rule_valid"] = regulation | overtime
    m["round_margin"] = (high - low).where(m.score_rule_valid)
    m["rounds"] = (high + low).where(m.score_rule_valid)
    m["overtime"] = overtime.astype(float).where(m.score_rule_valid)
    m["ot_blocks"] = ((high - 13) / 3).where(overtime)
    m["ot_rounds"] = (m["rounds"] - 24).where(overtime)
    m["regulation_only_margin"] = m.round_margin.where(regulation)
    m["regulation_rounds"] = m["rounds"].where(regulation)
    return m


@dataclass
class ResearchData:
    root: Path
    maps: pd.DataFrame
    series: pd.DataFrame
    players: pd.DataFrame
    features: pd.DataFrame
    all_maps: pd.DataFrame
    stages: pd.DataFrame
    input_hashes: dict
    cutoff: pd.Timestamp


def load_research_data(root=None, development_end=DEVELOPMENT_END):
    root = project_root(root)
    paths = {
        "aligned_maps": "src/align_match/output/tier1_games_aligned.csv",
        "cleaned_maps": "src/preprocess/output/tier1_games_cleaned.csv",
        "cleaned_series": "src/preprocess/output/tier1_series_cleaned.csv",
        "prepared_maps": "data/prepared/eda_maps.csv",
        "prepared_series": "data/prepared/eda_series.csv",
        "prepared_players": "data/prepared/eda_player_map.csv.gz",
        "features": "data/prepared/feature_snapshots.csv",
        "stages": "Ellie/event_stage_metadata.csv",
        "stage_mapping": "Ellie/match_stage_mapping.csv",
    }
    absent = [path for path in paths.values() if not (root / path).is_file()]
    if absent:
        raise FileNotFoundError("Required committed tables are missing: " + ", ".join(absent))
    tables = {key: pd.read_csv(root / path,
                 dtype={"match_id": "string", "game_id": "string", "series_id": "string", "player_id": "string"})
              for key, path in paths.items()}
    g, m, s0, p, f = [tables[k] for k in ["aligned_maps", "prepared_maps", "prepared_series", "prepared_players", "features"]]
    assert not g.duplicated(["match_id", "game_id"]).any(), "Duplicate aligned map keys"
    assert m.map_key.is_unique and f.map_key.is_unique
    assert not p.duplicated(["map_key", "player_id"]).any()
    g["map_key"] = "kaggle-ektarr:" + g.match_id + ":" + g.game_id
    assert set(g.map_key) == set(m.map_key) == set(f.map_key), "Prepared release needs rebuilding for new map membership"
    check = m.merge(g[["map_key", "map_name", "score1_game", "score2_game", "team1_map_win"]],
                    on="map_key", validate="one_to_one", suffixes=("", "_latest"))
    assert check.map_name_clean.eq(check.map_name).all(), "Map-name release mismatch"
    for col in ["score1_game", "score2_game"]:
        assert check[col].eq(check[col + "_latest"]).all(), "Score release mismatch"
    assert check.source_y.eq(check.team1_map_win).all(), "Source-direction labels disagree"
    fc = f.merge(g[["map_key", "team1_map_win"]], on="map_key", validate="one_to_one")
    assert np.array_equal(fc.y, np.where(fc.flip_from_source, 1 - fc.team1_map_win, fc.team1_map_win))
    assert p.groupby("map_key").size().eq(10).all()
    assert p.role_join_candidates.eq(1).all(), "Role join must not expand rows or choose ambiguous annotations"

    stages = tables["stages"]
    mapping = tables["stage_mapping"].rename(columns={"match_id": "series_id"})
    assert stages.stage_id.is_unique and mapping.series_id.is_unique
    assert set(mapping.series_id) == set(g.match_id)
    stage = mapping[["series_id", "stage_id", "assignment_basis"]].merge(stages,
                    on="stage_id", how="left", validate="many_to_one")
    assert stage.stage_name.notna().all()
    event_pool = stages[["tournament", "map_pool_id", "maps_available", "map_pool_evidence"]].drop_duplicates()
    # Different evidence labels across stages must not make a one-to-many event join.
    pool_sets = stages.groupby("tournament").agg(n_pools=("map_pool_id", "nunique"),
                                                 n_sets=("maps_available", "nunique"))
    assert pool_sets.eq(1).all().all(), "Stage-varying map pools require a stage-specific analysis"
    event_pool = event_pool.drop_duplicates("tournament")
    pool_cols = ["map_pool_id", "maps_available", "map_pool_evidence"]
    stage_cols = ["series_id", "stage_id", "stage_name", "venue_type", "review_status", "stage_date_evidence", "assignment_basis"]
    m = m.drop(columns=["stage", "venue_kind", "actual_map_pool_era"], errors="ignore")
    m = m.merge(stage[stage_cols], on="series_id", how="left", validate="many_to_one")
    m = m.merge(event_pool, on="tournament", how="left", validate="many_to_one")
    assert m.map_pool_id.notna().all()
    m["series_start"] = pd.to_datetime(m.series_start, utc=True)
    m = classify_scores(m)
    assert m.score_rule_valid.all(), "Nonstandard score pattern requires explicit review"
    assert not g.map_result_adjudicated.any(), "Adjudicated outcomes need separate EDA handling"
    m["calendar_half"] = m.series_start.dt.year.astype(str) + "-H" + ((m.series_start.dt.month - 1) // 6 + 1).astype(str)
    m["stage_band"] = np.select([m.stage_name.eq("Playoffs"),
                    m.stage_name.isin(["Group stage", "Stage 1", "Stage 2", "Stage 3"])],
                    ["Playoffs", "Pre-playoff"], default="Other/unspecified")

    s = tables["cleaned_series"].loc[lambda x: x.match_id.isin(s0.series_id)].copy()
    assert len(s) == len(s0), "Selected series are missing from the current verified table"
    s = s.rename(columns={"match_id": "series_id"})
    s["series_start"] = pd.to_datetime(s.datetime, utc=True)
    s = s.merge(event_pool, on="tournament", how="left", validate="many_to_one")
    s = s.merge(stage[stage_cols], on="series_id", how="left", validate="one_to_one")
    s["selected_maps"] = s.series_id.map(m.groupby("series_id").size()).fillna(0).astype(int)
    s["map_coverage_complete"] = s.selected_maps.eq(s.games_played)
    high = s[["score1_match", "score2_match"]].max(axis=1)
    low = s[["score1_match", "score2_match"]].min(axis=1)
    conflict_free = s.bestof_result_conflict.astype(str).str.lower().eq("false")
    s["bo3_eligible"] = s.bestOf.eq(3) & conflict_free & high.eq(2) & low.isin([0, 1])
    s["full_length"] = low.eq(1).astype(int).where(s.bo3_eligible)
    s["calendar_half"] = s.series_start.dt.year.astype(str) + "-H" + ((s.series_start.dt.month - 1) // 6 + 1).astype(str)
    s["venue_type"] = s.venue_type.fillna("unknown")
    s["stage_name"] = s.stage_name.fillna("unknown")

    p = role_codebook(p)
    p["series_start"] = pd.to_datetime(p.series_start, utc=True)
    p = p.drop(columns=["stage", "venue_kind", "actual_map_pool_era", "tournament", "event_id"], errors="ignore")
    cols = ["map_key", "tournament", "event_id", "map_pool_id", "stage_name", "stage_band", "stage_date_evidence", "review_status", "venue_type"]
    p = p.merge(m[cols], on="map_key", how="left", validate="many_to_one")
    assert len(p) == 10 * len(m)
    p["metric_kd"] = p.kills.div(p.deaths.where(p.deaths.gt(0))).where(p.valid_kd)
    p["metric_kda"] = (p.kills + p.assists).div(p.deaths.where(p.deaths.gt(0))).where(p.valid_kd & p.valid_apr)
    p["metric_kpr"] = p.kpr
    p["metric_apr"] = p.apr
    p["metric_kast"] = (p.kast / 100).where(p.valid_kast)
    p["metric_adr"] = p.adr.where(p.valid_adr)
    f["series_start"] = pd.to_datetime(f.series_start, utc=True)
    full = tables["cleaned_maps"]
    full["series_start"] = pd.to_datetime(full.datetime, utc=True)
    full["map_key"] = "kaggle-ektarr:" + full.match_id + ":" + full.game_id
    full = classify_scores(full)
    full["in_wanted"] = full.map_key.isin(g.map_key)
    cutoff = pd.Timestamp(development_end, tz="UTC")
    hashes = {path: sha256((root / path).read_bytes()).hexdigest() for path in paths.values()}
    return ResearchData(root, m.loc[m.series_start < cutoff].copy(),
          s.loc[s.series_start < cutoff].copy(), p.loc[p.series_start < cutoff].copy(),
          f.loc[f.series_start < cutoff].copy(), full.loc[full.series_start < cutoff].copy(),
          stages, hashes, cutoff)


def readiness_report(data):
    m, s, p = data.maps, data.series, data.players
    checks = {
        "map_keys_and_repaired_scores_match_frozen_features": True,
        "canonical_map_targets_match_current_scores": True,
        "one_player_row_per_map_identity": not p.duplicated(["map_key", "player_id"]).any(),
        "all_maps_have_ten_player_slots": p.groupby("map_key").size().eq(10).all(),
        "all_target_scores_follow_MR12_MR3": m.score_rule_valid.all(),
        "one_stage_mapping_per_map_observed_series": m.stage_id.notna().all(),
        "historical_roles_remain_outside_predictor_matrix": not p.role_usable_for_pregame.any(),
    }
    roles = p.role_primary_plan.value_counts().to_dict()
    coverage = {
        "development_maps": len(m), "development_series_with_maps": m.series_id.nunique(),
        "development_selected_series_including_summaries": len(s), "player_maps": len(p),
        "distinct_players": p.player_id.nunique(), "events": m.tournament.nunique(),
        "player_maps_all_four_metrics_valid": int(p[["valid_kd", "valid_apr", "valid_kast", "valid_adr"]].all(axis=1).sum()),
        "zero_death_ratios_undefined": int(p.deaths.eq(0).sum()),
        "plan_primary_role_counts": roles,
        "role_map_verified": int(p.role_verified_per_map.sum()),
        "maps_stage_dates_source_checked": int(m.stage_date_evidence.eq("source_checked").sum()),
        "maps_stage_dates_inferred": int(m.stage_date_evidence.eq("date_gap_inferred").sum()),
        "stage_records_all_periods": len(data.stages),
        "stage_records_provisional": int(data.stages.review_status.ne("verified").sum()),
    }
    questions = [
        ("E1", "BO3 sweep / full length", "ready_with_status_proxy", "Final score and format; no independently verified default/forfeit status."),
        ("E2", "Map round margins", "ready_for_exploration", "Recorded-pool comparisons; all-available patch versions remain unknown."),
        ("E3", "Overtime rate and length", "partial", "OT blocks and rounds are available; elapsed minutes and phase timestamps are absent."),
        ("E4", "Map occurrence / picks", "partial", "Occurrence and complete-series exposure are available; active picks require veto records."),
        ("E5", "Five-role performance", "provisional_labels", "Plan roles are derived without treating AWPer as a duty profile. Labels remain retrospective team-period estimates."),
        ("E6", "Player profiles / radar", "ready_with_participation_assumption", "Fixed-window counts and CIs; per-player participation rounds are inferred from full-map rounds."),
        ("E7", "Stage performance", "partial", "Broad stage comparisons and within-player/event pairs; Swiss formats and QF/SF/final rounds are not verified."),
        ("E8", "Role diversity and KDA", "provisional_labels", "Observed duty-label entropy can be described; actual per-map role changes are unverified."),
        ("E9", "Same-role opposing performance", "provisional_labels", "Same-map comparisons use period labels; no direct duel records or stable-skill conclusions."),
    ]
    return {"source_release_commit": SOURCE_RELEASE, "development_end_exclusive": str(data.cutoff),
            "status": "core_tables_passed_metadata_partially_ready", "checks": {k: bool(v) for k, v in checks.items()},
            "coverage": {k: int(v) if isinstance(v, np.integer) else v for k, v in coverage.items()},
            "input_sha256": data.input_hashes,
            "scope_notes": ["wanted is a retrospective appearance-selected cohort, not all Tier 1 competition",
                 "source timezone and real result publication times remain unverified",
                 "played map and recorded lineup are assumed available at prediction time",
                 "no reserved-test outcomes are summarized in this release"],
            "questions": [dict(zip(["question", "topic", "readiness", "limitation"], row)) for row in questions]}


def save_json(path, value):
    def convert(x):
        if isinstance(x, (np.integer, np.floating)): return x.item()
        if isinstance(x, (pd.Timestamp, Path)): return str(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.bool_): return bool(x)
        raise TypeError(type(x).__name__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
