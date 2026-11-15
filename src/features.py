"""Series-frozen, strictly past-only feature snapshots; no model fitting."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .data import CleanData

CORE_FEATURES = [f"team{s}_{metric}" for s in (1,2) for metric in ("kd","apr","kast","adr")]
EXTRA_FEATURES = ["roster_days_diff","form_diff","map_wr_diff","map_exp_diff",
                  "observed_start_gap_diff","delayed_map_load_diff","age_diff","native_language_diff"]
QUALITY_FEATURES = ["history_log_rounds_diff","low_history_fraction_diff","cold_start_fraction_diff",
                    "age_missing_fraction_diff","language_missing_diff","rest_missing_diff",
                    "archive_left_censored_any","language_unknown_any"]
ALL_FEATURES = CORE_FEATURES + EXTRA_FEATURES + QUALITY_FEATURES
FEATURE_BLOCKS = {
    "A_core":CORE_FEATURES+QUALITY_FEATURES,
    "B_roster_form":CORE_FEATURES+EXTRA_FEATURES[:2]+QUALITY_FEATURES,
    "C_map":CORE_FEATURES+EXTRA_FEATURES[:4]+QUALITY_FEATURES,
    "D_available":ALL_FEATURES,
}
METRICS = ("kd","apr","kast","adr")


def swap_raw_features(frame):
    """Swap raw teams before the SAME fitted transform; retain shared context."""
    result=frame.copy()
    for metric in METRICS:
        result[f"team1_{metric}"]=frame[f"team2_{metric}"]
        result[f"team2_{metric}"]=frame[f"team1_{metric}"]
    for column in EXTRA_FEATURES+QUALITY_FEATURES:
        if column.endswith("_diff"):
            result[column]=-frame[column]
    return result


@dataclass(frozen=True)
class FeatureConfig:
    player_days: int = 90
    half_life_days: float | None = None
    availability_delay_hours: int = 24
    pseudo_rounds: float = 100.0
    prior_days: int = 365


@dataclass
class FeatureResult:
    snapshots: pd.DataFrame
    player_snapshots: pd.DataFrame
    lineage: pd.DataFrame
    history_sets: dict


def history_before(frame, cutoff, days, delay_hours, series_id):
    """Strict available-at < cutoff; same series excluded independently of delay."""
    lower = cutoff-pd.Timedelta(days=days)
    return frame.loc[frame.series_start.ge(lower)
                     & (frame.series_start+pd.Timedelta(hours=delay_hours)).lt(cutoff)
                     & frame.series_id.ne(series_id)]


def pooled_prior(history: pd.DataFrame) -> dict:
    prior = {}
    for metric in METRICS:
        h = history.loc[history["valid_"+metric]]
        rounds_ = h.rounds.sum()
        if not rounds_>0:
            prior[metric] = np.nan
        elif metric=="kd":
            prior["kpr"] = h.kills.sum()/rounds_
            prior["dpr"] = h.deaths.sum()/rounds_
            prior[metric] = prior["kpr"]/prior["dpr"] if prior["dpr"]>0 else np.nan
        else:
            numerator = h.assists.sum() if metric=="apr" else (h.rounds*h[metric]*(.01 if metric=="kast" else 1)).sum()
            prior[metric] = numerator/rounds_
    return prior


def player_estimate(history, prior, cutoff, config):
    result = {"observed_history_maps":len(history),
              "last_observed_start":history.series_start.max() if len(history) else pd.NaT}
    for metric in METRICS:
        h = history.loc[history["valid_"+metric]]
        age = (cutoff-h.series_start).dt.total_seconds()/86400
        weight = np.ones(len(h)) if config.half_life_days is None else np.exp2(-age.to_numpy()/config.half_life_days)
        rounds_ = float(np.dot(weight,h.rounds.to_numpy()))
        result[metric+"_valid_maps"] = len(h)
        result[metric+"_invalid_observed_maps"] = len(history)-len(h)
        result[metric+"_history_status"] = ("valid_observations" if len(h) else
                                               "recorded_but_metric_missing_or_invalid" if len(history) else
                                               "no_observed_tier1_maps_in_available_archive")
        result[metric+"_valid_rounds"] = rounds_
        result[metric+"_last_start"] = h.series_start.max() if len(h) else pd.NaT
        r0 = config.pseudo_rounds
        if metric=="kd":
            k, d = float(np.dot(weight,h.kills)), float(np.dot(weight,h.deaths))
            result["kd_raw"] = k/d if d>0 else np.nan
            result["kd_deaths"] = d
            den = d+r0*prior.get("dpr",np.nan)
            result[metric] = (k+r0*prior.get("kpr",np.nan))/den if den>0 else np.nan
        else:
            vector = h.assists if metric=="apr" else h.rounds*h[metric]*(.01 if metric=="kast" else 1)
            numerator = float(np.dot(weight,vector))
            result[metric+"_raw"] = numerator/rounds_ if rounds_>0 else np.nan
            result[metric] = (numerator+r0*prior[metric])/(rounds_+r0)
    return result


def _verified_language(communications, team_key, roster_key, cutoff):
    if communications is None or communications.empty:
        return np.nan
    c = communications.loc[communications.team_key.eq(team_key)&communications.roster_key.eq(roster_key)].copy()
    if c.empty:
        return np.nan
    for column in ("valid_from","valid_to","published_at"):
        c[column] = pd.to_datetime(c[column],utc=True,errors="coerce")
    c = c.loc[c.valid_from.le(cutoff)&c.valid_to.gt(cutoff)&c.published_at.lt(cutoff)
              &c.review_status.eq("verified")&c.source_url.fillna("").str.startswith("https://")
              &c.comms_language.fillna("").ne("")]
    if len(c)>1:
        raise ValueError("Overlapping verified communication records")
    if c.empty:
        return np.nan
    share = pd.to_numeric(c.native_matching_players,errors="coerce").iloc[0]
    return float(share>=4) if pd.notna(share) and 0<=share<=5 and share%1==0 else np.nan


def build_features(clean: CleanData, config=FeatureConfig(), biographies=None, communications=None):
    if config.player_days<=0 or config.availability_delay_hours<0 or config.pseudo_rounds<=0:
        raise ValueError("Invalid feature configuration")
    if config.half_life_days is not None and config.half_life_days<=0:
        raise ValueError("Half-life must be positive")
    targets = clean.maps.loc[clean.maps.in_wanted&clean.maps.roster_valid].copy()
    players = clean.players
    team_groups = dict(tuple(clean.teams.groupby("team_key",sort=False)))
    player_groups = dict(tuple(players.loc[players.identity_valid].groupby("player_id",sort=False)))
    empty_players = players.iloc[:0]
    empty_teams = clean.teams.iloc[:0]
    origin = clean.maps.series_start.min()
    global_cache, team_cache, histories = {}, {}, {}
    player_rows, rows, lineage = [], [], []
    dob = {}
    if biographies is not None and not biographies.empty:
        b = biographies.loc[biographies.review_status.eq("verified")&biographies.source_url.fillna("").str.startswith("https://")].copy()
        if b.player_id.astype(str).duplicated().any():
            raise ValueError("Duplicate verified player biographies")
        dob = dict(zip(b.player_id.astype(str),pd.to_datetime(b.dob,utc=True,errors="coerce")))

    def register(history):
        keys = sorted(history.map_key.unique().tolist())
        digest = sha256("\n".join(keys).encode()).hexdigest()
        histories.setdefault(digest,keys)
        return digest

    def team_snapshot(target, side, prior):
        time, series = target.series_start,target.series_id
        team, roster = target[f"team{side}_key"],target[f"roster{side}"]
        key = (time,series,team,roster)
        if key in team_cache:
            return team_cache[key]
        estimates, used = [], []
        for player_id in roster.split("|"):
            h = history_before(player_groups.get(player_id,empty_players),time,config.player_days,config.availability_delay_hours,series)
            used.append(h)
            e = player_estimate(h,prior,time,config)
            e.update(series_id=series,series_start=time,team_key=team,roster_key=roster,player_id=player_id)
            player_rows.append(e)
            estimates.append(e)
        result = {metric:float(np.mean([e[metric] for e in estimates])) for metric in METRICS}
        result["history_log_rounds"] = float(np.mean([np.log1p(e["kd_valid_rounds"]) for e in estimates]))
        result["low_history_fraction"] = float(np.mean([e["kd_valid_maps"]<5 for e in estimates]))
        result["cold_start_fraction"] = float(np.mean([e["kd_valid_maps"]==0 for e in estimates]))
        ages = [(time.normalize()-dob[p]).days/365.2425 if pd.notna(dob.get(p,pd.NaT)) and dob[p]<time.normalize() else np.nan for p in roster.split("|")]
        result["age"] = float(np.mean(ages))
        result["age_missing_fraction"] = float(np.mean(pd.isna(ages)))
        result["native_language"] = _verified_language(communications,team,roster,time)
        result["language_missing"] = float(pd.isna(result["native_language"]))
        full = team_groups.get(team,empty_teams)
        h180 = history_before(full,time,180,config.availability_delay_hours,series)
        h90 = history_before(full,time,90,config.availability_delay_hours,series)
        h7 = history_before(full,time,7,config.availability_delay_hours,series)
        all_past = history_before(full,time,36500,config.availability_delay_hours,series)
        same = h90.loc[h90.roster_valid&h90.roster_key.eq(roster)]
        result["roster_days"] = same.series_start.dt.normalize().nunique()
        result["form"] = (h180.win.sum()+5)/(len(h180)+10)
        result["form_maps"] = len(h180)
        result["form_wins"] = int(h180.win.sum())
        result["observed_start_gap"] = (time-all_past.series_start.max()).total_seconds()/86400 if len(all_past) else np.nan
        result["rest_missing"] = float(not len(all_past))
        result["delayed_map_load"] = len(h7)
        combined = pd.concat(used+[h180,h90,h7,all_past.tail(1)],ignore_index=True)
        result["history_set_id"] = register(combined)
        team_cache[key] = result
        return result

    for _, target in targets.iterrows():
        time, series = target.series_start,target.series_id
        global_key = (time,series)
        if global_key not in global_cache:
            h = history_before(players,time,config.prior_days,config.availability_delay_hours,series)
            global_cache[global_key] = (pooled_prior(h),register(h))
        prior, prior_set = global_cache[global_key]
        source_sides = (2,1) if target.flip_teams else (1,2)
        snapshots = [team_snapshot(target,s,prior).copy() for s in source_sides]
        for result, side in zip(snapshots,source_sides):
            full = team_groups.get(target[f"team{side}_key"],empty_teams)
            hm = history_before(full,time,90,config.availability_delay_hours,series)
            hm = hm.loc[hm.map_name_clean.eq(target.map_name_clean)]
            result["map_exp"] = len(hm)
            result["map_wr"] = (hm.win.sum()+2.5)/(len(hm)+5)
            result["map_wins"] = int(hm.win.sum())
        a,b = snapshots
        row = {"map_key":target.map_key,"series_id":series,"series_start":time,
               "map_name":target.map_name_clean,"team1_key":target[f"team{source_sides[0]}_key"],
               "team2_key":target[f"team{source_sides[1]}_key"],"flip_from_source":bool(target.flip_teams),
               "y":int(target.y),"raw_source_label_disagrees":bool(target.raw_label_disagrees),
               "scenario":"retrospective_all_environment_wanted","formal_primary_eligible":False,
               "availability_delay_hours":config.availability_delay_hours,"player_days":config.player_days,
               "half_life_days":config.half_life_days,"pseudo_rounds":config.pseudo_rounds}
        for s, values in enumerate(snapshots,1):
            for metric in METRICS:
                row[f"team{s}_{metric}"] = values[metric]
            for field in ("form_maps","form_wins","map_exp","map_wins","cold_start_fraction","age_missing_fraction","language_missing"):
                row[f"audit_team{s}_{field}"] = values[field]
        for field in ("roster_days","form","map_wr","map_exp","observed_start_gap","delayed_map_load","age","native_language",
                      "history_log_rounds","low_history_fraction","cold_start_fraction","age_missing_fraction","language_missing","rest_missing"):
            row[field+"_diff"] = a[field]-b[field]
        row["archive_left_censored_any"] = int(time-pd.Timedelta(days=max(180,config.player_days,config.prior_days))<origin)
        row["language_unknown_any"] = int(a["language_missing"] or b["language_missing"])
        rows.append(row)
        history_keys = set(histories[a["history_set_id"]])|set(histories[b["history_set_id"]])|set(histories[prior_set])
        # An independent downstream check also reads these actual memberships.
        lineage.append({"map_key":target.map_key,"series_id":series,"prediction_cutoff":time,
                        "team1_history_set":a["history_set_id"],"team2_history_set":b["history_set_id"],
                        "prior_history_set":prior_set,"unique_history_maps":len(history_keys)})
    return FeatureResult(pd.DataFrame(rows),pd.DataFrame(player_rows),pd.DataFrame(lineage),histories)


def validate_lineage(result: FeatureResult, clean: CleanData, config: FeatureConfig) -> dict:
    source = clean.maps.set_index("map_key")
    checked, latest = 0, []
    for row in result.lineage.itertuples():
        ids = set().union(*(result.history_sets[getattr(row,col)] for col in ("team1_history_set","team2_history_set","prior_history_set")))
        if not ids:
            continue
        h = source.loc[sorted(ids)]
        if h.series_id.eq(row.series_id).any():
            raise AssertionError("Current series found in feature history")
        available = h.series_start+pd.Timedelta(hours=config.availability_delay_hours)
        if not available.lt(row.prediction_cutoff).all():
            raise AssertionError("Unavailable/future result found in feature history")
        checked += len(ids)
        latest.append(float((row.prediction_cutoff-available.max()).total_seconds()/3600))
    return {"history_memberships_checked":checked,"same_series_violations":0,"unavailable_history_violations":0,
            "minimum_available_to_prediction_gap_hours":min(latest) if latest else None,
            "history_sets":len(result.history_sets)}
