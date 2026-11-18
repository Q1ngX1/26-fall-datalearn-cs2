"""Explicit Part II feature challengers; the frozen primary release is untouched."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .features import (
    FeatureConfig,
    build_features,
    validate_lineage,
    history_before,
    pooled_prior,
    player_estimate,
)


@dataclass
class HistoryData:
    maps: pd.DataFrame
    players: pd.DataFrame
    teams: pd.DataFrame
    context: pd.DataFrame

    @classmethod
    def load(cls, root):
        root = Path(root) / "data/prepared"

        def read(name):
            d = pd.read_csv(
                root / (name + ".csv.gz"), dtype={"series_id": "string", "player_id": "string"}
            )
            d["series_start"] = pd.to_datetime(d.series_start, utc=True)
            return d

        return cls(
            read("maps_clean"),
            read("player_map_history"),
            read("team_map_history"),
            read("historical_opponent_context"),
        )

    def target_rosters(self, features):
        source = self.maps.set_index("map_key")
        result = {}
        for q in features.itertuples():
            row = source.loc[q.map_key]
            sides = [2, 1] if q.flip_from_source else [1, 2]
            result[q.map_key] = [row[f"roster{s}"] for s in sides]
        return result


def roster_continuity_by_lag(features, history, lags=(30, 60, 90, 180), lag_band_days=30):
    """Descriptive lineup overlap, conditional on observing a previous lineup."""
    keys = set(features.map_key)
    current = history.teams.loc[
        history.teams.map_key.isin(keys) & history.teams.roster_valid,
        ["series_id", "series_start", "team_key", "roster_key"],
    ].drop_duplicates()
    historical = history.teams.loc[
        history.teams.roster_valid, ["series_start", "team_key", "roster_key"]
    ]
    historical = historical.drop_duplicates()
    # An ambiguous timestamp cannot establish which five appeared most recently.
    historical = historical.loc[~historical.duplicated(["team_key", "series_start"], keep=False)]
    historical = historical.rename(
        columns={"series_start": "previous_start", "roster_key": "previous_roster"}
    )
    historical = historical.sort_values("previous_start")
    result = []
    for lag in lags:
        lookup = current.assign(reference_time=current.series_start - pd.Timedelta(days=lag))
        matched = pd.merge_asof(
            lookup.sort_values("reference_time"),
            historical,
            left_on="reference_time",
            right_on="previous_start",
            by="team_key",
            direction="backward",
            tolerance=pd.Timedelta(days=lag_band_days),
        )
        comparable = matched.loc[matched.previous_roster.notna()]
        overlap = np.array(
            [
                len(set(now.split("|")).intersection(before.split("|")))
                for now, before in zip(comparable.roster_key, comparable.previous_roster)
            ]
        )
        n = len(comparable)
        result.append(
            {
                "lag_days": lag,
                "lag_band_days": lag_band_days,
                "team_series_lineups": len(current),
                "comparable": n,
                "coverage": n / len(current) if len(current) else None,
                "exact_five_share": float(np.mean(overlap == 5)) if n else None,
                "at_least_four_share": float(np.mean(overlap >= 4)) if n else None,
            }
        )
    return result


def roster_features(features, history, policy="organization", delay_hours=24):
    if policy not in ["organization", "exact_five", "four_overlap"]:
        raise ValueError(policy)
    f = features.copy()
    rosters = history.target_rosters(f)
    groups = dict(tuple(history.teams.groupby("team_key")))
    cache = {}
    records = []
    for q in f.itertuples():
        sides = []
        for side, roster in enumerate(rosters[q.map_key], 1):
            key = (q.series_id, getattr(q, f"team{side}_key"), roster, q.map_name, policy)
            if key not in cache:
                team = groups.get(key[1], history.teams.iloc[:0])
                h180 = history_before(team, q.series_start, 180, delay_hours, q.series_id)
                h90 = history_before(team, q.series_start, 90, delay_hours, q.series_id)
                same = h90.loc[h90.roster_valid & h90.roster_key.eq(roster)]
                continuity = same.series_start.dt.normalize().nunique()
                current = set(roster.split("|"))

                def keep(h):
                    if policy == "organization":
                        return h
                    overlap = h.roster_key.fillna("").map(
                        lambda r: len(current.intersection(r.split("|")))
                    )
                    return h.loc[h.roster_valid & overlap.ge(5 if policy == "exact_five" else 4)]

                h180, h90 = keep(h180), keep(h90)
                hm = h90.loc[h90.map_name_clean.eq(q.map_name)]
                cache[key] = dict(
                    form=(h180.win.sum() + 5) / (len(h180) + 10),
                    map_wr=(hm.win.sum() + 2.5) / (len(hm) + 5),
                    map_exp=len(hm),
                    roster_days=continuity,
                )
            sides.append(cache[key])
        row = {"map_key": q.map_key}
        for field in ["form", "map_wr", "map_exp"]:
            row[field + "_diff"] = sides[0][field] - sides[1][field]
        for side in [1, 2]:
            row[f"audit_team{side}_roster_days"] = sides[side - 1]["roster_days"]
        records.append(row)
    update = pd.DataFrame(records).set_index("map_key")
    for name in update:
        f[name] = f.map_key.map(update[name])
    f["audit_any_unobserved_same_five90"] = f.audit_team1_roster_days.eq(
        0
    ) | f.audit_team2_roster_days.eq(0)
    return f


def raw_history_features(features, player_snapshot_path, history, min_maps=20, min_rounds=400):
    """Raw ratios are already saved before pseudo-round smoothing.

    The returned gate defines a matched sufficient-history sensitivity only;
    it is never used to delete cold-start cases from the primary population.
    """
    p = pd.read_csv(player_snapshot_path, dtype={"series_id": "string", "player_id": "string"})
    groups = dict(tuple(p.groupby(["series_id", "team_key", "roster_key"])))
    rosters, f = history.target_rosters(features), features.copy()
    changes, eligibility = {}, {}
    for q in features.itertuples():
        values, eligible = {}, True
        for side, roster in enumerate(rosters[q.map_key], 1):
            group = groups.get((q.series_id, getattr(q, f"team{side}_key"), roster))
            if group is None or len(group) != 5 or set(group.player_id) != set(roster.split("|")):
                eligible = False
                for metric in ["kd", "apr", "kast", "adr"]:
                    values[f"team{side}_{metric}"] = np.nan
                continue
            for metric in ["kd", "apr", "kast", "adr"]:
                raw = group[metric + "_raw"]
                available = bool(np.isfinite(raw).all())
                values[f"team{side}_{metric}"] = float(raw.mean()) if available else np.nan
                eligible &= bool(
                    group[metric + "_valid_maps"].ge(min_maps).all()
                    and group[metric + "_valid_rounds"].ge(min_rounds).all()
                    and available
                )
        changes[q.map_key], eligibility[q.map_key] = values, eligible
    update = pd.DataFrame.from_dict(changes, orient="index")
    for name in update:
        f[name] = f.map_key.map(update[name])
    f["audit_sufficient_raw_history"] = f.map_key.map(eligibility).astype(bool)
    return f


def schedule_features(features, history, player_days=90, half_life=None, delay_hours=24):
    if delay_hours != 24:
        raise ValueError("Published opponent contexts use 24h. Rebuild contexts for other delays.")
    ctx = history.context[
        [
            "map_key",
            "team_key",
            "own_form_180_before_map",
            "opponent_form_180_before_map",
            "opponent_form_history_maps",
        ]
    ]
    p = history.players.loc[history.players.valid_kd].merge(
        ctx, on=["map_key", "team_key"], how="left", validate="many_to_one"
    )
    context_columns = [
        "own_form_180_before_map",
        "opponent_form_180_before_map",
        "opponent_form_history_maps",
    ]
    groups = dict(tuple(p.groupby("player_id")))
    rosters, f, cache = history.target_rosters(features), features.copy(), {}
    rows = []
    for q in features.itertuples():
        row = {"map_key": q.map_key}
        for side, roster in enumerate(rosters[q.map_key], 1):
            players = []
            for pid in roster.split("|"):
                key = (pid, q.series_id)
                if key not in cache:
                    h = history_before(
                        groups.get(pid, p.iloc[:0]),
                        q.series_start,
                        player_days,
                        delay_hours,
                        q.series_id,
                    )
                    if h[context_columns].isna().any().any():
                        raise ValueError(
                            "Opponent context is missing for an eligible player K/D history."
                        )
                    age = (q.series_start - h.series_start).dt.total_seconds().to_numpy() / 86400
                    w = np.ones(len(h)) if half_life is None else np.exp2(-age / half_life)
                    exposure = w * h["rounds"].to_numpy()
                    den = exposure.sum()
                    cache[key] = dict(
                        sos=float(exposure @ h.opponent_form_180_before_map / den) if den else np.nan,
                        own_schedule=float(exposure @ h.own_form_180_before_map / den)
                        if den
                        else np.nan,
                        opponent_prior_fraction=float(
                            exposure @ h.opponent_form_history_maps.eq(0) / den
                        )
                        if den
                        else np.nan,
                        schedule_neff=float(w.sum() ** 2 / (w @ w)) if len(w) else np.nan,
                    )
                players.append(cache[key])
            for name in ["sos", "own_schedule", "opponent_prior_fraction", "schedule_neff"]:
                row[f"team{side}_{name}"] = float(np.mean([r[name] for r in players]))
        rows.append(row)
    update = pd.DataFrame(rows).set_index("map_key")
    for name in update:
        f[name] = f.map_key.map(update[name])
    return f, list(update.columns)


def sealed_event_features(features, history, events, config):
    """Remove held-event maps from BOTH estimator training and all histories.

    build_features has separate target maps, player histories and team
    histories. Keeping target identities while filtering the latter two is a
    strict event holdout, not merely removing estimator training labels.
    """
    if features.age_diff.notna().any() or features.native_language_diff.notna().any():
        raise ValueError(
            "Wire verified biography/comms sources into event rebuild before using measured fields"
        )
    forbidden = set(history.maps.loc[history.maps.tournament.isin(events), "map_key"])
    target_maps = history.maps.copy()
    target_maps["in_wanted"] = target_maps.map_key.isin(features.map_key)
    filtered = SimpleNamespace(
        maps=target_maps,
        players=history.players.loc[~history.players.map_key.isin(forbidden)].copy(),
        teams=history.teams.loc[~history.teams.map_key.isin(forbidden)].copy(),
    )
    cfg = FeatureConfig(
        **{
            k: config[k]
            for k in ["player_days", "half_life_days", "availability_delay_hours", "pseudo_rounds"]
        }
    )
    built = build_features(filtered, cfg)
    lineage = validate_lineage(built, filtered, cfg)
    used = set().union(*(set(v) for v in built.history_sets.values())) if built.history_sets else set()
    assert not used.intersection(forbidden)
    out = built.snapshots.set_index("map_key").loc[features.map_key].reset_index()
    return out, dict(
        lineage,
        excluded_events=sorted(events),
        excluded_history_maps=len(forbidden),
        forbidden_history_used=0,
    )


def monthly_kd_features(features, history, window_days=90, penalty=0.01, delay_hours=24, max_iter=300):
    """Predeclared monthly as-of update; return a matched stale KD control.

    Both the joint model and matched smoothed KD reference use the same month
    cutoff, window and availability delay. All non-KD predictors are unchanged.
    """
    from .adjusted_kd import fit_asof

    raw = history.players.merge(
        history.context[["map_key", "team_key", "own_form_180_before_map"]],
        on=["map_key", "team_key"],
        how="left",
        validate="many_to_one",
    )
    rosters = history.target_rosters(features)
    adjusted, reference = features.copy(), features.copy()
    adjusted_kd = np.empty((len(features), 2))
    reference_kd = np.empty_like(adjusted_kd)
    states = []
    months = pd.DatetimeIndex(features.series_start).tz_convert("UTC").tz_localize(None).to_period("M")
    for month in sorted(months.unique()):
        cutoff = month.start_time.tz_localize("UTC")
        ids = np.flatnonzero(months == month)
        model = fit_asof(raw, cutoff, window_days, delay_hours, penalty, max_iter)
        past365 = history_before(raw, cutoff, 365, delay_hours, "__monthly_reference__")
        player_window = history_before(raw, cutoff, window_days, delay_hours, "__monthly_reference__")
        player_groups = dict(tuple(player_window.groupby("player_id")))
        empty_history = player_window.iloc[:0]
        prior = pooled_prior(past365)
        cfg = FeatureConfig(
            player_days=window_days, availability_delay_hours=delay_hours, pseudo_rounds=100
        )
        cache = {}
        unknown_slots = 0
        for idx in ids:
            q = features.iloc[idx]
            for side, roster in enumerate(rosters[q.map_key], 1):
                pids = roster.split("|")
                unknown_slots += sum(pid not in model.known_player_ids for pid in pids)
                adjusted_kd[idx, side - 1] = model.standardized_kd(pids).mean()
                estimates = []
                for pid in pids:
                    if pid not in cache:
                        cache[pid] = player_estimate(
                            player_groups.get(pid, empty_history), prior, cutoff, cfg
                        )["kd"]
                    estimates.append(cache[pid])
                reference_kd[idx, side - 1] = np.mean(estimates)
        latest = player_window.series_start.max()
        states.append(
            dict(
                model.state(),
                snapshot_cutoff=str(cutoff),
                window_days=window_days,
                penalty=penalty,
                update_schedule="calendar-month start",
                target_maps=len(ids),
                unknown_player_slots=int(unknown_slots),
                latest_available_series_start=latest.isoformat() if pd.notna(latest) else None,
            )
        )
    kd_columns = ["team1_kd", "team2_kd"]
    adjusted[kd_columns] = adjusted_kd
    reference[kd_columns] = reference_kd
    return adjusted, reference, states
