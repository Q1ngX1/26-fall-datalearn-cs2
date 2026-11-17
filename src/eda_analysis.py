"""Part I E1–E9 calculations, with explicit estimands and evidence limits."""
from __future__ import annotations

from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy import stats

from .research_data import PLAN_ROLES, load_research_data, readiness_report, save_json
from .research_statistics import bootstrap_means, map_tests, role_tests, role_mean_intervals

METRICS = ["metric_kda", "metric_adr", "metric_kast", "metric_apr", "metric_kd", "metric_kpr"]
PROFILE_METRICS = ["KPR", "APR", "KD", "ADR", "KAST", "Survival"]


def eligible_profiles(players, end, days=90):
    p = players.loc[players.series_start.ge(end - pd.Timedelta(days=days)) & players.series_start.lt(end)].copy()
    valid = p[["valid_kd", "valid_apr", "valid_kast", "valid_adr"]].all(axis=1)
    p = p.loc[valid & p.deaths.between(0, p["rounds"])].copy()
    p["kast_num"] = p["rounds"] * p.metric_kast
    p["adr_num"] = p["rounds"] * p.metric_adr
    a = p.groupby("player_id").agg(name=("canonical_player_name", "first"),
            maps=("map_key", "nunique"), series=("series_id", "nunique"),
            events=("tournament", "nunique"), rounds=("rounds", "sum"),
            kills=("kills", "sum"), deaths=("deaths", "sum"), assists=("assists", "sum"),
            adr_num=("adr_num", "sum"), kast_num=("kast_num", "sum"))
    a["KPR"], a["APR"] = a.kills / a["rounds"], a.assists / a["rounds"]
    a["KD"] = a.kills / a.deaths.where(a.deaths.gt(0))
    a["ADR"], a["KAST"] = a.adr_num / a["rounds"], a.kast_num / a["rounds"]
    a["Survival"] = 1 - a.deaths / a["rounds"]
    a["eligible"] = a.maps.ge(20) & a["rounds"].ge(400) & a[PROFILE_METRICS].notna().all(axis=1)
    return a.reset_index(), p


def profile_intervals(player_rows, replicates, seed):
    d = player_rows.copy()
    d["adr_num"] = d["rounds"] * d.metric_adr
    d["kast_num"] = d["rounds"] * d.metric_kast
    a = d.groupby("series_id")[["kills", "deaths", "assists", "rounds", "adr_num", "kast_num"]].sum()
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=replicates)
    v = w @ a.to_numpy()
    K, D, A, R, damage, kast = v.T
    estimates = np.column_stack([K / R, A / R, np.divide(K, D, out=np.full_like(K, np.nan), where=D > 0),
                                  damage / R, kast / R, 1 - D / R])
    ci = np.nanquantile(estimates, [.025, .975], axis=0)
    return pd.DataFrame({"metric": PROFILE_METRICS, "ci_low": ci[0], "ci_high": ci[1]})


def role_summaries(players, reps, seed):
    known = players.loc[players.role_primary_plan.isin(PLAN_ROLES)].copy()
    rows, balanced = [], []
    for metric in METRICS:
        a = bootstrap_means(known, "role_primary_plan", metric, "series_id", reps, seed)
        a = a.rename(columns={"ci_low": "series_bootstrap_ci_low", "ci_high": "series_bootstrap_ci_high"})
        a = a.merge(role_mean_intervals(known, metric, PLAN_ROLES), on="role_primary_plan", validate="one_to_one")
        a["metric"] = metric
        a["players"] = a.role_primary_plan.map(known.loc[known[metric].notna()].groupby("role_primary_plan").player_id.nunique())
        a["events"] = a.role_primary_plan.map(known.loc[known[metric].notna()].groupby("role_primary_plan").tournament.nunique())
        rows.append(a)
        b = known.dropna(subset=[metric]).groupby(["player_id", "role_primary_plan"])[metric].mean().reset_index()
        b = b.groupby("role_primary_plan")[metric].agg(mean="mean", players="size").reset_index()
        b["metric"] = metric
        balanced.append(b)
    pooled = []
    for role, d in known.groupby("role_primary_plan"):
        row = {"role_primary_plan": role}
        for metric in METRICS:
            if metric in ["metric_kd", "metric_kda"]:
                ok = d.valid_kd & (d.valid_apr if metric == "metric_kda" else True)
                v = d.loc[ok]
            else:
                v = d.loc[d[metric].notna()]
            if metric in ["metric_kd", "metric_kda"]:
                numerator = v.kills.sum() + (v.assists.sum() if metric == "metric_kda" else 0)
                denominator = v.deaths.sum()
            elif metric in ["metric_kpr", "metric_apr"]:
                numerator = v.kills.sum() if metric == "metric_kpr" else v.assists.sum()
                denominator = v["rounds"].sum()
            else:
                numerator = (v[metric] * v["rounds"]).sum()
                denominator = v["rounds"].sum()
            row[metric] = numerator / denominator if denominator > 0 else np.nan
        pooled.append(row)
    return pd.concat(rows, ignore_index=True), pd.concat(balanced, ignore_index=True), pd.DataFrame(pooled)


def stage_analysis(players, reps, seed):
    d = players.loc[players.stage_date_evidence.eq("source_checked") &
                    players.stage_band.isin(["Pre-playoff", "Playoffs"])].copy()
    d["adr_num"] = d.metric_adr * d["rounds"]
    valid = d.dropna(subset=["metric_adr"])
    a = valid.groupby(["player_id", "tournament", "stage_band"]).agg(
        adr_num=("adr_num", "sum"), rounds=("rounds", "sum"), maps=("map_key", "nunique"),
        series=("series_id", "nunique"), name=("canonical_player_name", "first"))
    a["ADR"] = a.adr_num / a["rounds"]
    # At least two observed maps in each stage of the SAME event.
    a = a.loc[a.maps.ge(2)]
    paired = a.reset_index().pivot(index=["player_id", "tournament"], columns="stage_band", values="ADR")
    paired = paired.reindex(columns=["Pre-playoff", "Playoffs"]).dropna().reset_index()
    paired["ADR_difference"] = paired.Playoffs - paired["Pre-playoff"]
    paired["series_id"] = paired.player_id + ":" + paired.tournament
    paired["contrast"] = "Playoffs − pre-playoff"
    summary = bootstrap_means(paired, "contrast", "ADR_difference", "tournament", reps, seed) if len(paired) else pd.DataFrame()
    by_event = paired.groupby("tournament").agg(mean_difference=("ADR_difference", "mean"), player_event_pairs=("player_id", "size")).reset_index()
    raw = valid.groupby("stage_band").agg(mean_adr=("metric_adr", "mean"), player_maps=("map_key", "size"),
             maps=("map_key", "nunique"), players=("player_id", "nunique"), events=("tournament", "nunique")).reset_index()
    return raw, paired, by_event, summary


def diversity_analysis(players, end, reps, seed):
    d = players.loc[players.series_start.ge(end - pd.Timedelta(days=90)) &
                    players.role_primary_plan.isin(PLAN_ROLES) & players.metric_kda.notna()].copy()
    exposure = d.groupby("player_id").size()
    ids = exposure.index[exposure.ge(20)]
    fixed = d.loc[d.player_id.isin(ids)].sort_values(["series_start", "map_key"]).groupby("player_id", sort=False).tail(20)
    rows = []
    for pid, part in fixed.groupby("player_id"):
        counts = part.role_primary_plan.value_counts().reindex(PLAN_ROLES, fill_value=0)
        probabilities = counts[counts > 0].to_numpy() / len(part)
        deaths = part.deaths.sum()
        rows.append({"player_id": pid, "name": part.canonical_player_name.iloc[0],
              "role_entropy": float(-(probabilities * np.log(probabilities)).sum() / np.log(5)),
              "role_richness": int((counts > 0).sum()), "KDA": float((part.kills.sum() + part.assists.sum()) / deaths) if deaths > 0 else np.nan,
              "known_maps_in_window": int(exposure[pid]), "maps_used": len(part),
              "modal_team": part.team_key.mode().iloc[0], "series": part.series_id.nunique()})
    table = pd.DataFrame(rows)
    if table.empty or table.role_entropy.nunique() < 2:
        return table, {"rho": None, "ci_low": None, "ci_high": None, "status": "constant_entropy_or_no_support", "valid_replicates": 0}
    table = table.dropna(subset=["KDA"])
    rho = float(stats.spearmanr(table.role_entropy, table.KDA).statistic)
    groups = [d.index.to_numpy() for _, d in table.groupby("modal_team")]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(reps):
        selected = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        part = table.loc[selected]
        if part.role_entropy.nunique() > 1 and part.KDA.nunique() > 1:
            boot.append(float(stats.spearmanr(part.role_entropy, part.KDA).statistic))
    ci = np.quantile(boot, [.025, .975]) if len(boot) >= .8 * reps else [None, None]
    return table, {"rho": rho, "ci_low": ci[0], "ci_high": ci[1], "valid_replicates": len(boot),
                   "status": "descriptive_label_association_no_confirmatory_p_value", "team_clusters": len(groups),
                   "inference_support": "insufficient" if table.role_richness.gt(1).sum() < 5 else "provisional_annotations",
                   "players": len(table), "players_with_multiple_labels": int(table.role_richness.gt(1).sum())}


def matchup_analysis(players, maps, all_maps):
    d = players.loc[players.role_primary_plan.isin(PLAN_ROLES)].copy()
    cols = ["map_key", "role_primary_plan", "player_id", "canonical_player_name", "team_name", "team_key", "source_side",
            "weapon_role", "role_label_status", "kills", "deaths", "assists", "rounds", *METRICS]
    left, right = [d.loc[d.source_side.eq(side), cols] for side in [1, 2]]
    pairs = left.merge(right, on=["map_key", "role_primary_plan"], suffixes=("_1", "_2"), validate="many_to_many")
    sizes = d.groupby(["map_key", "role_primary_plan", "source_side"]).size()
    for side in [1, 2]:
        pairs[f"role_players_{side}"] = [sizes.get((m, r, side), 0) for m, r in zip(pairs.map_key, pairs.role_primary_plan)]
    pairs["unique_one_to_one"] = pairs.role_players_1.eq(1) & pairs.role_players_2.eq(1)
    details = maps[["map_key", "series_id", "series_start", "tournament", "stage_name", "map_name_clean", "score1_game", "score2_game"]]
    pairs = pairs.merge(details, on="map_key", validate="many_to_one")
    top, groups = [], []
    for metric in METRICS:
        valid = pairs.dropna(subset=[metric + "_1", metric + "_2"]).copy()
        valid["signed_difference"] = valid[metric + "_1"] - valid[metric + "_2"]
        valid["absolute_difference"] = valid.signed_difference.abs()
        valid["metric"] = metric
        top.append(valid.sort_values(["absolute_difference", "map_key", "player_id_1", "player_id_2"], ascending=[False, True, True, True]).head(10))
        mean = d.dropna(subset=[metric]).groupby(["map_key", "role_primary_plan", "source_side"])[metric].mean().unstack("source_side")
        mean = mean.reindex(columns=[1, 2]).dropna()
        mean["signed_difference"], mean["metric"] = mean[1] - mean[2], metric
        groups.append(mean.rename(columns={1: "team1_role_mean", 2: "team2_role_mean"}).reset_index())
    tops = pd.concat(top, ignore_index=True)
    # Recheck selected extreme rows against the newly cleaned wide source table.
    raw = all_maps.set_index("map_key")
    for row in tops.itertuples():
        source = raw.loc[row.map_key]
        for side in [1, 2]:
            pid = getattr(row, f"player_id_{side}")
            slots = [i for i in range(1, 6) if str(source[f"team{side}_player{i}_id"]).removesuffix('.0') == str(pid)]
            assert len(slots) == 1
            for field in ["kills", "deaths", "assists"]:
                assert np.isclose(getattr(row, f"{field}_{side}"), source[f"team{side}_player{slots[0]}_{field}"])
            assert np.isclose(getattr(row, f"metric_adr_{side}"), source[f"team{side}_player{slots[0]}_adr"], equal_nan=True)
            assert np.isclose(100 * getattr(row, f"metric_kast_{side}"), source[f"team{side}_player{slots[0]}_kast"], equal_nan=True)
            assert np.isclose(getattr(row, f"rounds_{side}"), source.map_round_count)
    return pd.concat(groups, ignore_index=True), tops


def run_eda(root=None, replicates=2000, seed=20261116, make_figures=True):
    start = time.perf_counter()
    data = load_research_data(root)
    out = data.root / "reports/part1_eda"
    out.mkdir(parents=True, exist_ok=True)
    m, s, p = data.maps, data.series, data.players
    readiness = readiness_report(data)
    save_json(data.root / "reports/data_readiness/readiness.json", readiness)
    tables = {"readiness": pd.DataFrame(readiness["questions"])}

    bo = s.loc[s.bo3_eligible].copy()
    bo["period"] = "Overall"
    overall = bootstrap_means(bo, "period", "full_length", "tournament", replicates, seed)
    bo["year"] = bo.series_start.dt.year.astype(str)
    by_year = bootstrap_means(bo, "year", "full_length", "tournament", replicates, seed)
    tables["bo3_summary"] = overall
    tables["bo3_by_year"] = by_year
    for col in ["calendar_half", "map_pool_id", "stage_name", "venue_type", "tournament"]:
        tables["bo3_by_" + col] = bootstrap_means(bo, col, "full_length", "tournament", replicates, seed)
    tables["bo3_series_trace"] = bo[["series_id", "series_start", "tournament", "team1", "team2",
          "score1_match", "score2_match", "bestOf", "bestof_result_conflict", "games_played",
          "selected_maps", "map_coverage_complete", "full_length", "map_pool_id", "stage_name", "venue_type"]]

    summaries, event_sensitivity = [], []
    for pool, part in m.groupby("map_pool_id"):
        for metric in ["round_margin", "regulation_only_margin", "overtime"]:
            a = bootstrap_means(part, "map_name_clean", metric, "series_id", replicates, seed)
            a["map_pool_id"], a["metric"] = pool, metric
            a["q25"] = a.map_name_clean.map(part.groupby("map_name_clean")[metric].quantile(.25))
            a["q75"] = a.map_name_clean.map(part.groupby("map_name_clean")[metric].quantile(.75))
            a["events"] = a.map_name_clean.map(part.groupby("map_name_clean").tournament.nunique())
            summaries.append(a)
            b = bootstrap_means(part, "map_name_clean", metric, "tournament", replicates, seed)
            b["map_pool_id"], b["metric"] = pool, metric
            event_sensitivity.append(b)
    tables["map_outcomes"] = pd.concat(summaries, ignore_index=True)
    tables["map_outcomes_event_bootstrap"] = pd.concat(event_sensitivity, ignore_index=True)
    tables["map_tests"], common = map_tests(m)
    ot = m.loc[m.overtime.eq(1)].copy()
    tables["ot_length_by_map_pool"] = ot.groupby(["map_pool_id", "map_name_clean"]).agg(
        overtime_maps=("map_key", "size"), mean_extra_rounds=("ot_rounds", "mean"),
        median_extra_rounds=("ot_rounds", "median"), q25_extra_rounds=("ot_rounds", lambda x: x.quantile(.25)),
        q75_extra_rounds=("ot_rounds", lambda x: x.quantile(.75)), p90_extra_rounds=("ot_rounds", lambda x: x.quantile(.9)),
        mean_blocks=("ot_blocks", "mean")).reset_index()
    tables["ot_block_distribution"] = ot.groupby("ot_blocks").size().rename("maps").reset_index()
    tables["ot_block_distribution"]["share"] = tables["ot_block_distribution"].maps / len(ot)
    tables["regulation_rounds"] = m.loc[m.overtime.eq(0)].groupby(["map_pool_id", "map_name_clean"]).regulation_rounds.agg(
        count="size", mean="mean", median="median", q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75)).reset_index()
    tables["long_overtime_trace"] = ot.sort_values(["ot_rounds", "map_key"], ascending=[False, True]).head(15)

    counts = m.groupby(["map_pool_id", "calendar_half", "map_name_clean"]).size().rename("maps").reset_index()
    counts["share"] = counts.maps / counts.groupby(["map_pool_id", "calendar_half"]).maps.transform("sum")
    counts["most_observed"] = counts.maps.eq(counts.groupby(["map_pool_id", "calendar_half"]).maps.transform("max"))
    tables["map_occurrence"] = counts
    tables["pool_scope"] = m.groupby("map_pool_id").agg(maps=("map_key", "size"), series=("series_id", "nunique"),
          events=("tournament", "nunique"), first_observed=("series_start", "min"), last_observed=("series_start", "max")).reset_index()
    complete = s.loc[s.map_coverage_complete & s.map_pool_id.notna()]
    opportunities = []
    for (pool, half), eligible in complete.groupby(["map_pool_id", "calendar_half"]):
        subset = m.loc[m.series_id.isin(eligible.series_id)]
        available = sorted({v.strip() for text in eligible.maps_available for v in text.split(";")})
        for name in available:
            n = int(subset.map_name_clean.eq(name).sum())
            opportunities.append({"map_pool_id": pool, "calendar_half": half, "map_name_clean": name,
                    "maps_played": n, "complete_series_opportunities": len(eligible), "played_per_series": n / len(eligible),
                    "organizer_verified_pool": bool(eligible.map_pool_evidence.eq("organizer_verified").all())})
    tables["complete_series_map_exposure"] = pd.DataFrame(opportunities)
    tables["series_format_mix"] = s.groupby(["map_pool_id", "calendar_half", "bestOf"], dropna=False).size().rename("series").reset_index()

    tables["role_means"], tables["role_player_balanced"], tables["role_pooled_ratios"] = role_summaries(p, replicates, seed)
    tables["role_tests"] = role_tests(p, ["metric_kda", "metric_adr", "metric_kast", "metric_apr"], PLAN_ROLES)
    tables["role_coverage"] = p.groupby(["role_1", "role_2", "weapon_role", "role_primary_plan"], dropna=False).agg(
                  player_maps=("map_key", "size"), players=("player_id", "nunique")).reset_index()

    profiles, recent = eligible_profiles(p, data.cutoff)
    eligible = profiles.loc[profiles.eligible].copy().sort_values(["ADR", "player_id"])
    assert len(eligible) >= 2, "Too few profiles meet the fixed sample gate"
    selected_ids = [eligible.iloc[-1].player_id, eligible.iloc[0].player_id]
    selected = eligible.loc[eligible.player_id.isin(selected_ids)].copy()
    selected["selection_rule"] = np.where(selected.player_id.eq(selected_ids[0]), "Highest recent ADR", "Lowest recent ADR")
    reference = eligible[PROFILE_METRICS].quantile(.9)
    intervals = []
    for pid in selected_ids:
        ci = profile_intervals(recent.loc[recent.player_id.eq(pid)], replicates, seed)
        ci["player_id"] = pid
        intervals.append(ci)
    tables["player_profiles_recent90"] = profiles
    tables["radar_selected_profiles"] = selected
    tables["radar_pointwise_intervals"] = pd.concat(intervals, ignore_index=True)
    tables["radar_reference"] = pd.DataFrame({"metric": PROFILE_METRICS, "P90": reference,
                          "player_balanced_mean": eligible[PROFILE_METRICS].mean()}).reset_index(drop=True)
    peaks = []
    ends = pd.date_range(p.series_start.min().normalize().replace(day=1) + pd.offsets.MonthBegin(), data.cutoff, freq="MS")
    for end in ends:
        a, _ = eligible_profiles(p, end)
        a = a.loc[a.eligible].copy()
        a["window_end_exclusive"] = end
        a["window_start"] = end - pd.Timedelta(days=90)
        peaks.append(a)
    candidates = pd.concat(peaks, ignore_index=True)
    best = candidates.loc[candidates.groupby("player_id").ADR.idxmax()].copy()
    best["eligible_candidate_windows"] = best.player_id.map(candidates.groupby("player_id").size())
    tables["observed_peak_90day_ADR"] = best.sort_values("ADR", ascending=False)

    stage_raw, paired, by_event, stage_summary = stage_analysis(p, replicates, seed)
    tables.update(stage_raw_means=stage_raw, stage_player_event_pairs=paired,
                  stage_event_differences=by_event, stage_paired_summary=stage_summary)
    diversity, diversity_meta = diversity_analysis(p, data.cutoff, replicates, seed)
    tables["role_diversity_fixed20"] = diversity
    tables["role_matchup_group_differences"], tables["role_matchup_extremes"] = matchup_analysis(p, m, data.all_maps)

    # Same calendar support for auditing the user's chosen selection.
    full = data.all_maps.loc[data.all_maps.series_start.ge(m.series_start.min()) &
                            data.all_maps.score_rule_valid & ~data.all_maps.map_result_adjudicated].copy()
    selected = full.loc[full.in_wanted]
    same_events = full.loc[full.tournament.isin(m.tournament)]
    bias_rows = []
    for label, part in [("Available Tier 1 in same period", full), ("Selected wanted", selected),
                         ("Excluded in same period", full.loc[~full.in_wanted]), ("Available in selected events", same_events)]:
        bias_rows.append({"sample": label, "maps": len(part), "events": part.tournament.nunique(),
                          "mean_margin": part.round_margin.mean(), "overtime_rate": part.overtime.mean(),
                          "complete_player_maps": int(part[["team1_player_performance_count", "team2_player_performance_count"]].eq(5).all(axis=1).sum())})
    tables["selection_audit"] = pd.DataFrame(bias_rows)
    tables["map_trace"] = m

    largest_pool = tables["pool_scope"].sort_values("maps", ascending=False).iloc[0].map_pool_id
    ref_maps = tables["map_outcomes"].loc[tables["map_outcomes"].map_pool_id.eq(largest_pool)]
    margin = ref_maps.loc[ref_maps.metric.eq("round_margin")].sort_values("mean")
    overtime = ref_maps.loc[ref_maps.metric.eq("overtime")].sort_values("mean")
    role_adr = tables["role_means"].loc[tables["role_means"].metric.eq("metric_adr")].sort_values("mean")
    summary = {"source_release_commit": readiness["source_release_commit"], "development_end_exclusive": str(data.cutoff),
        "maps": len(m), "series": len(s), "map_observed_series": m.series_id.nunique(), "player_maps": len(p),
        "bo3": {"eligible": len(bo), "sweeps": int(bo.full_length.eq(0).sum()), "full": int(bo.full_length.eq(1).sum()),
                "full_share": float(bo.full_length.mean()), "ci_low": float(overall.ci_low.iloc[0]), "ci_high": float(overall.ci_high.iloc[0]),
                "incomplete_selected_map_series_retained": int((~bo.map_coverage_complete).sum()),
                "excluded_non_bo3": int(s.bestOf.ne(3).sum()), "excluded_uncertain_bo3": int((s.bestOf.eq(3) & ~s.bo3_eligible).sum())},
        "largest_recorded_pool": largest_pool, "common_support_maps_for_tests": common,
        "map_margin_min": {"map": margin.iloc[0].map_name_clean, "mean": float(margin.iloc[0]["mean"])},
        "map_margin_max": {"map": margin.iloc[-1].map_name_clean, "mean": float(margin.iloc[-1]["mean"])},
        "ot_rate_min": {"map": overtime.iloc[0].map_name_clean, "rate": float(overtime.iloc[0]["mean"])},
        "ot_rate_max": {"map": overtime.iloc[-1].map_name_clean, "rate": float(overtime.iloc[-1]["mean"])},
        "ot": {"maps": len(ot), "share": float(m.overtime.mean()), "mean_extra_rounds": float(ot.ot_rounds.mean()),
               "median_extra_rounds": float(ot.ot_rounds.median()), "p90_extra_rounds": float(ot.ot_rounds.quantile(.9)),
               "first_block_share": float(ot.ot_blocks.eq(1).mean()), "max_blocks": int(ot.ot_blocks.max()), "real_minutes_available": False},
        "roles": {"counts": p.role_primary_plan.value_counts().to_dict(), "map_verified": 0,
                  "highest_group_ADR": role_adr.iloc[-1].role_primary_plan, "lowest_group_ADR": role_adr.iloc[0].role_primary_plan},
        "radar": {"eligible_players": len(eligible), "excluded_players": int((~profiles.eligible).sum()),
                  "window_start": str(data.cutoff - pd.Timedelta(days=90)), "window_end_exclusive": str(data.cutoff),
                  "reference": "fixed eligible-player P90", "selected_player_ids": selected_ids},
        "stage": {"source_checked_date_player_maps": len(p.loc[p.stage_date_evidence.eq("source_checked")]),
                  "paired_player_events": len(paired), "paired_players": paired.player_id.nunique(), "paired_events": paired.tournament.nunique(),
                  "mean_ADR_difference": float(paired.ADR_difference.mean()) if len(paired) else None,
                  "confirmatory_test_available": False},
        "diversity": diversity_meta,
        "selection": {"same_period_source_maps": len(full), "selected_maps": len(selected), "same_period_retention": len(selected) / len(full),
                      "selected_event_source_maps": len(same_events), "within_selected_events_retention": len(selected) / len(same_events)},
        "replicates": replicates, "seed": seed, "reserved_test_outcomes_examined": False,
        "elapsed_seconds": round(time.perf_counter() - start, 2), "python": platform.python_version()}
    for name, table in tables.items(): table.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
    save_json(out / "summary.json", summary)
    result = {"data": data, "tables": tables, "summary": summary, "out": out}
    if make_figures:
        from .research_plots import plot_eda
        result["figures"] = plot_eda(result)
    return result
