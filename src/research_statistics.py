"""Cluster-aware descriptive statistics and deliberately gated exploratory tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups


def bootstrap_means(frame, group, value, cluster="series_id", replicates=2000, seed=20261116):
    d = frame.loc[frame[value].notna() & frame[group].notna()].copy()
    categories = sorted(d[group].unique())
    if not categories: return pd.DataFrame(columns=[group, "mean", "ci_low", "ci_high", "n"])
    gc, gids = pd.factorize(d[cluster], sort=True)
    cc = pd.Categorical(d[group], categories=categories).codes
    counts = np.zeros((len(gids), len(categories)))
    sums = np.zeros_like(counts)
    np.add.at(counts, (gc, cc), 1)
    np.add.at(sums, (gc, cc), d[value].to_numpy(float))
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, replicates, 200):
        weights = rng.multinomial(len(gids), np.ones(len(gids)) / len(gids),
                                 size=min(200, replicates - start))
        den, num = weights @ counts, weights @ sums
        samples.append(np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0))
    q = np.nanquantile(np.concatenate(samples), [.025, .975], axis=0)
    summary = d.groupby(group)[value].agg(mean="mean", median="median", n="size")
    summary["ci_low"], summary["ci_high"] = q
    summary["n_clusters"] = d.groupby(group)[cluster].nunique()
    summary.loc[summary.n_clusters.lt(2), ["ci_low", "ci_high"]] = np.nan
    summary["n_series"] = d.groupby(group).series_id.nunique() if "series_id" in d else np.nan
    return summary.reset_index()


def holm(rows):
    if not rows: return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["p_holm"] = np.nan
    ok = pd.to_numeric(d.p_raw, errors="coerce").notna()
    if ok.any(): d.loc[ok, "p_holm"] = multipletests(d.loc[ok, "p_raw"], method="holm")[1]
    return d


def map_tests(maps, min_events=20):
    """Common-support maps, event fixed effects, event-cluster covariance.

    A common recorded pool is useful for plots but has few event clusters.
    This combined sensitivity keeps only maps present in every recorded pool.
    """
    available = [{x.strip() for x in v.split(";")} for v in maps.maps_available.drop_duplicates()]
    common = sorted(set.intersection(*available))
    d = maps.loc[maps.map_name_clean.isin(common)].copy()
    reference = "Ancient" if "Ancient" in common else common[0]
    map_columns = [x for x in common if x != reference]
    X = pd.concat([pd.Series(1.0, index=d.index, name="intercept"),
                   pd.get_dummies(d.map_name_clean).reindex(columns=map_columns, fill_value=0).astype(float),
                   pd.get_dummies(d.tournament, drop_first=True, prefix="event").astype(float)], axis=1)
    groups = pd.factorize(d.tournament)[0]
    R = np.zeros((len(map_columns), X.shape[1]))
    R[:, 1:1 + len(map_columns)] = np.eye(len(map_columns))
    rows = []
    for value, family in [("round_margin", "map_margin"), ("overtime", "map_overtime")]:
        status = "exploratory_conditional_on_pool_metadata"
        if d.tournament.nunique() < min_events or np.linalg.matrix_rank(X) < X.shape[1]:
            rows.append({"family": family, "test": "global", "p_raw": np.nan,
                         "status": "insufficient_clusters_or_rank", "n": len(d), "events": d.tournament.nunique()})
            continue
        if value == "round_margin":
            fit = sm.OLS(d[value], X).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
            global_test = fit.wald_test(R, use_f=True, scalar=True)
        else:
            fit = sm.GLM(d[value], X, family=sm.families.Binomial()).fit(
                      cov_type="cluster", cov_kwds={"groups": groups})
            global_test = fit.wald_test(R, scalar=True)
        rows.append({"family": family, "test": "global", "estimate": np.nan,
                     "p_raw": float(global_test.pvalue), "n": len(d), "events": d.tournament.nunique(), "status": status})
        for name in map_columns:
            ci = fit.conf_int().loc[name]
            rows.append({"family": family, "test": name + " vs " + reference,
                         "estimate": float(fit.params[name]), "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
                         "p_raw": float(fit.pvalues[name]), "n": len(d), "events": d.tournament.nunique(), "status": status})
    combined = pd.DataFrame(rows)
    adjusted = [holm(x.to_dict("records")) for _, x in combined.groupby("family", sort=False)]
    return pd.concat(adjusted, ignore_index=True), common


def role_tests(players, metrics, roles, min_events=20):
    """Saturated mean comparisons, with player/event two-way clustering.

    These compare the observed retrospective label groups. They do not validate
    the annotations or identify causal effects of assigning a player a role.
    """
    rows = []
    for metric in metrics:
        d = players.loc[players.role_primary_plan.isin(roles) & players[metric].notna()].copy()
        X = pd.get_dummies(d.role_primary_plan).reindex(columns=roles, fill_value=0).astype(float)
        if d.tournament.nunique() < min_events or np.linalg.matrix_rank(X) < len(roles):
            rows.append({"metric": metric, "test": "global", "p_raw": np.nan, "status": "insufficient_support"})
            continue
        fit = sm.OLS(d[metric], X).fit()
        cov, _, _ = cov_cluster_2groups(fit, pd.factorize(d.player_id)[0], pd.factorize(d.tournament)[0])
        R = np.zeros((len(roles) - 1, len(roles)))
        for j in range(1, len(roles)): R[j - 1, 0], R[j - 1, j] = -1, 1
        contrast_cov = R @ cov @ R.T
        if np.linalg.eigvalsh(contrast_cov).min() <= 0:
            rows.append({"metric": metric, "test": "global", "p_raw": np.nan, "status": "nonpositive_cluster_covariance"})
            continue
        delta = R @ fit.params.to_numpy()
        statistic = float(delta @ np.linalg.solve(contrast_cov, delta))
        rows.append({"metric": metric, "test": "global", "estimate": np.nan,
                     "p_raw": float(stats.chi2.sf(statistic, len(roles) - 1)),
                     "events": d.tournament.nunique(), "players": d.player_id.nunique(),
                     "status": "exploratory_retrospective_labels"})
        contrasts = {"IGL vs other roles": np.array([-1 / 4, -1 / 4, 1, -1 / 4, -1 / 4]),
                     "Support vs other roles": np.array([-1 / 4, -1 / 4, -1 / 4, 1, -1 / 4])}
        # Only the planned support APR contrast is tested; avoid expanding the family after seeing results.
        for name, weights in contrasts.items():
            if name.startswith("Support") and metric != "metric_apr": continue
            variance = float(weights @ cov @ weights)
            if variance <= 0: continue
            estimate = float(weights @ fit.params)
            se = np.sqrt(variance)
            dof = min(d.player_id.nunique(), d.tournament.nunique()) - 1
            critical = stats.t.ppf(.975, dof)
            rows.append({"metric": metric, "test": name, "estimate": estimate,
                         "ci_low": estimate - critical * se, "ci_high": estimate + critical * se,
                         "p_raw": float(2 * stats.t.sf(abs(estimate / se), dof)),
                         "events": d.tournament.nunique(), "players": d.player_id.nunique(),
                         "status": "exploratory_retrospective_labels"})
    return holm(rows)


def role_mean_intervals(players, metric, roles):
    """Intervals for observed group means with the player/event covariance."""
    d = players.loc[players.role_primary_plan.isin(roles) & players[metric].notna()]
    X = pd.get_dummies(d.role_primary_plan).reindex(columns=roles, fill_value=0).astype(float)
    fitted = sm.OLS(d[metric], X).fit()
    covariance, _, _ = cov_cluster_2groups(fitted, pd.factorize(d.player_id)[0], pd.factorize(d.tournament)[0])
    degrees = min(d.player_id.nunique(), d.tournament.nunique()) - 1
    critical = stats.t.ppf(.975, degrees)
    rows = []
    for j, role in enumerate(roles):
        variance = covariance[j, j]
        se = np.sqrt(variance) if variance > 0 else np.nan
        rows.append({"role_primary_plan": role, "ci_low": fitted.params[role] - critical * se,
                     "ci_high": fitted.params[role] + critical * se,
                     "interval_method": "two_way_player_event_cluster_t"})
    return pd.DataFrame(rows)
