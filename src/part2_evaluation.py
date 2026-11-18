"""Development-only probability evaluation for Part 2."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

EPSILON = 1e-15


def _probability_arrays(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Labels and probabilities must be nonempty aligned vectors.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
    return y, p


def _loss(y, p, epsilon=EPSILON):
    p = np.clip(p, epsilon, 1 - epsilon)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def probability_metrics(y, p, weights=None, epsilon=EPSILON):
    """Calculate map metrics with optional nonnegative observation weights."""
    y, p = _probability_arrays(y, p)
    if not np.finfo(float).eps / 2 <= epsilon < 0.5:
        raise ValueError("epsilon must keep both clipping bounds strictly inside (0, 1).")
    if weights is None:
        weights = np.ones(len(y))
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != y.shape
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isfinite(weights.sum())
        or weights.sum() <= 0
    ):
        raise ValueError("Weights must be finite and nonnegative with positive finite total.")
    supported = weights > 0
    auc = np.nan
    if np.unique(y[supported]).size == 2:
        auc = roc_auc_score(y, p, sample_weight=weights)
    return {
        "log_loss": float(np.average(_loss(y, p, epsilon), weights=weights)),
        "brier": float(np.average((p - y) ** 2, weights=weights)),
        "auc": float(auc),
        "accuracy": float(np.average((p >= 0.5) == y, weights=weights)),
        "n": len(y),
    }


def _groups(frame, columns):
    available = [column for column in columns if column in frame]
    if not available:
        yield {}, frame
        return
    grouper = available[0] if len(available) == 1 else available
    for keys, group in frame.groupby(grouper, sort=False, dropna=False, observed=True):
        if len(available) == 1:
            keys = (keys,)
        yield dict(zip(available, keys)), group


def evaluate_predictions(predictions):
    """Summarize raw and published probabilities using both estimands."""
    rows = []
    for keys, group in _groups(predictions, ["method", "fold", "variant"]):
        if group.empty:
            continue
        if group["series_id"].isna().any():
            raise ValueError("Series IDs are required for series-equal evaluation.")
        series_weights = 1 / group.groupby("series_id")["series_id"].transform("size")
        for column in ("q", "p"):
            if column not in group and column == "q":
                continue
            swapped = f"{column}_swapped"
            gap = (group[column] + group[swapped] - 1).abs() if swapped in group else None
            for scheme, weights in (("map_equal", None), ("series_equal", series_weights)):
                mean = np.average(gap, weights=weights) if gap is not None else np.nan
                rows.append(
                    {
                        **keys,
                        "weight_scheme": scheme,
                        "probability": column,
                        **probability_metrics(group["y"], group[column], weights),
                        "symmetry_gap_mean": float(mean),
                        "symmetry_gap_max": float(gap.max()) if gap is not None else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _cluster_ids(reference):
    series = reference["series_id"]
    if series.isna().any():
        raise ValueError("Series IDs are required for paired evaluation.")
    time = pd.to_datetime(reference["series_start"], utc=True, format="ISO8601", errors="raise")
    if time.isna().any():
        raise ValueError("Series starts are required for calendar blocks.")
    if time.groupby(series).nunique().gt(1).any():
        raise ValueError("Each series must have one series start across all its maps.")
    # Fixed 14-day UTC intervals anchored at 1970-01-01.
    block = (time - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(days=14)
    event = reference["event_id"] if "event_id" in reference else pd.Series(pd.NA, index=reference.index)
    if event.groupby(series).nunique().gt(1).any():
        raise ValueError("Each series must have one event ID across all its maps.")
    return {"series": series, "calendar_14d": block, "event": event}


def _cluster_intervals(differences, labels, replicates, seed):
    count = labels.nunique()
    unavailable = np.full(differences.shape[1], np.nan)
    if labels.isna().any():
        return count, unavailable, unavailable, "missing_cluster_ids"
    if count < 2:
        return count, unavailable, unavailable, "insufficient_clusters"
    ids, _ = pd.factorize(labels)
    sizes = np.bincount(ids)
    sums = np.zeros((count, differences.shape[1]))
    np.add.at(sums, ids, differences)
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, differences.shape[1]))
    for start in range(0, replicates, 128):
        stop = min(start + 128, replicates)
        multiplicities = rng.multinomial(count, np.full(count, 1 / count), size=stop - start)
        draws[start:stop] = (multiplicities @ sums) / (multiplicities @ sizes)[:, None]
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return count, lower, upper, "ok"


def _pair_cohort(frame, keys, label):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{label} must have one prediction per complete map/fold key.")
    return frame.set_index(keys).sort_index()


def paired_loss_intervals(predictions, reference="ridge", replicates=2000, seed=20261112):
    """Bootstrap descriptive paired map-mean log-loss differences in three cluster schemes."""
    if replicates < 1:
        raise ValueError("replicates must be positive.")
    rows = []
    refs = predictions.loc[predictions["method"].eq(reference)]
    if refs.empty:
        raise ValueError(f"Reference method {reference!r} is missing.")
    keys = ["map_key"] + (["fold"] if "fold" in predictions else [])
    for variant, group in _groups(predictions, ["variant"]):
        methods = group.loc[~group["method"].eq(reference)]
        if methods.empty:
            continue
        local_reference = group.loc[group["method"].eq(reference)]
        ref = _pair_cohort(refs if local_reference.empty else local_reference, keys, reference)
        ref_loss = _loss(*_probability_arrays(ref["y"], ref["p"]))
        method_names, differences = [], []
        for method, candidate in methods.groupby("method", sort=False, observed=True):
            candidate = _pair_cohort(candidate, keys, method)
            if not candidate.index.equals(ref.index):
                raise ValueError(f"Map/fold cohort mismatch for {method!r} versus {reference!r}.")
            for column in ("y", "series_id", "series_start", "event_id"):
                if column in ref and not candidate[column].equals(ref[column]):
                    raise ValueError(f"Conflicting paired {column} for {method!r} versus {reference!r}.")
            differences.append(_loss(*_probability_arrays(candidate["y"], candidate["p"])) - ref_loss)
            method_names.append(method)
        differences = np.stack(differences, axis=1)
        mean = differences.mean(axis=0)
        for cluster, labels in _cluster_ids(ref).items():
            count, lower, upper, status = _cluster_intervals(differences, labels, replicates, seed)
            for i, method in enumerate(method_names):
                rows.append(
                    {
                        **variant,
                        "method": method,
                        "reference": reference,
                        "cluster": cluster,
                        "n": len(ref),
                        "clusters": count,
                        "mean_difference": mean[i],
                        "ci_low": lower[i],
                        "ci_high": upper[i],
                        "status": status,
                    }
                )
    return pd.DataFrame(rows)


def _calibration_fit(y, p, series):
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning
    import warnings

    clusters = series.nunique()
    estimates = {
        "intercept": np.nan,
        "intercept_se": np.nan,
        "slope": np.nan,
        "slope_se": np.nan,
        "n": len(y),
        "clusters": clusters,
        "status": "insufficient_support",
    }
    if series.isna().any() or clusters < 10 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return estimates
    x = sm.add_constant(logit(np.clip(p, EPSILON, 1 - EPSILON)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationWarning)
            fit = sm.GLM(y, x, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": series}
            )
    except (ValueError, np.linalg.LinAlgError, PerfectSeparationError, PerfectSeparationWarning):
        estimates["status"] = "fit_unavailable"
        return estimates
    if not fit.converged or not np.isfinite(np.r_[fit.params, fit.bse]).all():
        estimates["status"] = "fit_unavailable"
        return estimates
    estimates.update(
        intercept=fit.params[0],
        intercept_se=fit.bse[0],
        slope=fit.params[1],
        slope_se=fit.bse[1],
        status="ok",
    )
    return estimates


def calibration_diagnostics(predictions, bins=6):
    """Return fixed-bin reliability rows and series-clustered calibration diagnostics."""
    if bins < 1:
        raise ValueError("bins must be positive.")
    edges = np.linspace(0, 1, bins + 1)
    reliability, fits = [], []
    for keys, group in _groups(predictions, ["method", "fold", "variant"]):
        if group.empty:
            continue
        y, p = _probability_arrays(group["y"], group["p"])
        fits.append({**keys, **_calibration_fit(y, p, group["series_id"])})
        bin_index = np.searchsorted(edges[1:-1], p, side="right")
        for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            selected = bin_index == i
            count = int(selected.sum())
            observed = float(y[selected].mean()) if count else np.nan
            series = group.loc[selected, "series_id"]
            n_series = series.nunique()
            lower = upper = np.nan
            if n_series >= 10 and not series.isna().any() and 0 < observed < 1:
                cluster_residuals = (
                    pd.Series(y[selected] - observed, index=series.to_numpy()).groupby(level=0).sum()
                )
                standard_error = (
                    np.sqrt(n_series / (n_series - 1) * (cluster_residuals**2).sum()) / count
                )
                lower, upper = np.clip(observed + np.array([-1.96, 1.96]) * standard_error, 0, 1)
            reliability.append(
                {
                    **keys,
                    "bin": i,
                    "bin_left": left,
                    "bin_right": right,
                    "n": count,
                    "mean_p": float(p[selected].mean()) if count else np.nan,
                    "observed_y": observed,
                    "series": n_series,
                    "ci_low": lower,
                    "ci_high": upper,
                }
            )
    return pd.DataFrame(reliability), pd.DataFrame(fits)


def apply_temperature(p, temperature):
    """Apply an intercept-free temperature transform to probabilities."""
    probabilities = np.asarray(p, dtype=float)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Expected finite probabilities in [0, 1].")
    # Evaluate each complementary pair from its larger probability so rounding
    # near the endpoints cannot give the pair two different logit magnitudes.
    larger = np.maximum(probabilities, 1 - probabilities)
    smaller_tempered = expit(-logit(larger) / temperature)
    return np.where(probabilities < 0.5, smaller_tempered, 1 - smaller_tempered)


def fit_temperature(y, p):
    """Fit an intercept-free temperature to the supplied calibration sample."""
    y, p = _probability_arrays(y, p)
    before = float(_loss(y, p).mean())
    if np.unique(y).size < 2 or (p == 0.5).all():
        return {
            "temperature": 1.0,
            "status": "insufficient_support",
            "n": len(y),
            "log_loss_before": before,
            "log_loss_after": before,
        }

    # Compute the same clipped loss throughout optimization and reporting.
    def objective(log_temperature):
        return float(_loss(y, apply_temperature(p, np.exp(log_temperature))).mean())

    result = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20)), method="bounded")
    temperature = float(np.exp(result.x)) if result.success and result.fun <= before else 1.0
    return {
        "temperature": temperature,
        "status": "ok" if result.success else "optimization_failed",
        "n": len(y),
        "log_loss_before": before,
        "log_loss_after": objective(np.log(temperature)),
    }
