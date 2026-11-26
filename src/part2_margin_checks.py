"""Round-margin summaries and a time-safe diagnostic of historical variation."""

from pathlib import Path

import numpy as np
import pandas as pd

from .part2_alternate import MARGIN_SUPPORT
from .research_data import classify_scores

BUCKETS = ("team2_clear", "team2_close", "overtime", "team1_close", "team1_clear")


def margin_buckets(margins):
    """Use regulation margins, where zero denotes reaching overtime."""
    values = np.asarray(margins)
    return np.digitize(values, [-4, 0, 1, 5])


def forecast_summary(forecast):
    """Expected final margin, predictive variance and readable score outcomes."""
    mean = forecast.final @ MARGIN_SUPPORT
    variance = np.sum(forecast.final * (MARGIN_SUPPORT - mean[:, None]) ** 2, axis=1)
    support_bucket = margin_buckets(MARGIN_SUPPORT)
    return pd.DataFrame(
        {
            "mean_margin": mean,
            "variance": variance,
            "team1_win": forecast.win,
            **{
                f"p_{name}": forecast.regulation[:, support_bucket == index].sum(axis=1)
                for index, name in enumerate(BUCKETS)
            },
        }
    )


def fixed_width_hits(probabilities, actual, radius=2):
    """Choose the highest-mass interval of the given width for each forecast."""
    actual = np.asarray(actual)
    if probabilities.shape != (len(actual), len(MARGIN_SUPPORT)) or radius < 0:
        raise ValueError(
            "Use one round-margin forecast per observation and a nonnegative radius"
        )
    membership = np.abs(MARGIN_SUPPORT[:, None] - MARGIN_SUPPORT) <= radius
    mass = probabilities @ membership
    highest = mass.max(axis=1)
    # Average over equally good windows rather than preferring one team.
    choices = np.isclose(mass, highest[:, None], rtol=0, atol=1e-12)
    hits = np.abs(actual[:, None] - MARGIN_SUPPORT) <= radius
    return (choices & hits).sum(axis=1) / choices.sum(axis=1), highest


def historical_form_residuals(archive, delay_hours=24, min_training_maps=100):
    """Predict historical margins using an older, monthly frozen form slope."""
    residuals = np.full(len(archive), np.nan)
    months = archive.series_start.dt.strftime("%Y-%m")
    delay = pd.Timedelta(hours=delay_hours)
    for month in months.unique():
        cutoff = pd.Timestamp(f"{month}-01", tz="UTC")
        training = archive.loc[
            (archive.series_start + delay < cutoff)
            & (archive.series_start >= cutoff - pd.Timedelta(days=365))
        ]
        if len(training) < min_training_maps:
            continue
        x = training.form_diff.to_numpy()
        denominator = x @ x
        if denominator <= 0:
            continue
        slope = (x @ training.margin.to_numpy()) / denominator
        current = months.eq(month)
        residuals[current] = (
            archive.loc[current, "margin"] - slope * archive.loc[current, "form_diff"]
        )
    return archive.assign(residual=residuals).dropna(subset="residual")


def _rolling_moments(history, times, days=180, delay_hours=24):
    order = history.sort_values("series_start")
    starts = pd.DatetimeIndex(order.series_start).as_unit("ns").asi8
    cutoffs = pd.DatetimeIndex(times).as_unit("ns").asi8
    lower = np.searchsorted(starts, cutoffs - pd.Timedelta(days=days).value)
    upper = np.searchsorted(starts, cutoffs - pd.Timedelta(hours=delay_hours).value)
    residuals = order.residual.to_numpy()
    sums = np.r_[0, np.cumsum(residuals)]
    squares = np.r_[0, np.cumsum(residuals**2)]
    return upper - lower, sums[upper] - sums[lower], squares[upper] - squares[lower]


def asof_volatility(
    residual_history, targets, days=180, delay_hours=24, pseudo_maps=20
):
    """Average two shrunken team residual variances, using only available history."""
    if (
        days * 24 < delay_hours
        or pseudo_maps <= 0
        or targets[["team1_key", "team2_key"]].isna().any().any()
    ):
        raise ValueError(
            "Use known team identities, a valid lookback and positive shrinkage"
        )
    history = residual_history
    n_pool, _, pool_squares = _rolling_moments(
        history, targets.series_start, days, delay_hours
    )
    # Pool both orientations of each result, so the overall residual mean is zero.
    prior = np.divide(
        pool_squares, n_pool, out=np.full(len(targets), np.nan), where=n_pool > 0
    )
    sides = pd.concat(
        [
            history[["team1_key", "series_start", "residual"]].rename(
                columns={"team1_key": "team_key"}
            ),
            history[["team2_key", "series_start", "residual"]]
            .rename(columns={"team2_key": "team_key"})
            .assign(residual=-history.residual),
        ],
        ignore_index=True,
    )
    by_team = dict(tuple(sides.groupby("team_key")))
    empty = sides.iloc[:0]
    values = []
    support = []
    for col in ("team1_key", "team2_key"):
        variance = np.empty(len(targets))
        counts = np.empty(len(targets), dtype=int)
        for team, positions in targets.groupby(col).indices.items():
            n, total, squares = _rolling_moments(
                by_team.get(team, empty),
                targets.iloc[positions].series_start,
                days,
                delay_hours,
            )
            centered_ss = np.maximum(0, squares - total**2 / np.maximum(n, 1))
            variance[positions] = (centered_ss + pseudo_maps * prior[positions]) / (
                np.maximum(n - 1, 0) + pseudo_maps
            )
            counts[positions] = n
        values.append(variance)
        support.append(counts)
    return pd.DataFrame(
        {
            "historical_volatility": np.sqrt((values[0] + values[1]) / 2),
            "minimum_team_history_maps": np.minimum(*support),
        },
        index=targets.index,
    )


def load_volatility_history(root, cutoff):
    """Join checked scores to the archived 24-hour pregame form snapshots."""
    folder = Path(root) / "data/prepared"
    maps = pd.read_csv(
        folder / "maps_clean.csv.gz",
        usecols=[
            "map_key",
            "series_start",
            "team1_key",
            "team2_key",
            "score1_game",
            "score2_game",
            "map_result_adjudicated",
        ],
    )
    maps.series_start = pd.to_datetime(maps.series_start, utc=True, format="ISO8601")
    maps = classify_scores(
        maps.loc[maps.series_start.lt(cutoff) & ~maps.map_result_adjudicated]
    )
    maps = maps.loc[maps.score_rule_valid].copy()
    context = pd.read_csv(
        folder / "historical_opponent_context.csv.gz",
        usecols=[
            "map_key",
            "team_key",
            "own_form_180_before_map",
            "opponent_form_180_before_map",
            "availability_delay_hours",
        ],
    )
    if not context.availability_delay_hours.eq(24).all():
        raise ValueError(
            "Volatility requires consistently timed archived form estimates"
        )
    joined = maps.merge(
        context,
        left_on=["map_key", "team1_key"],
        right_on=["map_key", "team_key"],
        how="left",
        validate="one_to_one",
    )
    joined["form_diff"] = (
        joined.own_form_180_before_map - joined.opponent_form_180_before_map
    )
    joined["margin"] = joined.score1_game - joined.score2_game
    if not np.isfinite(joined.form_diff).all():
        raise ValueError("Missing historical pregame form estimates")
    return historical_form_residuals(joined)
