"""Small, explicit alternatives to the Part II estimator search."""

from dataclasses import dataclass
from typing import Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .features import METRICS
from .part2_evaluation import EPSILON
from .research_data import classify_scores


@dataclass
class DifferenceLogit:
    """Unpenalized logistic using the original historical team rates.

    Scales condition the optimizer. The model has an intercept of zero and
    its reported coefficients multiply differences in the original units.
    """

    players: bool = True
    form: bool = False

    def _design(self, frame):
        columns = {}
        if self.players:
            for metric in METRICS:
                columns[metric] = frame[f"team1_{metric}"] - frame[f"team2_{metric}"]
        if self.form:
            columns["form"] = frame["form_diff"]
        if not columns:
            raise ValueError("Use at least one group of predictors")
        return pd.DataFrame(columns, index=frame.index)

    def fit(self, train):
        design = self._design(train)
        x = design.to_numpy(float)
        label = train.y.to_numpy()
        if not np.isfinite(x).all():
            raise ValueError("The released historical predictors must be finite")
        if set(label) != {0, 1}:
            raise ValueError("The training prefix needs both outcomes")
        # RMS is the standard deviation of the signed differences and their
        # negatives taken together. Scaling preserves x(swapped) = -x.
        self.scale_ = pd.Series(np.sqrt(np.mean(x**2, axis=0)), index=design.columns)
        active = self.scale_.gt(0)
        self.coef_ = pd.Series(0.0, index=design.columns)
        if active.any():
            scaled = design.loc[:, active] / self.scale_[active]
            estimator = LogisticRegression(
                C=np.inf,
                fit_intercept=False,
                solver="lbfgs",
                tol=1e-9,
                max_iter=2000,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                estimator.fit(scaled, label)
            self.coef_.loc[active] = estimator.coef_[0] / self.scale_[active].to_numpy()
        return self

    def predict(self, rows):
        design = self._design(rows)
        if not np.isfinite(design.to_numpy(float)).all():
            raise ValueError("The released historical predictors must be finite")
        return expit(design.to_numpy(float) @ self.coef_.to_numpy())

    def state(self):
        return {
            "intercept": 0.0,
            "penalty": None,
            "training_rms": self.scale_.to_dict(),
            "coefficient_per_raw_unit": self.coef_.to_dict(),
        }


MARGIN_SUPPORT = np.arange(-13, 14)
REGULATION_MAGNITUDES = np.arange(2, 14)
OVERTIME_MAGNITUDES = np.arange(2, 5)


def score_outcomes(frame):
    """Construct explicit regulation and final outcomes from checked MR12 scores."""
    scores = frame[["score1_game", "score2_game"]].to_numpy(float)
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores % 1):
        raise ValueError("Map scores must be nonnegative integers")
    classified = classify_scores(frame)
    if not classified.score_rule_valid.all():
        raise ValueError("Nonstandard or adjudicated scores need verification before MR12 modeling")
    overtime = classified.overtime.to_numpy(bool)
    # Source scoreboard sides can be reversed relative to the prediction sides.
    if "flip_from_source" in frame:
        orientation = np.where(frame.flip_from_source.to_numpy(bool), -1, 1)
    else:
        orientation = 1
    final_margin = ((scores[:, 0] - scores[:, 1]) * orientation).astype(int)
    if "y" in frame and not np.array_equal(final_margin > 0, frame.y.to_numpy()):
        raise ValueError("Score orientation and canonical winner label disagree")
    return pd.DataFrame(
        {
            "overtime": overtime,
            "overtime_blocks": classified.ot_blocks.fillna(0).to_numpy(int),
            "regulation_margin": np.where(overtime, 0, final_margin),
            "final_round_margin": final_margin,
        },
        index=frame.index,
    )


@dataclass
class ScoreForecast:
    overtime: np.ndarray
    regulation_win: np.ndarray
    regulation: np.ndarray
    final: np.ndarray
    overtime_block_finish: float
    overtime_magnitude: np.ndarray

    @property
    def win(self):
        # Algebraically equal to the positive final-margin mass. This form
        # preserves exact 0.5 ties even when the discrete masses round differently.
        return 0.5 + (1 - self.overtime) * (self.regulation_win - 0.5)


class OvertimeMarginBaseline:
    """Model ties in regulation, a regulation winner, and margin magnitude.

    The limited overtime branch pools its magnitude distribution and uses a
    neutral 50% winner probability conditional on going to overtime.
    """

    def __init__(self, conditional=True, players=True, shrinkage=50.0):
        if not np.isfinite(shrinkage) or shrinkage <= 0:
            raise ValueError("Shrinkage must be positive")
        self.conditional = conditional
        self.players = players
        self.shrinkage = shrinkage

    @staticmethod
    def _counts(margins, support):
        return np.array([(np.abs(margins) == value).sum() for value in support], dtype=float)

    @staticmethod
    def _form_gap(rows):
        values = np.abs(rows.form_diff.to_numpy(float))
        if not np.isfinite(values).all():
            raise ValueError("This baseline needs finite historical form differences")
        return values

    def fit(self, train):
        if train.empty:
            raise ValueError("Fit the margin baseline on a nonempty training prefix")
        overtime = train.overtime.to_numpy(bool)
        regulation = train.loc[~overtime]
        reg_count = self._counts(regulation.regulation_margin, REGULATION_MAGNITUDES)
        ot_count = self._counts(train.loc[overtime, "final_round_margin"], OVERTIME_MAGNITUDES)
        if reg_count.sum() != len(regulation) or ot_count.sum() != overtime.sum():
            raise ValueError("Unsupported regulation or overtime margin")
        self.pooled_ot_ = (overtime.sum() + 1) / (len(train) + 2)
        blocks = train.overtime_blocks.to_numpy()
        if not np.array_equal(blocks > 0, overtime) or (blocks < 0).any():
            raise ValueError("Overtime block counts must match the overtime labels")
        # Each overtime map contributes one deciding block and zero or more
        # tied blocks. The Beta(1,1) smoothing leaves support for longer maps.
        self.ot_block_finish_ = (overtime.sum() + 1) / (blocks.sum() + 2)
        reg_pool = (reg_count + 1) / (reg_count.sum() + len(reg_count))
        self.ot_magnitude_ = (ot_count + 1) / (ot_count.sum() + len(ot_count))
        self.cuts_ = np.array([], dtype=float)
        if self.conditional:
            gap = self._form_gap(train)
            cuts = np.unique(np.quantile(gap, [1 / 3, 2 / 3]))
            self.cuts_ = cuts[(cuts > gap.min()) & (cuts < gap.max())]
            bins = np.searchsorted(self.cuts_, gap, side="right")
            self.regulation_logit_ = DifferenceLogit(players=self.players, form=True).fit(regulation)
        else:
            bins = np.zeros(len(train), dtype=int)
        self.bin_rates_, self.bin_magnitudes_, self.bin_counts_ = [], [], []
        for b in range(len(self.cuts_) + 1):
            selected = bins == b
            n, n_ot = int(selected.sum()), int((selected & overtime).sum())
            magnitudes = self._counts(
                train.loc[selected & ~overtime, "regulation_margin"],
                REGULATION_MAGNITUDES,
            )
            weight = self.shrinkage
            if self.conditional:
                rate = (n_ot + weight * self.pooled_ot_) / (n + weight)
                pmf = (magnitudes + weight * reg_pool) / (n - n_ot + weight)
            else:
                rate, pmf = self.pooled_ot_, reg_pool
            self.bin_rates_.append(rate)
            self.bin_magnitudes_.append(pmf)
            self.bin_counts_.append({"maps": n, "overtime_maps": n_ot})
        return self

    def predict(self, rows):
        n = len(rows)
        if self.conditional:
            bins = np.searchsorted(self.cuts_, self._form_gap(rows), side="right")
            win_reg = self.regulation_logit_.predict(rows)
        else:
            bins, win_reg = np.zeros(n, dtype=int), np.full(n, 0.5)
        overtime = np.asarray(self.bin_rates_)[bins]
        magnitude = np.asarray(self.bin_magnitudes_)[bins]
        reg = np.zeros((n, len(MARGIN_SUPPORT)))
        zero = int(np.flatnonzero(MARGIN_SUPPORT == 0)[0])
        mass = (1 - overtime)[:, None] * magnitude
        reg[:, zero] = overtime
        reg[:, zero + REGULATION_MAGNITUDES] = win_reg[:, None] * mass
        reg[:, zero - REGULATION_MAGNITUDES] = (1 - win_reg)[:, None] * mass
        final = reg.copy()
        final[:, zero] = 0
        ot_mass = 0.5 * overtime[:, None] * self.ot_magnitude_
        final[:, zero + OVERTIME_MAGNITUDES] += ot_mass
        final[:, zero - OVERTIME_MAGNITUDES] += ot_mass
        return ScoreForecast(overtime, win_reg, reg, final, self.ot_block_finish_, self.ot_magnitude_)

    def state(self):
        return {
            "conditional": self.conditional,
            "shrinkage": self.shrinkage if self.conditional else None,
            "abs_form_training_cutpoints": self.cuts_.tolist(),
            "bin_counts": self.bin_counts_,
            "bin_overtime_rates": self.bin_rates_,
            "bin_regulation_magnitude_probabilities": [m.tolist() for m in self.bin_magnitudes_],
            "pooled_overtime_magnitude_probabilities": self.ot_magnitude_.tolist(),
            "pooled_overtime_block_finish_probability": self.ot_block_finish_,
            "overtime_team1_win_probability": 0.5,
            "regulation_winner": self.regulation_logit_.state() if self.conditional else None,
        }


def _discrete_losses(candidate_masses, observed_mass, eligible_for_mode=True):
    maximum = candidate_masses.max(axis=1)
    tied = np.isclose(candidate_masses, maximum[:, None], rtol=0, atol=1e-12)
    hit = np.isclose(observed_mass, maximum, rtol=0, atol=1e-12) & eligible_for_mode
    return {"accuracy": hit / tied.sum(axis=1), "log_loss": -np.log(np.clip(observed_mass, EPSILON, 1))}


def margin_losses(probabilities, observed):
    """Point and probabilistic losses for integer round differences."""
    observed = np.asarray(observed)
    if not np.isin(observed, MARGIN_SUPPORT).all() or probabilities.shape != (
        len(observed),
        len(MARGIN_SUPPORT),
    ):
        raise ValueError("Margins and predictions must be aligned on the complete round support")
    observed_mass = probabilities[np.arange(len(observed)), observed.astype(int) - MARGIN_SUPPORT[0]]
    cdf = np.cumsum(probabilities, axis=1)
    # If .5 falls exactly on a plateau, use the midpoint of the median interval.
    lower = np.argmax(cdf >= 0.5 - 1e-12, axis=1)
    upper = np.argmax(cdf > 0.5 + 1e-12, axis=1)
    median = (MARGIN_SUPPORT[lower] + MARGIN_SUPPORT[upper]) / 2
    actual_cdf = observed[:, None] <= MARGIN_SUPPORT
    return {
        "median_prediction": median,
        "absolute_error": np.abs(observed - median),
        "crps": np.sum((cdf[:, :-1] - actual_cdf[:, :-1]) ** 2, axis=1),
        **_discrete_losses(probabilities, observed_mass),
    }


@dataclass
class MarginPredictionInterval:
    level: float
    lower: np.ndarray
    upper: np.ndarray
    model_mass: np.ndarray

    def score(self, observed):
        observed = np.asarray(observed)
        if observed.shape != self.lower.shape or not np.isin(observed, MARGIN_SUPPORT).all():
            raise ValueError("Supply one valid observed round margin per interval")
        below = np.maximum(0, self.lower - observed)
        above = np.maximum(0, observed - self.upper)
        width = self.upper - self.lower
        return {
            "covered": (below == 0) & (above == 0),
            "below": below > 0,
            "above": above > 0,
            "width": width,
            "interval_score": width + (2 / (1 - self.level)) * (below + above),
        }


def margin_prediction_intervals(probabilities, level=0.95):
    """Central integer intervals from a stored predictive distribution."""
    values = np.asarray(probabilities, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != len(MARGIN_SUPPORT)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected normalized probabilities on the signed round support")
    if not 0 < level < 1:
        raise ValueError("The interval level must be strictly between zero and one")
    tail = (1 - level) / 2
    # Quantiles from opposite tails retain boundary atoms at equality, so
    # reversing the teams reverses the interval without a tie-breaking bias.
    threshold = tail * (1 - 1e-12)
    low = np.argmax(np.cumsum(values, axis=1) >= threshold, axis=1)
    high = (
        len(MARGIN_SUPPORT)
        - 1
        - np.argmax(
            np.cumsum(values[:, ::-1], axis=1) >= threshold,
            axis=1,
        )
    )
    lower, upper = MARGIN_SUPPORT[low], MARGIN_SUPPORT[high]
    inside = (MARGIN_SUPPORT >= lower[:, None]) & (MARGIN_SUPPORT <= upper[:, None])
    return MarginPredictionInterval(level, lower, upper, np.sum(values * inside, axis=1))


def exact_score_losses(forecast, observed):
    """Score exact scoreboards using the signed margin and the OT block count.

    Given OT, the number of blocks is geometric with a training-only pooled
    parameter and is independent of the decisive block's margin and winner.
    Each subsequent block count has smaller mass, so block 1 suffices when
    finding the most likely individual overtime scoreboards.
    """
    blocks = observed.overtime_blocks.to_numpy(int)
    margin = observed.final_round_margin.to_numpy(int)
    row = np.arange(len(observed))
    actual = forecast.regulation[row, margin - MARGIN_SUPPORT[0]].copy()
    overtime = blocks > 0
    finish = forecast.overtime_block_finish
    first = 0.5 * forecast.overtime[:, None] * finish * forecast.overtime_magnitude
    actual[overtime] = first[overtime, np.abs(margin[overtime]) - OVERTIME_MAGNITUDES[0]] * (
        1 - finish
    ) ** (blocks[overtime] - 1)
    regulation_scoreboards = forecast.regulation[:, np.abs(MARGIN_SUPPORT) >= 2]
    modal_candidates = np.concatenate([regulation_scoreboards, first, first], axis=1)
    return _discrete_losses(modal_candidates, actual, eligible_for_mode=blocks <= 1)


def bo3_probabilities(
    map_win_probabilities: Sequence[float | None],
    observed: Sequence[int] = (),
    update_strength: float = 0.0,
):
    """Exact result tree given caller-provided ordered maps and finished results.

    The zero update is a frozen map-probability reference. A nonzero update
    multiplies the prior-map win residual in the logit; it must be supplied
    by the caller, e.g. from a separate verified-order training study.
    """
    prior, observed = tuple(map_win_probabilities), tuple(observed)
    if len(prior) != 3 or any(p is not None and (not np.isfinite(p) or not 0 <= p <= 1) for p in prior):
        raise ValueError("Supply three ordered probabilities in [0, 1] or None for unknown maps")
    if len(observed) > 3 or any(y not in (0, 1) for y in observed):
        raise ValueError("Use 1 for a Team 1 win and 0 for a loss, in observed order")
    for end in range(len(observed)):
        if max(sum(observed[:end]), end - sum(observed[:end])) == 2:
            raise ValueError("An observed map follows an already completed series")
    if not np.isfinite(update_strength):
        raise ValueError("Update strength must be finite")
    results = {"team1_2_0": 0.0, "team1_2_1": 0.0, "team2_2_0": 0.0, "team2_2_1": 0.0}

    def integrate(path, weight):
        wins, losses = sum(path), len(path) - sum(path)
        if wins == 2 or losses == 2:
            winner, other = (1, losses) if wins == 2 else (2, wins)
            results[f"team{winner}_2_{other}"] += weight
            return
        p = prior[len(path)]
        if p is None:
            raise ValueError("A remaining map can be reached and its probability is unavailable")
        if update_strength and path:
            if any(value is None for value in prior[: len(path)]):
                raise ValueError("A residual update requires the earlier map probabilities")
            residual = sum(y - earlier_p for y, earlier_p in zip(path, prior))
            p = expit(logit(p) + update_strength * residual)
        if p > 0:
            integrate((*path, 1), weight * p)
        if p < 1:
            integrate((*path, 0), weight * (1 - p))

    integrate(observed, 1.0)
    return {**results, "team1_series_win": results["team1_2_0"] + results["team1_2_1"]}
