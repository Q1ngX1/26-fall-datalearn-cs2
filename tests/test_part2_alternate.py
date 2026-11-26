"""Contracts for the lightweight model baselines and BO3 probability tree."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from src.part2_alternate import (
    DifferenceLogit,
    MARGIN_SUPPORT,
    OvertimeMarginBaseline,
    ScoreForecast,
    bo3_probabilities,
    exact_score_losses,
    margin_losses,
    margin_prediction_intervals,
    score_outcomes,
)
from src.part2_pipeline import synthetic_fixture
from src.part2_protocol import swap


class AlternateBaselineTests(unittest.TestCase):
    def test_difference_logit_preserves_units_and_swaps_exactly(self):
        rows = synthetic_fixture()
        train, validation = rows.iloc[:180], rows.iloc[180:]
        fitted = DifferenceLogit(form=True).fit(train)
        features = [
            validation[f"team1_{metric}"] - validation[f"team2_{metric}"]
            for metric in ("kd", "apr", "kast", "adr")
        ] + [validation.form_diff]
        raw = np.column_stack(features)
        np.testing.assert_allclose(fitted.predict(validation), expit(raw @ fitted.coef_))
        np.testing.assert_allclose(fitted.predict(swap(validation)) + fitted.predict(validation), 1)
        # Prediction accepts feature-only rows.
        np.testing.assert_array_equal(
            fitted.predict(validation.drop(columns="y")), fitted.predict(validation)
        )

    def test_regulation_margin_distinguishes_same_final_margin(self):
        scores = pd.DataFrame(
            {
                "score1_game": [13, 16, 19, 10],
                "score2_game": [11, 14, 15, 13],
                "flip_from_source": [False, False, True, True],
                "y": [1, 1, 0, 1],
            }
        )
        labels = score_outcomes(scores)
        self.assertEqual(labels.overtime.tolist(), [False, True, True, False])
        self.assertEqual(labels.overtime_blocks.tolist(), [0, 1, 2, 0])
        self.assertEqual(labels.regulation_margin.tolist(), [2, 0, 0, 3])
        self.assertEqual(labels.final_round_margin.tolist(), [2, 2, -4, 3])
        with self.assertRaisesRegex(ValueError, "Nonstandard"):
            score_outcomes(pd.DataFrame({"score1_game": [13], "score2_game": [12]}))
        with self.assertRaisesRegex(ValueError, "orientation"):
            score_outcomes(scores.assign(y=1))

    def test_overtime_mixture_is_a_probability_distribution_and_swaps(self):
        rows = synthetic_fixture()
        rng = np.random.default_rng(12)
        overtime = rng.random(len(rows)) < 0.15
        sign = np.where(rows.y.eq(1), 1, -1)
        rows["overtime"] = overtime
        rows["overtime_blocks"] = overtime.astype(int)
        rows["regulation_margin"] = np.where(overtime, 0, sign * rng.integers(2, 14, len(rows)))
        rows["final_round_margin"] = np.where(overtime, sign * 2, rows.regulation_margin)
        train, valid = (
            rows.iloc[:180],
            rows.iloc[180:].drop(
                columns=[
                    "y",
                    "overtime",
                    "regulation_margin",
                    "final_round_margin",
                ]
            ),
        )
        fitted = OvertimeMarginBaseline().fit(train)
        predictions = fitted.predict(valid)
        for pmf in (predictions.regulation, predictions.final):
            np.testing.assert_allclose(pmf.sum(axis=1), 1)
            self.assertTrue((pmf >= 0).all())
        zero = MARGIN_SUPPORT == 0
        np.testing.assert_allclose(predictions.regulation[:, zero].ravel(), predictions.overtime)
        np.testing.assert_allclose(predictions.final[:, zero], 0)
        np.testing.assert_allclose(predictions.win, predictions.final[:, MARGIN_SUPPORT > 0].sum(axis=1))
        swapped = fitted.predict(swap(valid))
        np.testing.assert_allclose(swapped.regulation, predictions.regulation[:, ::-1])
        np.testing.assert_allclose(swapped.final, predictions.final[:, ::-1])
        np.testing.assert_allclose(swapped.win + predictions.win, 1)
        prior = OvertimeMarginBaseline(conditional=False).fit(train).predict(valid)
        np.testing.assert_array_equal(prior.win, np.full(len(valid), 0.5))

    def test_margin_scores_respect_the_median_and_round_distances(self):
        pmf = np.zeros((1, len(MARGIN_SUPPORT)))
        pmf[0, MARGIN_SUPPORT == 2] = 1
        result = margin_losses(pmf, [-2])
        self.assertEqual(result["median_prediction"][0], 2)
        self.assertEqual(result["absolute_error"][0], 4)
        self.assertEqual(result["crps"][0], 4)
        self.assertEqual(result["accuracy"][0], 0)

    def test_margin_mode_ties_are_counted_without_favoring_a_side(self):
        pmf = np.zeros((2, len(MARGIN_SUPPORT)))
        pmf[:, MARGIN_SUPPORT == 2] = 0.5
        pmf[:, MARGIN_SUPPORT == -2] = 0.5
        result = margin_losses(pmf, [2, -2])
        np.testing.assert_array_equal(result["accuracy"], [0.5, 0.5])
        np.testing.assert_allclose(result["log_loss"], np.log(2))

    def test_prediction_interval_uses_distribution_tails_and_penalizes_misses(self):
        pmf = np.zeros((2, len(MARGIN_SUPPORT)))
        for outcome, mass in [(-10, 0.02), (-7, 0.03), (0, 0.90), (4, 0.03), (7, 0.02)]:
            pmf[:, MARGIN_SUPPORT == outcome] = mass
        interval = margin_prediction_intervals(pmf)
        np.testing.assert_array_equal(interval.lower, [-7, -7])
        np.testing.assert_array_equal(interval.upper, [4, 4])
        np.testing.assert_allclose(interval.model_mass, 0.96)
        scores = interval.score([4, -10])
        np.testing.assert_array_equal(scores["covered"], [True, False])
        np.testing.assert_allclose(scores["interval_score"], [11, 131])

    def test_interval_retains_discrete_boundary_mass_symmetrically(self):
        pmf = np.zeros((1, len(MARGIN_SUPPORT)))
        for outcome, mass in [(-3, 0.025), (2, 0.95), (9, 0.025)]:
            pmf[:, MARGIN_SUPPORT == outcome] = mass
        original = margin_prediction_intervals(pmf)
        swapped = margin_prediction_intervals(pmf[:, ::-1])
        np.testing.assert_array_equal(original.lower, [-3])
        np.testing.assert_array_equal(original.upper, [9])
        np.testing.assert_array_equal(swapped.lower, -original.upper)
        np.testing.assert_array_equal(swapped.upper, -original.lower)

    def test_exact_scores_distinguish_regulation_and_multiple_overtime_blocks(self):
        reg = np.zeros((3, len(MARGIN_SUPPORT)))
        reg[:, MARGIN_SUPPORT == 2] = 0.45
        reg[:, MARGIN_SUPPORT == -2] = 0.30
        reg[:, MARGIN_SUPPORT == 0] = 0.25
        final = reg.copy()
        final[:, MARGIN_SUPPORT == 0] = 0
        final[:, np.abs(MARGIN_SUPPORT) == 2] += 0.125
        forecast = ScoreForecast(
            np.full(3, 0.25), np.full(3, 0.60), reg, final, 0.8, np.array([1, 0, 0])
        )
        observed = score_outcomes(
            pd.DataFrame(
                {
                    "score1_game": [13, 16, 19],
                    "score2_game": [11, 14, 17],
                }
            )
        )
        result = exact_score_losses(forecast, observed)
        np.testing.assert_allclose(result["log_loss"], -np.log([0.45, 0.10, 0.02]))
        np.testing.assert_array_equal(result["accuracy"], [1, 0, 0])
        np.testing.assert_allclose(
            margin_losses(forecast.final, observed.final_round_margin)["log_loss"], -np.log(0.575)
        )

    def test_bo3_conditioning_matches_simple_formula_and_series_end(self):
        probs = [0.60, 0.55, 0.60]
        p = bo3_probabilities(probs)
        self.assertAlmostEqual(p["team1_series_win"], 0.624)
        self.assertAlmostEqual(sum(value for key, value in p.items() if key != "team1_series_win"), 1)
        self.assertAlmostEqual(bo3_probabilities([None, 0.55, 0.60], [1])["team1_series_win"], 0.82)
        self.assertAlmostEqual(bo3_probabilities([None, 0.55, 0.60], [0])["team1_series_win"], 0.33)
        self.assertAlmostEqual(bo3_probabilities([None, None, 0.60], [1, 0])["team1_series_win"], 0.60)
        self.assertEqual(bo3_probabilities([None, None, None], [1, 1])["team1_series_win"], 1)
        with self.assertRaisesRegex(ValueError, "completed series"):
            bo3_probabilities(probs, [1, 1, 0])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            bo3_probabilities([0.60, 0.55, None])

    def test_bo3_update_keeps_team_swap_and_updates_in_direction_of_surprise(self):
        probs = [0.60, 0.55, 0.60]
        after_win = bo3_probabilities(probs, [1], update_strength=0.4)
        after_loss = bo3_probabilities([1 - p for p in probs], [0], update_strength=0.4)
        self.assertGreater(after_win["team1_series_win"], 0.82)
        self.assertAlmostEqual(after_win["team1_series_win"] + after_loss["team1_series_win"], 1)
