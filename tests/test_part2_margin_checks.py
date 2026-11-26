"""Checks for the score summary and past-only volatility measurement."""

import unittest

import numpy as np
import pandas as pd

from src.part2_alternate import MARGIN_SUPPORT, ScoreForecast
from src.part2_margin_checks import (
    BUCKETS,
    asof_volatility,
    fixed_width_hits,
    forecast_summary,
    historical_form_residuals,
)


class MarginCheckTests(unittest.TestCase):
    def test_same_win_probability_can_have_different_margin_variance(self):
        pmf = np.zeros((2, len(MARGIN_SUPPORT)))
        pmf[0, MARGIN_SUPPORT == 2], pmf[0, MARGIN_SUPPORT == -2] = 0.6, 0.4
        pmf[1, MARGIN_SUPPORT == 10], pmf[1, MARGIN_SUPPORT == -10] = 0.6, 0.4
        forecast = ScoreForecast(
            np.zeros(2), np.full(2, 0.60), pmf, pmf, 0.75, np.ones(3) / 3
        )
        summary = forecast_summary(forecast)
        np.testing.assert_allclose(summary.team1_win, [0.6, 0.6])
        np.testing.assert_allclose(summary.mean_margin, [0.4, 2])
        np.testing.assert_allclose(summary.variance, [3.84, 96])
        np.testing.assert_allclose(summary.p_team1_close, [0.6, 0])
        np.testing.assert_allclose(
            summary[[f"p_{name}" for name in BUCKETS]].sum(axis=1), 1
        )

    def test_fixed_width_prefers_more_joint_mass_than_the_exact_mode(self):
        pmf = np.zeros((2, len(MARGIN_SUPPORT)))
        for value, mass in [(-8, 0.44), (2, 0.28), (4, 0.28)]:
            pmf[:, MARGIN_SUPPORT == value] = mass
        covered, mass = fixed_width_hits(pmf, [-8, 4])
        np.testing.assert_array_equal(covered, [0, 1])
        np.testing.assert_allclose(mass, 0.56)

    def test_volatility_excludes_future_results_and_the_exact_delay_boundary(self):
        history = pd.DataFrame(
            {
                "series_start": pd.to_datetime(["2026-05-07", "2026-05-08"], utc=True),
                "team1_key": ["A", "B"],
                "team2_key": ["B", "A"],
                "residual": [1.0, 4.0],
            }
        )
        targets = pd.DataFrame(
            {
                "series_start": pd.to_datetime(["2026-05-10"], utc=True),
                "team1_key": ["A"],
                "team2_key": ["B"],
            }
        )
        baseline = asof_volatility(history, targets)
        added = history.assign(
            series_start=pd.to_datetime(["2026-05-09", "2026-05-11"], utc=True),
            residual=[12.0, -12.0],
        )
        result = asof_volatility(pd.concat([history, added]), targets)
        pd.testing.assert_frame_equal(baseline, result)
        swapped = asof_volatility(history, targets.assign(team1_key="B", team2_key="A"))
        pd.testing.assert_frame_equal(baseline, swapped)
        self.assertEqual(baseline.minimum_team_history_maps.iloc[0], 2)

    def test_historical_form_slope_does_not_fit_its_prediction_month(self):
        archive = pd.DataFrame(
            {
                "series_start": pd.to_datetime(
                    ["2026-01-01", "2026-01-03", "2026-01-31", "2026-02-02"], utc=True
                ),
                "form_diff": [0.25] * 4,
                "margin": [5, 5, 13, -3],
            }
        )
        result = historical_form_residuals(archive, min_training_maps=2)
        self.assertEqual(result.series_start.dt.month.tolist(), [2])
        self.assertAlmostEqual(result.residual.iloc[0], -8)
