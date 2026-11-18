"""Small regression cases for Part 2 probability evaluation."""

import unittest

import numpy as np
import pandas as pd

from src.part2_evaluation import (
    apply_temperature,
    calibration_diagnostics,
    evaluate_predictions,
    fit_temperature,
    paired_loss_intervals,
    probability_metrics,
)


class Part2EvaluationTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame(
            {
                "map_key": ["m1", "m2", "m3"],
                "series_id": ["s1", "s1", "s2"],
                "series_start": ["2025-01-01", "2025-01-01", "2025-02-01"],
                "event_id": ["e1", "e1", "e1"],
                "fold": ["A", "A", "B"],
                "y": [1, 0, 1],
                "p": [0.8, 0.4, 0.2],
                "q": [0.9, 0.5, 0.3],
                "p_swapped": [0.2, 0.6, 0.8],
                "q_swapped": [0.2, 0.6, 0.6],
                "method": "ridge",
            }
        )

    def test_series_equal_scores_and_symmetry(self):
        frame = self.sample().drop(columns="fold")
        scores = evaluate_predictions(frame).set_index(["weight_scheme", "probability"])
        losses = -np.log([0.8, 0.6, 0.2])
        weighted = scores.loc[("series_equal", "p")]
        self.assertAlmostEqual(weighted["log_loss"], (losses[0] + losses[1]) / 4 + losses[2] / 2)
        self.assertAlmostEqual(weighted["brier"], (0.2**2 + 0.4**2) / 4 + 0.8**2 / 2)
        self.assertAlmostEqual(weighted["accuracy"], 0.5)
        self.assertAlmostEqual(weighted["auc"], 1 / 3)
        self.assertEqual(weighted["n"], 3)
        self.assertAlmostEqual(weighted["symmetry_gap_max"], 0)
        self.assertAlmostEqual(scores.loc[("map_equal", "p"), "log_loss"], losses.mean())
        self.assertAlmostEqual(scores.loc[("map_equal", "q"), "symmetry_gap_max"], 0.1)

    def test_probability_metrics_clips_endpoint_loss(self):
        scores = probability_metrics([0, 1], [1, 0], weights=[1, 0], epsilon=0.01)
        self.assertAlmostEqual(scores["log_loss"], -np.log(0.01))
        self.assertEqual(scores["brier"], 1)
        self.assertTrue(np.isnan(scores["auc"]))

    def test_paired_series_and_time_intervals_preserve_map_clusters(self):
        ref = self.sample()
        candidate = ref.assign(method="challenger", p=[0.6, 0.8, 0.3])
        same_candidate = candidate.iloc[::-1].assign(method="identical_challenger")
        frames = pd.concat([ref, candidate, same_candidate], ignore_index=True)
        comparisons = paired_loss_intervals(frames, replicates=1000, seed=42)
        a = comparisons.loc[comparisons["method"].eq("challenger")].set_index("cluster")
        b = comparisons.loc[comparisons["method"].eq("identical_challenger")].set_index("cluster")
        losses = -np.log([0.6, 0.2, 0.3]) + np.log([0.8, 0.6, 0.2])
        self.assertAlmostEqual(a.loc["series", "mean_difference"], losses.mean())
        pd.testing.assert_frame_equal(a.drop(columns="method"), b.drop(columns="method"))
        pd.testing.assert_series_equal(a.loc["series"], a.loc["calendar_14d"], check_names=False)
        self.assertEqual(a.loc["calendar_14d", "clusters"], 2)
        self.assertAlmostEqual(a.loc["calendar_14d", "ci_high"], losses[:2].mean())
        self.assertAlmostEqual(a.loc["calendar_14d", "ci_low"], losses[2])
        self.assertEqual(a.loc["event", "status"], "insufficient_clusters")
        self.assertTrue(np.isnan(a.loc["event", "ci_low"]))

    def test_paired_comparison_rejects_different_cohorts_and_split_series(self):
        ref = self.sample()
        candidate = ref.assign(method="challenger")
        with self.assertRaisesRegex(ValueError, "Map/fold cohort mismatch"):
            paired_loss_intervals(pd.concat([ref, candidate.iloc[1:]], ignore_index=True))
        ref.loc[1, "series_start"] = "2025-03-01"
        candidate.loc[1, "series_start"] = "2025-03-01"
        with self.assertRaisesRegex(ValueError, "one series start"):
            paired_loss_intervals(pd.concat([ref, candidate], ignore_index=True))

    def test_reliability_bins_include_endpoints_and_empty_bins(self):
        frame = self.sample().drop(columns="fold").assign(p=[0.0, 0.25, 1.0])
        reliability, diagnostic = calibration_diagnostics(frame, bins=4)
        self.assertEqual(reliability["n"].tolist(), [1, 1, 0, 1])
        self.assertEqual(reliability["bin_left"].tolist(), [0, 0.25, 0.5, 0.75])
        self.assertEqual(reliability["bin_right"].tolist(), [0.25, 0.5, 0.75, 1])
        self.assertEqual(reliability.loc[1, "mean_p"], 0.25)
        self.assertTrue(np.isnan(reliability.loc[2, "observed_y"]))
        self.assertEqual(diagnostic.loc[0, "status"], "insufficient_support")

    def test_calibration_fit_returns_series_cluster_standard_errors(self):
        frame = pd.DataFrame(
            {
                "series_id": np.repeat(np.arange(12), 4),
                "p": np.tile([0.2, 0.3, 0.7, 0.8], 12),
                "y": np.tile([0, 0, 1, 1], 12),
            }
        )
        frame.loc[[0, 9, 14, 23], "y"] ^= 1
        _, fits = calibration_diagnostics(frame)
        fit = fits.iloc[0]
        self.assertEqual(fit["status"], "ok")
        self.assertEqual(fit["clusters"], 12)
        self.assertGreater(fit["intercept_se"], 0)
        self.assertGreater(fit["slope_se"], 0)

    def test_temperature_improves_calibration_loss_and_preserves_symmetry(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
        p = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
        fit = fit_temperature(y, p)
        self.assertEqual(fit["status"], "ok")
        self.assertGreater(fit["temperature"], 1.0)
        self.assertLess(fit["log_loss_after"], fit["log_loss_before"])
        arbitrary = np.r_[0, 1e-20, 1e-15, p, 0.5, 1]
        np.testing.assert_allclose(
            apply_temperature(arbitrary, fit["temperature"])
            + apply_temperature(1 - arbitrary, fit["temperature"]),
            1,
            atol=1e-14,
        )


if __name__ == "__main__":
    unittest.main()
