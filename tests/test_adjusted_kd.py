"""Numerical and temporal contracts for the adjusted K/D model."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult

from src.adjusted_kd import JointKDModel, fit_asof


def _history():
    return pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d", "e", "f", "a", "f"],
            "opponent_roster_key": [
                "f|g|h|i|j",
                "f|g|h|i|j",
                "f|g|h|i|j",
                "f|g|h|i|j",
                "f|g|h|i|j",
                "a|b|c|d|e",
                "f|g|h|i|j",
                "a|b|c|d|e",
            ],
            "map_name_clean": ["Ancient"] * 6 + ["Mirage"] * 2,
            "rounds": [24] * 6 + [19] * 2,
            "kills": [18, 12, 13, 12, 11, 22, 10, 14],
            "deaths": [12, 18, 15, 18, 18, 13, 11, 10],
            "own_form_180_before_map": [0.4] * 5 + [0.6, 0.7, 0.3],
            "series_start": pd.to_datetime(["2025-01-02"] * 6 + ["2025-01-08"] * 2, utc=True),
            "valid_kd": [True] * 8,
        }
    )


class JointKDTests(unittest.TestCase):
    def test_analytic_gradient_matches_centered_finite_differences(self):
        model = JointKDModel()
        model._prepare(_history())
        theta = np.random.default_rng(17).normal(0, 0.1, 26)
        loss, gradient = model.objective_and_gradient(theta)
        self.assertTrue(np.isfinite(loss))
        delta = 1e-5 * np.eye(len(theta))
        numerical = [
            (model.objective_and_gradient(theta + d)[0] - model.objective_and_gradient(theta - d)[0])
            / (2e-5)
            for d in delta
        ]
        np.testing.assert_allclose(gradient, numerical, atol=1e-8)

    def test_asof_excludes_future_boundary_and_invalid_observations(self):
        historical = _history()
        additions = pd.concat([historical.iloc[[0]]] * 6, ignore_index=True)
        additions["player_id"] = ["old", "boundary", "future", "bad_counts", "bad_flag", "bad_roster"]
        additions["map_name_clean"] = "Excluded map"
        additions["series_start"] = pd.to_datetime(
            [
                "2024-10-11",
                "2025-01-09",
                "2025-01-10",
                "2025-01-05",
                "2025-01-06",
                "2025-01-07",
            ],
            utc=True,
        )
        additions.loc[3, "deaths"] = 25
        additions.loc[4, "valid_kd"] = False
        additions.loc[5, "opponent_roster_key"] = "f|g|h|i|i"
        first = fit_asof(historical, "2025-01-10")
        second = fit_asof(pd.concat([historical, additions], ignore_index=True), "2025-01-10")
        self.assertEqual(first.known_player_ids, second.known_player_ids)
        self.assertEqual(second.known_player_ids, frozenset("abcdefghij"))
        self.assertEqual(second.state()["maps"], ["Ancient", "Mirage"])
        self.assertEqual(second.state()["observations"], len(historical))
        np.testing.assert_array_equal(
            first.standardized_kd(["e", "future"]), second.standardized_kd(["e", "future"])
        )
        self.assertEqual(first.state(), second.state())

    def test_asof_window_start_is_inclusive(self):
        history = _history()
        history.loc[0, "series_start"] = pd.Timestamp("2024-10-12", tz="UTC")
        model = fit_asof(history, "2025-01-10")
        self.assertEqual(model.state()["observations"], len(history))

    def test_centered_effects_graph_and_unknown_player_prediction(self):
        model = JointKDModel().fit(_history().drop(columns="own_form_180_before_map"))
        state = model.state()
        json.dumps(state, allow_nan=False)
        self.assertAlmostEqual(state["sum_attack"], 0)
        self.assertAlmostEqual(state["sum_survival"], 0)
        self.assertEqual(state["connected_components"], 1)
        self.assertEqual(state["largest_component_fraction"], 1)
        self.assertEqual(state["reference_map_fallback_count"], 2)
        fitted, unknown = model.standardized_kd(["a", "unknown"])
        self.assertGreater(fitted, 0)
        self.assertTrue(np.isfinite(fitted))
        self.assertGreater(unknown, 0)
        self.assertTrue(np.isfinite(unknown))
        self.assertNotIn("unknown", model.known_player_ids)
        pooled = state["global_intercepts"]
        expected = np.exp(pooled["kill"]) * (1 + np.exp(-pooled["death"]))
        self.assertAlmostEqual(model.standardized_kd(["unknown"], ["Inferno"])[0], expected)

    @patch("src.adjusted_kd.minimize")
    def test_optimizer_failure_leaves_no_usable_model(self, minimize):
        minimize.return_value = OptimizeResult(success=False, status=1, message="Iteration limit")
        model = JointKDModel()
        with self.assertRaisesRegex(RuntimeError, "Iteration limit"):
            model.fit(_history())
        with self.assertRaisesRegex(RuntimeError, "must be fitted"):
            model.standardized_kd(["a"])


if __name__ == "__main__":
    unittest.main()
