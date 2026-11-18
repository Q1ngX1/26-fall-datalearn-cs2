"""Synthetic contracts for the Part 2 estimator and basis definitions."""

import unittest

import numpy as np
import pandas as pd

from src.features import CORE_FEATURES
from src.part2_protocol import (
    ContextSplines,
    METHODS,
    PairedPreprocessor,
    SharedPlayerPCA,
    StudyModel,
    dimension_diagnostics,
    grid,
    swap,
)


def _training_data():
    rng = np.random.default_rng(47)
    columns = CORE_FEATURES + [
        "form_diff",
        "map_wr_diff",
        "delayed_map_load_diff",
        "team1_sos",
        "team2_sos",
    ]
    frame = pd.DataFrame(rng.normal(size=(144, len(columns))), columns=columns)
    frame["y"] = (frame.team1_kd - frame.team2_kd + rng.normal(0, 3, len(frame)) > 0).astype(int)
    frame.loc[6, "team1_sos"] = np.nan
    return frame, columns


class Part2ProtocolTests(unittest.TestCase):
    def test_shared_player_pca_uses_one_stacked_basis_and_commutes_with_swap(self):
        train, columns = _training_data()
        prepared = PairedPreprocessor(columns).fit(train).transform(train)
        projection = SharedPlayerPCA(3).fit(prepared)
        forward = projection.transform(prepared)
        pd.testing.assert_frame_equal(projection.transform(swap(prepared)), swap(forward))
        team_columns = [CORE_FEATURES[:4], CORE_FEATURES[4:]]
        stacked = np.vstack([prepared[group].to_numpy() for group in team_columns])
        np.testing.assert_allclose(projection.pca_.mean_, stacked.mean(axis=0))
        pd.testing.assert_frame_equal(forward[columns[8:]], prepared[columns[8:]])
        self.assertEqual(dimension_diagnostics(train, columns)["shared_player_matrix_shape"], [288, 4])

    def test_four_component_pca_ridge_matches_unrotated_ridge(self):
        frame, columns = _training_data()
        train, validation = frame.iloc[:120], frame.iloc[120:]
        ridge = StudyModel("ridge", {"lambda": 0.01}, columns).fit(train)
        rotated = StudyModel("pca", {"components": 4, "lambda": 0.01}, columns).fit(train)
        self.assertTrue(rotated.state()["basis"]["rotation_only"])
        self.assertEqual(ridge.state()["regularization_C"], rotated.state()["regularization_C"])
        np.testing.assert_allclose(
            ridge.raw_probability(validation), rotated.raw_probability(validation), atol=2e-7
        )

    def test_context_splines_preserve_player_metrics_and_report_tied_knots(self):
        train, _ = _training_data()
        train = (
            train[CORE_FEATURES]
            .iloc[:20]
            .assign(
                form_diff=[0] * 18 + [1] * 2,
                map_wr_diff=0,
            )
        )
        spline = ContextSplines(5).fit(train)
        projected = spline.transform(train)
        notes = spline.state()["curved_columns"]
        self.assertEqual(notes["form_diff"]["unique_knots"], [0, 1])
        self.assertEqual(notes["form_diff"]["requested_knots"], 5)
        self.assertEqual(notes["map_wr_diff"]["status"], "constant_no_spline")
        self.assertEqual(notes["delayed_map_load_diff"]["status"], "inactive_in_training")
        pd.testing.assert_frame_equal(projected[CORE_FEATURES], train[CORE_FEATURES])
        self.assertNotIn("form_diff", projected)
        self.assertTrue(np.isfinite(spline.transform(train.assign(form_diff=7)).to_numpy()).all())

    def test_debug_estimators_publish_complementary_swap_probabilities(self):
        frame, columns = _training_data()
        train, validation = frame.iloc[:120], frame.iloc[120:]
        self.assertEqual(len(METHODS), 7)
        for method in METHODS:
            with self.subTest(method=method):
                model = StudyModel(method, grid(method, "debug")[0], columns, workers=1).fit(train)
                prob = model.probabilities(validation)
                reverse = model.probabilities(swap(validation))
                np.testing.assert_allclose(prob["p"] + prob["p_swapped"], 1, atol=1e-15)
                np.testing.assert_array_equal(prob["p"], reverse["p_swapped"])
                np.testing.assert_allclose(prob["p"], (prob["q"] + 1 - prob["q_swapped"]) / 2)
                self.assertEqual(model.state()["training_maps"], 120)


if __name__ == "__main__":
    unittest.main()
