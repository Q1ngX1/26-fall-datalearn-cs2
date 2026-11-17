"""Research-contract tests for taxonomy, uncertainty and time-safe probabilities."""
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.features import ALL_FEATURES, FEATURE_BLOCKS, swap_raw_features
from src.model_training import ProbabilityModel, candidate_grid, split_frames
from src.research_data import role_codebook, classify_scores
from src.research_statistics import bootstrap_means


class ResearchContracts(unittest.TestCase):
    def test_weapon_label_does_not_invent_a_duty(self):
        source = pd.DataFrame({"role_join_candidates": [1, 1, 1, 1, 0],
            "role_1": ["Rifleman", "AWPer", "IGL", "Rifleman", "Rifleman"],
            "role_2": [None, None, None, "Entry Fragger", None]})
        result = role_codebook(source)
        self.assertEqual(result.role_primary_plan.tolist(), ["Rifler", "unknown", "IGL", "Entry", "unknown"])
        self.assertEqual(result.weapon_role.iloc[1], "AWP")
        self.assertTrue(source.equals(result[source.columns]))

    def test_nonstandard_scores_are_unclassified(self):
        result = classify_scores(pd.DataFrame({"score1_game": [13, 16, 19, 13, 16],
                                               "score2_game": [11, 14, 17, 12, 10]}))
        self.assertEqual(result.score_rule_valid.tolist(), [True, True, True, False, False])
        self.assertTrue(result.overtime.iloc[3:].isna().all())
        self.assertEqual(result.ot_rounds.iloc[2], 12)

    def test_single_event_cannot_produce_a_false_zero_width_interval(self):
        d = pd.DataFrame({"group": ["a"] * 3, "value": [0, 1, 0], "event": ["one"] * 3})
        summary = bootstrap_means(d, "group", "value", "event", 100, 123)
        self.assertTrue(summary.ci_low.isna().all() and summary.ci_high.isna().all())
        self.assertAlmostEqual(summary["mean"].iloc[0], 1 / 3)

    def sample(self):
        rng = np.random.default_rng(7)
        f = pd.DataFrame(rng.normal(size=(140, len(ALL_FEATURES))), columns=ALL_FEATURES)
        f["map_key"] = [f"m{i}" for i in range(len(f))]
        f["series_id"] = [f"s{i // 2}" for i in range(len(f))]
        f["series_start"] = pd.date_range("2025-01-01", periods=len(f), freq="D", tz="UTC")
        f["y"] = rng.integers(0, 2, len(f))
        return f

    def test_probabilities_obey_team_swap_for_all_model_families(self):
        f = self.sample()
        with threadpool_limits(limits=1):
            for method in ["logistic", "ridge", "lasso", "pca", "spline", "rf", "gb"]:
                model = ProbabilityModel(method, candidate_grid(method, "smoke")[0], FEATURE_BLOCKS["D_available"], workers=1).fit(f.iloc[:100])
                val = f.iloc[100:]
                np.testing.assert_allclose(model.predict(val) + model.predict(swap_raw_features(val)), 1, atol=1e-12)

    def test_evaluation_values_do_not_change_fitted_preprocessing(self):
        f = self.sample()
        with threadpool_limits(limits=1):
            model = ProbabilityModel("ridge", {"lambda": .01}, FEATURE_BLOCKS["A_core"]).fit(f.iloc[:100])
            original = model.preprocessor.as_dict()
            val = f.iloc[100:].copy()
            val.loc[:, ALL_FEATURES] = 1e6
            model.predict(val)
            self.assertEqual(model.preprocessor.as_dict(), original)

    def test_time_split_rejects_same_series_on_both_sides(self):
        f = self.sample().iloc[:4].copy()
        manifest = f[["map_key", "series_id"]].copy()
        manifest["fold"], manifest["horizon"] = "A", "18m"
        manifest["split"] = ["train", "validation", "train", "validation"]
        manifest["model_fit_cutoff"] = "2025-01-03 00:00:00+00:00"
        with self.assertRaises(AssertionError):
            split_frames(f, manifest, "A", "18m")


if __name__ == "__main__":
    unittest.main()
