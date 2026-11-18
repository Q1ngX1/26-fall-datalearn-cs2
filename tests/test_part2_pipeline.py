"""Exercise orchestration on synthetic months, never the reserved data."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.features import FEATURE_BLOCKS
from src.part2_artifacts import CaseStore
from src.part2_final import evaluate_final, freeze_candidate
from src.part2_pipeline import Study, _safe_json, choose_simple, split_frames, synthetic_fixture
from src.part2_protocol import grid as real_grid
from src.research_data import save_json
from src.splits import build_split_manifest, build_inner_split_manifest


def fixture():
    f = synthetic_fixture(360)
    f.series_start = pd.date_range("2025-01-23", "2026-06-28", periods=180).repeat(2)
    f.series_start = pd.to_datetime(f.series_start, utc=True)
    f["tournament"] = "synthetic event"
    f["venue_type"], f["review_status"], f["stage_band"] = "unknown", "provisional", "overall"
    outer, _ = build_split_manifest(f)
    inner = build_inner_split_manifest(f, outer)
    return dict(features=f, outer=outer, inner=inner, feature_path=Path("synthetic.csv"))


def study(directory):
    s = Study.__new__(Study)
    s.root = Path(__file__).resolve().parents[1]
    s.run_dir, s.profile, s.device, s.workers, s.resume = Path(directory), "debug", "cpu", 1, True
    s.cache = CaseStore(directory)
    s.baseline = fixture()
    s.predictions, s.states, s.tuning, s.status, s.completed_studies = [], [], [], [], []
    s.selected = dict(
        player_days=90,
        half_life=None,
        horizon="2025plus",
        block="D_available",
        method="ridge",
        parameters={"lambda": 0.01},
    )
    s.variant = lambda *args, **kwargs: s.baseline
    s.selected_variant = lambda: s.baseline
    return s


class PipelineTests(unittest.TestCase):
    def test_split_rejects_series_overlap_unavailable_labels_and_final_evaluation(self):
        v = fixture()
        train, valid, cutoff = split_frames(v["features"], v["outer"], "A", "2025plus")
        self.assertTrue((train.series_start + pd.Timedelta(hours=24)).lt(cutoff).all())
        self.assertTrue(set(train.series_id).isdisjoint(valid.series_id))
        bad = v["features"].copy()
        bad.loc[bad.map_key.eq(train.map_key.iloc[-1]), "series_start"] = cutoff - pd.Timedelta(hours=24)
        with self.assertRaisesRegex(ValueError, "not available"):
            split_frames(bad, v["outer"], "A", "2025plus")
        bad = v["features"].copy()
        bad.loc[bad.map_key.eq(valid.map_key.iloc[0]), "series_id"] = train.series_id.iloc[0]
        with self.assertRaisesRegex(ValueError, "series crosses"):
            split_frames(bad, v["outer"], "A", "2025plus")
        bad = v["features"].copy()
        bad.loc[bad.map_key.eq(valid.map_key.iloc[0]), "series_start"] = pd.Timestamp(
            "2026-07-01", tz="UTC"
        )
        with self.assertRaisesRegex(ValueError, "final-period"):
            split_frames(bad, v["outer"], "A", "2025plus")

    def test_simple_selection_needs_both_metric_tolerances(self):
        table = pd.DataFrame(
            [
                dict(method="ridge", log_loss=0.663, brier=0.251),
                dict(method="pca", log_loss=0.661, brier=0.242),
                dict(method="rf", log_loss=0.660, brier=0.241),
            ]
        )
        self.assertEqual(choose_simple(table, ["ridge", "pca", "rf"], "method")["method"], "pca")
        table.loc[0, "brier"] = 0.244
        self.assertEqual(choose_simple(table, ["ridge", "pca", "rf"], "method")["method"], "ridge")
        self.assertIs(_safe_json({"evaluated": False})["evaluated"], False)

    def test_case_cache_is_reused_and_invalidated_when_training_values_change(self):
        with tempfile.TemporaryDirectory() as directory:
            s = study(directory)
            a, b, _ = split_frames(s.baseline["features"], s.baseline["outer"], "A", "2025plus")
            first = s.case(a, b, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01})
            with patch(
                "src.part2_pipeline.StudyModel.fit", side_effect=AssertionError("Unexpected refit")
            ):
                self.assertEqual(
                    first, s.case(a, b, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01})
                )
                changed = a.copy()
                changed.loc[0, "team1_kd"] += 0.1
                with self.assertRaisesRegex(AssertionError, "Unexpected refit"):
                    s.case(changed, b, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01})

    def test_reference_windows_models_and_candidate_tuning_on_synthetic_months(self):
        with tempfile.TemporaryDirectory() as directory:
            s = study(directory)
            with patch(
                "src.part2_pipeline.grid", side_effect=lambda method, profile: real_grid(method, "debug")
            ):
                s.references()
                s.windows()
                s.models()
                for fold in ["A", "B", "final"]:
                    parameters = s.tune(
                        s.baseline,
                        fold,
                        s.selected["horizon"],
                        FEATURE_BLOCKS[s.selected["block"]],
                        s.selected["method"],
                        "final_tune_check",
                    )
                    self.assertIsInstance(parameters, dict)
            predictions = pd.concat(s.predictions, ignore_index=True)
            self.assertTrue(
                pd.to_datetime(predictions.series_start, utc=True, format="ISO8601")
                .lt(pd.Timestamp("2026-07-01", tz="UTC"))
                .all()
            )
            model_predictions = predictions.loc[predictions.variant.eq("models")]
            self.assertEqual(model_predictions.method.nunique(), 7)
            self.assertTrue(np.allclose(model_predictions.p + model_predictions.p_swapped, 1))
            self.assertTrue((Path(directory) / "paired_intervals.csv").is_file())
            summary = s.write()
            self.assertTrue(summary["dataset_result"])
            self.assertEqual(summary["run_status"], "complete")
            self.assertTrue((Path(directory) / "calibration_bins.csv").is_file())

    def test_candidate_frozen_artifacts_and_explicit_one_time_final_path(self):
        with tempfile.TemporaryDirectory() as directory:
            s = study(directory)
            root = s.root
            target = s.baseline["features"].tail(20).copy()
            target["map_key"] = "reserve:" + target.map_key
            target["series_id"] = "reserve:" + target.series_id
            target["series_start"] += pd.Timedelta(days=42)
            s.baseline["feature_path"] = Path(directory) / "feature_snapshots.csv"
            full = pd.concat([s.baseline["features"], target], ignore_index=True)
            full.to_csv(s.baseline["feature_path"], index=False)
            outer, _ = build_split_manifest(full)
            outer.to_csv(Path(directory) / "split_manifest.csv.gz", index=False)
            s.baseline["outer"] = outer
            s.candidate()
            s.completed_studies.append("models")
            s.write()
            save_json(Path(directory) / "plan.json", {"research_input_sha256": {}})
            frozen = freeze_candidate(root, directory)
            self.assertFalse(frozen["final_outcomes_evaluated"])
            feature_path = s.baseline["feature_path"]
            original = feature_path.read_bytes()
            feature_path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
                evaluate_final(root, directory)
            self.assertFalse((Path(directory) / "final_evaluation_started.json").exists())
            feature_path.write_bytes(original)
            metadata = SimpleNamespace(
                maps=pd.DataFrame({"map_key": target.map_key, "map_name_clean": target.map_name})
            )
            with patch("src.part2_final.load_research_data", return_value=metadata):
                summary = evaluate_final(root, directory)
                self.assertEqual(summary["test_maps"], len(target))
                with self.assertRaises(FileExistsError):
                    evaluate_final(root, directory)
            scores = pd.read_csv(Path(directory) / "final_evaluation/metrics.csv")
            self.assertEqual(
                set(scores.method), {"candidate", "ridge_reference", "form_reference", "chance"}
            )


if __name__ == "__main__":
    unittest.main()
