"""Checkpoint and isolated feature-variant integrity tests."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.part2_artifacts import (
    ArtifactIntegrityError,
    CaseStore,
    OUTPUTS,
    VariantStore,
    code_fingerprint,
    dataframe_fingerprint,
)


class CaseStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self.root / "runner.py"
        self.code.write_text("first")
        self.store = CaseStore(self.root, code_paths=[self.code])

    def test_resume_and_invalidate_for_changed_code_or_software(self):
        compute = Mock(return_value={"predictions": [0.25], "state": {"missing": None}})
        key = {"seed": 3, "fold": "A"}
        self.assertEqual(self.store.get_or_compute(key, compute), compute.return_value)
        self.assertEqual(
            self.store.get_or_compute(dict(reversed(list(key.items()))), compute), compute.return_value
        )
        self.assertEqual(compute.call_count, 1)
        self.code.write_text("second")
        self.store.get_or_compute(key, compute)
        with patch("src.part2_artifacts._software_versions", return_value={"python": "other"}):
            self.store.get_or_compute(key, compute)
        self.assertEqual(compute.call_count, 3)

    def test_corrupt_identity_and_checksum_are_rejected(self):
        key = {"fold": "A"}
        self.store.get_or_compute(key, lambda: {"predictions": [0.2]})
        (path,) = self.store.directory.glob("*.json")
        original = json.loads(path.read_text())
        compute = Mock()
        for record in (
            {**original, "payload": {"predictions": [0.3]}},
            {**original, "identity": {**original["identity"], "key": {"fold": "B"}}},
        ):
            with self.subTest(record=record):
                path.write_text(json.dumps(record))
                with self.assertRaises(ArtifactIntegrityError):
                    self.store.get_or_compute(key, compute)
        path.write_text('{"payload":')
        with self.assertRaises(ArtifactIntegrityError):
            self.store.get_or_compute(key, compute)
        compute.assert_not_called()

    def test_failed_write_leaves_no_partial_checkpoint(self):
        compute = Mock(return_value={"predictions": [0.5]})
        with patch("src.part2_artifacts.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.store.get_or_compute({}, compute)
        self.assertEqual(list(self.store.directory.glob(".partial-*")), [])
        self.assertEqual(list(self.store.directory.glob("*.json")), [])
        self.assertEqual(self.store.get_or_compute({}, compute), compute.return_value)

    def test_fingerprint_preserves_selection_order_rows_and_missing_values(self):
        frame = pd.DataFrame({"value": pd.Series([None, "None"], dtype=object), "unused": [1, 2]})
        digest = dataframe_fingerprint(frame, ["value"])
        self.assertEqual(digest, dataframe_fingerprint(frame.assign(unused=0), ["value"]))
        self.assertNotEqual(digest, dataframe_fingerprint(frame.iloc[::-1], ["value"]))
        self.assertNotEqual(digest, dataframe_fingerprint(frame.fillna("None"), ["value"]))
        self.assertNotEqual(
            dataframe_fingerprint(frame), dataframe_fingerprint(frame[["unused", "value"]])
        )


class VariantStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name).resolve()
        self.source = self.repo / "Final csv/source.csv"
        self.source.parent.mkdir()
        self.source.write_text("original")
        self.code = self.repo / "scripts/prepare_rain_data.py"
        self.code.parent.mkdir()
        self.code.write_text("preparation code")
        self.prepared = self.repo / "data/prepared"
        self.reports = self.repo / "reports/rain_data_v2"
        self.store = VariantStore(self.repo, self.repo / "reports/study")
        self._write_tables(self.prepared, self.reports)
        output_hashes = code_fingerprint(self.prepared / name for name in OUTPUTS)
        files = [{"path": name, "sha256": output_hashes[str(self.prepared / name)]} for name in OUTPUTS]
        (self.prepared / "dataset_manifest.json").write_text(json.dumps({"files": files}))

    def _write_tables(self, output, reports, days=90, half=None, delay=24, pseudo=100):
        config = {
            "player_days": days,
            "half_life_days": half,
            "availability_delay_hours": delay,
            "pseudo_rounds": pseudo,
            "prior_days": 365,
        }
        output.mkdir(parents=True, exist_ok=True)
        reports.mkdir(parents=True, exist_ok=True)
        days_before = "2026-06-28" if delay == 48 else "2026-06-29"
        train = {"series_id": "0001", "map_key": "dev", "series_start": days_before}
        holdout = {"series_id": "0002", "map_key": "test", "series_start": "2026-07-01"}
        snapshot_config = {name: value for name, value in config.items() if name != "prior_days"}
        pd.DataFrame(
            [{**train, **snapshot_config, "y": 1}, {**holdout, **snapshot_config, "y": 0}]
        ).to_csv(output / OUTPUTS[0], index=False)
        train_split = {
            **train,
            "fold": "final",
            "horizon": "6m",
            "split": "train",
            "model_fit_cutoff": "2026-07-01",
        }
        pd.DataFrame([train_split]).to_csv(output / OUTPUTS[1], index=False)
        pd.DataFrame([{**train_split, "inner_id": "2026-06"}]).to_csv(output / OUTPUTS[2], index=False)
        manifest = {"feature_config": config}
        for field, path in (("input_files_sha256", self.source), ("pipeline_sha256", self.code)):
            manifest[field] = {str(path.relative_to(self.repo)): code_fingerprint([path])[str(path)]}
        (reports / "run_manifest.json").write_text(json.dumps(manifest))

    def _builder(self, command, *, cwd, check):
        def argument(flag):
            return command[command.index(flag) + 1]

        self.assertEqual(cwd, self.repo)
        self.assertTrue(check)
        self.assertIn("--no-publish", command)
        self.assertNotIn("--publish", command)
        self._write_tables(
            Path(argument("--output")),
            Path(argument("--reports")),
            days=int(argument("--player-days")),
            half=float(argument("--half-life")),
            delay=int(argument("--delay-hours")),
            pseudo=float(argument("--pseudo-rounds")),
        )

    def test_prepared_default_filters_holdout_and_validates_output_hashes(self):
        variant = self.store.get()
        self.assertEqual(variant["features"].map_key.tolist(), ["dev"])
        self.assertEqual(variant["features"].series_id.tolist(), ["0001"])
        self.assertEqual(str(variant["features"].series_start.dtype), "datetime64[ns, UTC]")
        self.assertEqual(str(variant["outer"].model_fit_cutoff.dtype), "datetime64[ns, UTC]")
        variant["feature_path"].write_text("tampered")
        with self.assertRaisesRegex(ArtifactIntegrityError, "Feature output"):
            self.store.get()

    def test_variant_build_reuse_and_stale_source_detection(self):
        settings = {"player_days": 60, "half_life": 30, "delay_hours": 48, "pseudo_rounds": 50}
        self.assertIsNone(self.store.get(**settings))
        prepared_before = code_fingerprint(self.prepared / name for name in OUTPUTS)
        with patch("src.part2_artifacts.subprocess.run", side_effect=self._builder) as build:
            variant = self.store.get(**settings, build=True)
            self.assertEqual(variant["features"].half_life_days.tolist(), [30])
            self.assertEqual(variant["outer"].series_start.dt.day.tolist(), [28])
            self.assertEqual(variant["inner"].series_start.dt.day.tolist(), [28])
            self.assertEqual(
                self.store.get(**settings, build=True)["feature_path"], variant["feature_path"]
            )
            self.assertEqual(build.call_count, 1)

            self.source.write_text("new release")
            with self.assertRaisesRegex(ArtifactIntegrityError, "Source checksum"):
                self.store.get(**settings)
            self.store.get(**settings, build=True)
            self.assertEqual(build.call_count, 2)

            self.code.write_text("new preparation code")
            with self.assertRaisesRegex(ArtifactIntegrityError, "Preparation code checksum"):
                self.store.get(**settings)
            self.store.get(**settings, build=True)
            self.assertEqual(build.call_count, 3)
        self.assertEqual(code_fingerprint(self.prepared / name for name in OUTPUTS), prepared_before)

    def test_failed_build_and_mixed_config_are_not_cached(self):
        settings = {"player_days": 60, "half_life": 30}
        with patch(
            "src.part2_artifacts.subprocess.run", side_effect=subprocess.CalledProcessError(1, "prepare")
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                self.store.get(**settings, build=True)
        self.assertIsNone(self.store.get(**settings))

        def mixed_builder(command, **kwargs):
            self._builder(command, **kwargs)
            path = Path(command[command.index("--output") + 1]) / OUTPUTS[0]
            frame = pd.read_csv(path)
            frame.loc[1, "player_days"] = 30
            frame.to_csv(path, index=False)

        with patch("src.part2_artifacts.subprocess.run", side_effect=mixed_builder):
            with self.assertRaisesRegex(ArtifactIntegrityError, "Mixed or incorrect player_days"):
                self.store.get(**settings, build=True)
        self.assertIsNone(self.store.get(**settings))
