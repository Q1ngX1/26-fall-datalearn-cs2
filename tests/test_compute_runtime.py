"""Portable runtime and optional accelerator tests."""

import json
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src import compute_runtime


class RuntimeTests(unittest.TestCase):
    @patch.object(compute_runtime, "import_module")
    @patch.object(compute_runtime.shutil, "which", return_value=None)
    @patch.object(compute_runtime.metadata, "version", return_value="3.0.0")
    def test_inspection_reports_package_without_importing_it(self, version, which, import_module):
        report = compute_runtime.inspect_runtime()
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(report["xgboost_version"], "3.0.0")
        self.assertFalse(report["nvidia_smi"]["available"])
        version.assert_called_once_with("xgboost")
        which.assert_called_once_with("nvidia-smi")
        import_module.assert_not_called()

    @patch.object(compute_runtime.shutil, "which", return_value="driver path/nvidia-smi")
    @patch.object(compute_runtime.subprocess, "run")
    def test_nvidia_probe_parses_gpu_inventory(self, run, _which):
        run.return_value = SimpleNamespace(
            stdout='"Example GPU, rev X", 24576, 567.89\nOther GPU, [N/A], 567.89\n'
        )
        probe = compute_runtime._nvidia_smi_probe()
        self.assertTrue(probe["available"])
        self.assertEqual(
            probe["gpus"],
            [
                {"name": "Example GPU, rev X", "memory_total_mib": 24576, "driver_version": "567.89"},
                {"name": "Other GPU", "memory_total_mib": None, "driver_version": "567.89"},
            ],
        )
        command = run.call_args.args[0]
        self.assertIsInstance(command, list)
        self.assertEqual(command[0], "driver path/nvidia-smi")
        self.assertFalse(run.call_args.kwargs.get("shell", False))
        self.assertGreater(run.call_args.kwargs["timeout"], 0)

    @patch.object(compute_runtime.shutil, "which", return_value="nvidia-smi")
    @patch.object(compute_runtime.subprocess, "run")
    def test_nvidia_probe_handles_timeout(self, run, _which):
        run.side_effect = subprocess.TimeoutExpired("nvidia-smi", 5)
        probe = compute_runtime._nvidia_smi_probe()
        self.assertFalse(probe["available"])
        self.assertIn("timed out", probe["error"])

    @patch.object(compute_runtime, "inspect_runtime")
    def test_explicit_cpu_needs_no_probe(self, inspect):
        self.assertEqual(compute_runtime.resolve_xgboost_device("cpu"), "cpu")
        inspect.assert_not_called()

    @patch.object(compute_runtime, "import_module")
    def test_gpu_absence_yields_auto_cpu_or_explicit_error(self, import_module):
        runtime = {"nvidia_smi": {"available": False, "error": "Missing driver."}}
        self.assertEqual(compute_runtime.resolve_xgboost_device(runtime=runtime), "cpu")
        with self.assertRaisesRegex(RuntimeError, "Missing driver"):
            compute_runtime.resolve_xgboost_device("cuda", runtime)
        import_module.assert_not_called()

    @patch.object(compute_runtime, "import_module")
    def test_detected_gpu_needs_cuda_build_evidence(self, import_module):
        runtime = {"nvidia_smi": {"available": True}, "xgboost_version": "3.0.0"}
        for build in ({}, {"USE_CUDA": False}, {"USE_CUDA": "ON"}):
            with self.subTest(build=build):
                import_module.return_value.build_info.return_value = build
                self.assertEqual(compute_runtime.resolve_xgboost_device("auto", runtime), "cpu")
                with self.assertRaisesRegex(RuntimeError, "build does not report CUDA support"):
                    compute_runtime.resolve_xgboost_device("cuda", runtime)
        import_module.return_value.build_info.return_value = {"USE_CUDA": True}
        self.assertEqual(compute_runtime.resolve_xgboost_device("auto", runtime), "cuda")
        self.assertEqual(compute_runtime.resolve_xgboost_device("cuda", runtime), "cuda")


if __name__ == "__main__":
    unittest.main()
