"""Explicit, separate freeze and one-time evaluation of a reviewed candidate.

Neither operation is invoked by the development study or the notebook. The
evaluation receipt is claimed before loading held-out labels, including on a
failed attempt. A failure requires manual review rather than an automatic retry.
"""

from hashlib import sha256
from importlib import metadata
from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd

from .part2_artifacts import code_fingerprint
from .part2_evaluation import evaluate_predictions, calibration_diagnostics, paired_loss_intervals
from .part2_pipeline import CUTOFF, PROTOCOL_VERSION, _fixed, _metadata, _predictions, _safe_json
from .research_data import load_research_data, save_json


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _versions():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]
    versions = {name: metadata.version(name) for name in names}
    versions["python"] = platform.python_version()
    try:
        versions["xgboost"] = metadata.version("xgboost")
    except metadata.PackageNotFoundError:
        pass
    return versions


def freeze_candidate(root, run_dir):
    root, directory = Path(root).resolve(), Path(run_dir).resolve()
    configuration = json.loads((directory / "selected_config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("run_status") != "complete" or "models" not in summary.get("completed_studies", []):
        raise ValueError("Finish and review the model study before freezing")
    if (
        configuration.get("protocol") != PROTOCOL_VERSION
        or configuration.get("final_outcomes_evaluated") is not False
    ):
        raise ValueError("Invalid or already evaluated candidate")
    if pd.Timestamp(configuration["fit_cutoff"]) != CUTOFF:
        raise ValueError("Wrong final cutoff")
    feature_path = Path(configuration["feature_path"])
    model_path = directory / "candidate/model.joblib"
    references_path = directory / "candidate/references.joblib"
    for path, key in [
        (feature_path, "feature_sha256"),
        (model_path, "model_sha256"),
        (references_path, "references_sha256"),
    ]:
        if _digest(path) != configuration[key]:
            raise ValueError("Candidate artifact checksum mismatch: " + str(path))
    paths = [*sorted((root / "src").glob("*.py")), root / "requirements-analysis.txt"]
    plan = json.loads((directory / "plan.json").read_text())
    source_hashes = plan["research_input_sha256"]
    for path, digest in source_hashes.items():
        if _digest(root / path) != digest:
            raise ValueError("Research input changed since the development run: " + path)
    frozen = dict(
        protocol=PROTOCOL_VERSION,
        frozen=True,
        final_outcomes_evaluated=False,
        feature_path=str(feature_path),
        feature_sha256=_digest(feature_path),
        model_sha256=_digest(model_path),
        references_sha256=_digest(references_path),
        research_input_sha256=source_hashes,
        selected_config_sha256=_digest(directory / "selected_config.json"),
        split_manifest_path=str(feature_path.parent / "split_manifest.csv.gz"),
        split_manifest_sha256=_digest(feature_path.parent / "split_manifest.csv.gz"),
        code_sha256={
            str(Path(path).relative_to(root)): digest for path, digest in code_fingerprint(paths).items()
        },
        versions=_versions(),
        fit_cutoff=str(CUTOFF),
        final_end="2026-11-08",
        calibration_bins=6,
        frozen_at=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    with (directory / "freeze.json").open("x", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return frozen


def evaluate_final(root, run_dir):
    root, directory = Path(root).resolve(), Path(run_dir).resolve()
    frozen = json.loads((directory / "freeze.json").read_text())
    if frozen.get("protocol") != PROTOCOL_VERSION or frozen.get("frozen") is not True:
        raise ValueError("Freeze first")
    if _versions() != frozen["versions"]:
        raise ValueError("The software differs from the frozen environment")
    for relative, digest in frozen["code_sha256"].items():
        if _digest(root / relative) != digest:
            raise ValueError("Code changed after freezing: " + relative)
    for relative, digest in frozen["research_input_sha256"].items():
        if _digest(root / relative) != digest:
            raise ValueError("Research input changed after freezing: " + relative)
    checks = [
        (directory / "selected_config.json", "selected_config_sha256"),
        (directory / "candidate/model.joblib", "model_sha256"),
        (directory / "candidate/references.joblib", "references_sha256"),
        (Path(frozen["feature_path"]), "feature_sha256"),
        (Path(frozen["split_manifest_path"]), "split_manifest_sha256"),
    ]
    for path, key in checks:
        if _digest(path) != frozen[key]:
            raise ValueError("Frozen artifact changed: " + str(path))
    receipt = directory / "final_evaluation_started.json"
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(
            dict(
                freeze_sha256=_digest(directory / "freeze.json"),
                started_at=pd.Timestamp.now(tz="UTC").isoformat(),
            ),
            handle,
            indent=2,
        )
    try:
        configuration = json.loads((directory / "selected_config.json").read_text())
        features = pd.read_csv(
            frozen["feature_path"], dtype={"series_id": "string", "map_key": "string"}
        )
        features.series_start = pd.to_datetime(features.series_start, utc=True, format="ISO8601")
        end = pd.Timestamp(frozen["final_end"], tz="UTC")
        test = features.loc[features.series_start.ge(CUTOFF) & features.series_start.lt(end)].copy()
        manifest = pd.read_csv(frozen["split_manifest_path"], dtype={"map_key": "string"})
        reserved = manifest.loc[
            manifest.fold.eq("final")
            & manifest.horizon.eq(configuration["horizon"])
            & manifest.split.eq("reserved_test"),
            "map_key",
        ]
        if set(test.map_key) != set(reserved) or test.empty or test.map_key.duplicated().any():
            raise ValueError("Final-period cohort does not match the frozen split")
        data = load_research_data(root, development_end=frozen["final_end"])
        test = _metadata(test, data)
        models = joblib.load(directory / "candidate/references.joblib")
        models["candidate"] = joblib.load(directory / "candidate/model.joblib")
        predictions = pd.concat(
            [_predictions(test, model).assign(method=label) for label, model in models.items()]
            + [_fixed(test, np.full(len(test), 0.5)).assign(method="chance")],
            ignore_index=True,
        )
        predictions = predictions.assign(fold="final", variant="frozen")
        result_dir = directory / "final_evaluation"
        result_dir.mkdir(exist_ok=False)
        predictions.to_csv(
            result_dir / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
        )
        metrics = evaluate_predictions(predictions)
        metrics.to_csv(result_dir / "metrics.csv", index=False)
        paired_loss_intervals(predictions, reference="ridge_reference").to_csv(
            result_dir / "paired_intervals.csv", index=False
        )
        bins, diagnostics = calibration_diagnostics(predictions, bins=frozen["calibration_bins"])
        bins.to_csv(result_dir / "calibration_bins.csv", index=False)
        diagnostics.to_csv(result_dir / "calibration_diagnostics.csv", index=False)
        summary = dict(
            status="complete",
            final_outcomes_evaluated=True,
            test_maps=len(test),
            test_series=test.series_id.nunique(),
            no_refitting=True,
            freeze_sha256=_digest(directory / "freeze.json"),
            conclusion_scope="Selected wanted maps; retrospective eligibility and map-observation selection still apply.",
        )
        save_json(result_dir / "summary.json", _safe_json(summary))
        return summary
    except Exception as error:
        save_json(
            directory / "final_evaluation_error.json",
            dict(
                error_type=type(error).__name__,
                message=str(error),
                retry_policy="No automatic retry. Review the recorded failure without selecting on exposed outcomes.",
            ),
        )
        raise
