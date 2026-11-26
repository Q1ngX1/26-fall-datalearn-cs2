"""Integrity checks for resumable Part II training cases and feature variants."""

from __future__ import annotations

from contextlib import contextmanager
import errno
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl

import pandas as pd


DEVELOPMENT_END = pd.Timestamp("2026-07-01", tz="UTC")
OUTPUTS = ("feature_snapshots.csv", "split_manifest.csv.gz", "inner_split_manifest.csv.gz")
VARIANT_CHECKSUMS = "variant_checksums.json"


class ArtifactIntegrityError(ValueError):
    """A persisted artifact does not match its provenance or checksum."""


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(path):
    with Path(path).open("rb") as handle:
        return _sha256_stream(handle)


def _sha256_stream(handle):
    digest = sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def code_fingerprint(paths):
    """Return sorted path-to-SHA256 mappings for the supplied files."""
    return {str(path): _sha(path) for path in sorted(map(Path, paths))}


def dataframe_fingerprint(frame, columns=None):
    """Hash values, row order, index, selected column order and dtypes."""
    data = frame if columns is None else frame.loc[:, columns]
    schema = {
        "columns": [repr(column) for column in data.columns],
        "dtypes": [repr(dtype) for dtype in data.dtypes],
        "index_names": [repr(name) for name in data.index.names],
        "index_dtypes": [repr(data.index.get_level_values(i).dtype) for i in range(data.index.nlevels)],
    }
    rows = pd.util.hash_pandas_object(data, index=True, categorize=False).to_numpy(dtype="<u8")
    digest = sha256(_json_bytes(schema))
    digest.update(rows.tobytes())
    # pandas can hash object sentinels like None and their string spellings alike.
    digest.update(data.isna().to_numpy(dtype="uint8").tobytes())
    for level in range(data.index.nlevels):
        digest.update(data.index.get_level_values(level).isna().astype("uint8").tobytes())
    for position, dtype in enumerate(data.dtypes):
        if dtype == object:
            types = data.iloc[:, position].map(lambda value: type(value).__qualname__)
            digest.update(_json_bytes(types.tolist()))
    return digest.hexdigest()


def _read_json(path):
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactIntegrityError(f"Cannot read artifact {path}") from error
    if not isinstance(value, dict):
        raise ArtifactIntegrityError(f"Expected a JSON object in {path}")
    return value


def _write_json_atomic(path, value):
    binary = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(binary)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
        else:
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _software_versions():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "xgboost"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


class CaseStore:
    """Store one checksummed JSON object per complete deterministic fit."""

    def __init__(self, run_dir, code_paths=()):
        self.directory = Path(run_dir) / "cases"
        self.code_paths = (Path(__file__), *map(Path, code_paths))

    def get_or_compute(self, key, compute):
        if not isinstance(key, dict):
            raise TypeError("A checkpoint key must be a JSON object")
        identity = {
            "schema": 1,
            "key": key,
            "code_sha256": code_fingerprint(self.code_paths),
            "versions": _software_versions(),
        }
        identity_hash = sha256(_json_bytes(identity)).hexdigest()
        path = self.directory / f"{identity_hash}.json"
        with _lock(path.with_suffix(".lock")):
            if path.exists():
                record = _read_json(path)
                payload = record.get("payload")
                try:
                    valid = (
                        _json_bytes(record.get("identity")) == _json_bytes(identity)
                        and isinstance(payload, dict)
                        and sha256(_json_bytes(payload)).hexdigest() == record.get("payload_sha256")
                    )
                except (TypeError, ValueError) as error:
                    raise ArtifactIntegrityError(f"Invalid checkpoint {path}") from error
                if not valid:
                    raise ArtifactIntegrityError(f"Checkpoint identity or checksum mismatch in {path}")
                return payload

            payload = compute()
            if not isinstance(payload, dict):
                raise TypeError("A checkpoint payload must be a JSON object")
            binary = _json_bytes(payload)
            _write_json_atomic(
                path,
                {
                    "identity": identity,
                    "payload": payload,
                    "payload_sha256": sha256(binary).hexdigest(),
                },
            )
            return json.loads(binary)


class VariantStore:
    """Read checksum-verified preparation outputs, optionally building alternatives."""

    def __init__(self, repo_root, run_dir):
        self.repo_root = Path(repo_root).resolve()
        self.run_dir = Path(run_dir)
        self.directory = self.repo_root / "data/processed/part2_variants"

    def _source_paths(self):
        return {
            str(path.relative_to(self.repo_root))
            for folder in ("11.13 William", "Final csv")
            for path in (self.repo_root / folder).glob("*.csv")
        } | {
            name
            for name in (
                "data/annotations/player_biographies.csv",
                "data/annotations/verified_communications.csv",
            )
            if (self.repo_root / name).is_file()
        }

    def _verify_hashes(self, directory, hashes, description):
        if not isinstance(hashes, dict) or not hashes:
            raise ArtifactIntegrityError(f"Missing {description} hashes")
        for name, expected in hashes.items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file() or _sha(path) != expected:
                raise ArtifactIntegrityError(f"{description} checksum mismatch for {path}")

    def _verify_run_manifest(self, path, config):
        manifest = _read_json(path)
        if manifest.get("feature_config") != config:
            raise ArtifactIntegrityError(f"Feature configuration mismatch in {path}")
        source_hashes = manifest.get("input_files_sha256")
        self._verify_hashes(self.repo_root, source_hashes, "Source")
        if set(source_hashes) != self._source_paths():
            raise ArtifactIntegrityError(f"Source inventory mismatch in {path}")
        code_hashes = manifest.get("pipeline_sha256")
        if isinstance(code_hashes, dict):
            # Only modules used to prepare features bind this fingerprint.
            study_only = {
                "src/adjusted_kd.py", "src/compute_runtime.py",
                "src/eda_analysis.py", "src/research_data.py",
            }
            code_hashes = {
                name: digest
                for name, digest in code_hashes.items()
                if name not in study_only and not name.startswith("src/part2_")
            }
        self._verify_hashes(self.repo_root, code_hashes, "Preparation code")
        return manifest

    def _load(self, directory, report_path, config, prepared=False):
        manifest = self._verify_run_manifest(report_path, config)
        if prepared:
            dataset = _read_json(directory / "dataset_manifest.json")
            try:
                hashes = {
                    entry["path"]: entry["sha256"]
                    for entry in dataset["files"]
                    if entry["path"] in OUTPUTS
                }
            except (KeyError, TypeError) as error:
                raise ArtifactIntegrityError("Malformed prepared dataset manifest") from error
        else:
            integrity = _read_json(directory / VARIANT_CHECKSUMS)
            if _sha(report_path) != integrity.get("run_manifest_sha256"):
                raise ArtifactIntegrityError(f"Run manifest checksum mismatch for {report_path}")
            hashes = integrity.get("output_sha256")
        if not isinstance(hashes, dict) or set(hashes) != set(OUTPUTS):
            raise ArtifactIntegrityError(f"Missing variant output checksums in {directory}")
        self._verify_hashes(directory, hashes, "Feature output")

        feature_path = directory / OUTPUTS[0]
        try:
            features, outer, inner = [
                pd.read_csv(directory / name, dtype={"series_id": "string", "map_key": "string"})
                for name in OUTPUTS
            ]
            for frame in (features, outer, inner):
                if frame.empty:
                    raise ArtifactIntegrityError(f"Empty feature or split table in {directory}")
                frame["series_start"] = pd.to_datetime(frame.series_start, utc=True, format="ISO8601")
                if frame.series_start.isna().any() or frame[["series_id", "map_key"]].isna().any().any():
                    raise ArtifactIntegrityError("Missing series timestamp, series ID or map key")
            for frame in (outer, inner):
                frame["model_fit_cutoff"] = pd.to_datetime(
                    frame.model_fit_cutoff, utc=True, format="ISO8601"
                )
                if frame.model_fit_cutoff.isna().any():
                    raise ArtifactIntegrityError("Missing fit cutoff in split manifest")
                training = frame.loc[frame.split.eq("train")]
                available = training.series_start + pd.Timedelta(
                    hours=config["availability_delay_hours"]
                )
                if not available.lt(training.model_fit_cutoff).all():
                    raise ArtifactIntegrityError("Unavailable training labels in split manifest")
            for frame, keys in (
                (features, ["map_key"]),
                (outer, ["fold", "horizon", "map_key"]),
                (inner, ["fold", "horizon", "inner_id", "map_key"]),
            ):
                if frame.duplicated(keys).any():
                    raise ArtifactIntegrityError(f"Duplicate keys in {directory}: {keys}")
            for name, value in config.items():
                if name == "prior_days":
                    continue
                column = features[name]
                valid = column.isna().all() if value is None else column.eq(value).fillna(False).all()
                if not valid:
                    raise ArtifactIntegrityError(f"Mixed or incorrect {name} in {feature_path}")
        except ArtifactIntegrityError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ArtifactIntegrityError(f"Malformed feature tables in {directory}") from error

        features = features.loc[features.series_start.lt(DEVELOPMENT_END)].reset_index(drop=True)
        return {
            "features": features,
            "outer": outer,
            "inner": inner,
            "manifest": {**manifest, "output_sha256": hashes},
            "feature_path": feature_path,
        }

    def get(self, player_days=90, half_life=None, delay_hours=24, pseudo_rounds=100, *, build=False):
        if player_days not in (30, 60, 90, 180) or delay_hours not in (24, 48):
            raise ValueError("Unsupported player window or availability delay")
        if (
            not math.isfinite(pseudo_rounds)
            or pseudo_rounds <= 0
            or (half_life is not None and (not math.isfinite(half_life) or half_life <= 0))
        ):
            raise ValueError("Pseudo-rounds and any half-life must be positive")
        config = {
            "player_days": int(player_days),
            "half_life_days": None if half_life is None else float(half_life),
            "availability_delay_hours": int(delay_hours),
            "pseudo_rounds": float(pseudo_rounds),
            "prior_days": 365,
        }
        if config == {
            "player_days": 90,
            "half_life_days": None,
            "availability_delay_hours": 24,
            "pseudo_rounds": 100,
            "prior_days": 365,
        }:
            return self._load(
                self.repo_root / "data/prepared",
                self.repo_root / "reports/rain_data_v2/run_manifest.json",
                config,
                prepared=True,
            )

        identifier = sha256(_json_bytes(config)).hexdigest()
        directory = self.directory / identifier
        report_path = directory / "reports/run_manifest.json"
        if not self.directory.exists() and not build:
            return None
        with _lock(self.directory / f"{identifier}.lock"):
            if directory.exists():
                try:
                    return self._load(directory, report_path, config)
                except ArtifactIntegrityError:
                    if not build:
                        raise
            if not build:
                return None
            with tempfile.TemporaryDirectory(dir=self.directory, prefix=".building-") as staging:
                staged = Path(staging) / "variant"
                staged_reports = staged / "reports"
                command = [
                    sys.executable,
                    str(self.repo_root / "scripts/prepare_data.py"),
                    "--no-publish",
                    "--player-days",
                    str(config["player_days"]),
                    "--delay-hours",
                    str(config["availability_delay_hours"]),
                    "--pseudo-rounds",
                    str(config["pseudo_rounds"]),
                    "--output",
                    str(staged),
                    "--reports",
                    str(staged_reports),
                ]
                if half_life is not None:
                    command.extend(("--half-life", str(config["half_life_days"])))
                subprocess.run(command, cwd=self.repo_root, check=True)
                staged_manifest = staged_reports / "run_manifest.json"
                _write_json_atomic(
                    staged / VARIANT_CHECKSUMS,
                    {
                        "run_manifest_sha256": _sha(staged_manifest),
                        "output_sha256": {name: _sha(staged / name) for name in OUTPUTS},
                    },
                )
                self._load(staged, staged_manifest, config)
                if directory.exists():
                    directory.rename(Path(staging) / "stale")
                staged.rename(directory)
            return self._load(directory, report_path, config)
