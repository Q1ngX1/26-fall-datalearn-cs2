"""Finite, resumable Part II development studies. Never evaluates the final holdout.

The debug profile uses synthetic observations only. Standard/extended runs are
explicit opt-ins intended for the teammate's machine; the archived pilot is not
silently reused as evidence for this protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .features import FEATURE_BLOCKS, QUALITY_FEATURES
from .part2_artifacts import CaseStore, VariantStore, dataframe_fingerprint
from .part2_evaluation import (
    probability_metrics,
    evaluate_predictions,
    paired_loss_intervals,
    calibration_diagnostics,
    fit_temperature,
    apply_temperature,
)
from .part2_protocol import (
    PROTOCOL_VERSION,
    SEED,
    METHODS,
    HORIZONS,
    PLAYER_WINDOWS,
    StudyModel,
    FitFailure,
    grid,
    dimension_diagnostics,
)
from .research_data import DEVELOPMENT_END, load_research_data, project_root, save_json

LL_TOLERANCE = 0.005
BRIER_TOLERANCE = 0.005
CUTOFF = pd.Timestamp(DEVELOPMENT_END, tz="UTC")
DEFAULT_STUDIES = ("reference", "windows", "models", "robustness", "opponent")
KEY_COLUMNS = ["map_key", "series_id", "series_start", "y"]


def _safe_json(value):
    """Keep missing diagnostics explicit in strict, portable JSON."""
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def split_frames(features, manifest, fold, horizon, inner_id=None):
    rows = manifest.loc[manifest.fold.eq(fold) & manifest.horizon.eq(horizon)]
    if inner_id is not None:
        rows = rows.loc[rows.inner_id.eq(inner_id)]
    if rows.empty:
        raise ValueError(f"Missing split {fold}/{horizon}/{inner_id}")
    indexed = features.set_index("map_key", drop=False)

    def subset(kind):
        keys = rows.loc[rows.split.eq(kind), "map_key"]
        absent = set(keys).difference(indexed.index)
        if absent:
            raise ValueError(f"Split references {len(absent)} absent development maps")
        return indexed.loc[keys].reset_index(drop=True)

    train, valid = subset("train"), subset("validation")
    cutoff = rows.model_fit_cutoff.iloc[0]
    if len(rows.model_fit_cutoff.unique()) != 1:
        raise ValueError("Mixed fit cutoffs")
    if features.availability_delay_hours.nunique() != 1:
        raise ValueError("Mixed feature availability delays")
    if set(train.series_id).intersection(valid.series_id):
        raise ValueError("A series crosses the split")
    delay = float(features.availability_delay_hours.iloc[0])
    if not (train.series_start + pd.Timedelta(hours=delay)).lt(cutoff).all():
        raise ValueError("A training label is not available at the model-fit cutoff")
    if len(valid) and (
        not valid.series_start.ge(cutoff).all() or not valid.series_start.lt(CUTOFF).all()
    ):
        raise ValueError("Invalid or final-period development evaluation")
    return train, valid, cutoff


def choose_simple(table, order, name_column):
    """New development rule: within 0.005 LL and 0.005 Brier, prefer simplicity."""
    if table.empty:
        raise FitFailure("No valid candidates remain")
    table = table.loc[np.isfinite(table.log_loss) & np.isfinite(table.brier)].copy()
    if table.empty:
        raise FitFailure("No valid candidates remain")
    best = table.sort_values(["log_loss", "brier"], kind="stable").iloc[0]
    eligible = table.loc[
        table.log_loss.le(best.log_loss + LL_TOLERANCE) & table.brier.le(best.brier + BRIER_TOLERANCE)
    ].copy()
    priority = {name: index for index, name in enumerate(order)}
    eligible["priority"] = eligible[name_column].map(priority).fillna(len(priority))
    return eligible.sort_values(["priority", "log_loss", "brier"], kind="stable").iloc[0].to_dict()


def _loss_summary(frame):
    return probability_metrics(frame.y, frame.p)


def _metadata(features, data):
    meta = data.maps[
        [
            c
            for c in [
                "map_key",
                "event_id",
                "map_name_clean",
                "tournament",
                "map_pool_id",
                "venue_type",
                "review_status",
                "stage_band",
            ]
            if c in data.maps
        ]
    ].drop_duplicates("map_key")
    out = features.merge(meta, on="map_key", how="left", validate="one_to_one")
    if "event_id" not in out:
        out["event_id"] = pd.NA
    if "map_name" not in out:
        out["map_name"] = out.map_name_clean
    return out


def _predictions(frame, model):
    columns = [c for c in KEY_COLUMNS + ["event_id", "map_name"] if c in frame]
    result = frame[columns].copy()
    for name, values in model.probabilities(frame).items():
        result[name] = values
    result.series_start = result.series_start.astype(str)
    return result


def _fixed(frame, p):
    result = frame[[c for c in KEY_COLUMNS + ["event_id", "map_name"] if c in frame]].copy()
    result.series_start = result.series_start.astype(str)
    result["q"], result["q_swapped"] = p, 1 - np.asarray(p)
    result["p"], result["p_swapped"] = p, 1 - np.asarray(p)
    return result


@dataclass
class Study:
    root: Path
    run_dir: Path
    profile: str
    device: str
    workers: int
    resume: bool

    def __post_init__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.data = load_research_data(self.root)
        code = [
            self.root / "src" / name
            for name in [
                "part2_pipeline.py",
                "part2_protocol.py",
                "part2_features.py",
                "part2_evaluation.py",
                "adjusted_kd.py",
                "features.py",
                "preprocessing.py",
            ]
        ]
        self.cache = CaseStore(self.run_dir, code_paths=code)
        self.variants = VariantStore(self.root, self.run_dir)
        self.baseline = self.variant(90, None)
        self.predictions, self.states, self.tuning, self.status, self.completed_studies = (
            [],
            [],
            [],
            [],
            [],
        )
        self.selected = dict(
            player_days=90,
            half_life=None,
            delay_hours=24,
            pseudo_rounds=100,
            horizon="2025plus",
            block="D_available",
            method="ridge",
            parameters={"lambda": 0.01},
        )
        self.history = None

    def variant(self, days=90, half=None, delay=24, pseudo=100, build=False):
        value = self.variants.get(
            player_days=days, half_life=half, delay_hours=delay, pseudo_rounds=pseudo, build=build
        )
        if value is None:
            raise FileNotFoundError("Feature variant is not built")
        value = dict(value)
        value["features"] = _metadata(value["features"], self.data)
        if hasattr(self, "baseline"):
            expected = (
                self.baseline["features"][KEY_COLUMNS].sort_values("map_key").reset_index(drop=True)
            )
            actual = value["features"][KEY_COLUMNS].sort_values("map_key").reset_index(drop=True)
            if not actual.equals(expected):
                raise ValueError(
                    "The feature variant changed development map membership, time or labels"
                )
        return value

    def get_history(self):
        if self.history is None:
            from .part2_features import HistoryData

            self.history = HistoryData.load(self.root)
        return self.history

    def log(self, message):
        print(message, flush=True)
        with (self.run_dir / "progress.log").open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    def case(self, train, valid, columns, method, parameters, seed=SEED):
        if train.empty or valid.empty:
            return {"status": "not_evaluable", "reason": "Empty split"}
        if set(train.series_id).intersection(valid.series_id):
            raise ValueError("Series leakage")
        if valid.series_start.ge(CUTOFF).any():
            raise ValueError("Part II development cannot evaluate July onward")
        used = list(dict.fromkeys(KEY_COLUMNS + list(columns)))
        valid_columns = used + [c for c in ["event_id", "map_name"] if c in valid and c not in used]
        key = dict(
            protocol=PROTOCOL_VERSION,
            method=method,
            parameters=parameters,
            columns=columns,
            seed=seed,
            workers=self.workers,
            device=self.device if method == "xgboost" else "cpu",
            train=dataframe_fingerprint(train, used),
            valid=dataframe_fingerprint(valid, valid_columns),
        )

        def compute():
            start = time.monotonic()
            try:
                with threadpool_limits(limits=self.workers):
                    model = StudyModel(
                        method, parameters, list(columns), seed, self.workers, self.device
                    ).fit(train)
                    predictions = _predictions(valid, model)
                return _safe_json(
                    dict(
                        status="ok",
                        predictions=predictions.to_dict("records"),
                        state=model.state(),
                        elapsed_seconds=time.monotonic() - start,
                    )
                )
            except FitFailure as error:
                return dict(status="failed", reason=str(error), elapsed_seconds=time.monotonic() - start)

        return self.cache.get_or_compute(key, compute) if self.resume else compute()

    def record(self, result, method, fold, variant, **context):
        if result["status"] != "ok":
            self.status.append(
                dict(
                    study=variant,
                    method=method,
                    fold=fold,
                    **context,
                    status=result["status"],
                    reason=result.get("reason"),
                )
            )
            return None
        frame = pd.DataFrame(result["predictions"]).assign(method=method, fold=fold, variant=variant)
        self.predictions.append(frame)
        self.states.append(
            {**result["state"], "method": method, "fold": fold, "variant": variant, **context}
        )
        return frame

    def tune(self, variant, fold, horizon, columns, method, label):
        rows = variant["inner"]
        ids = sorted(rows.loc[rows.fold.eq(fold) & rows.horizon.eq(horizon), "inner_id"].unique())
        if not ids:
            raise ValueError("No inner chronological validation prefixes")
        candidates = []
        for parameters in grid(method, self.profile):
            outputs, complete = [], True
            for inner_id in ids:
                train, valid, _ = split_frames(variant["features"], rows, fold, horizon, inner_id)
                result = self.case(train, valid, columns, method, parameters)
                entry = dict(
                    stage=label,
                    fold=fold,
                    inner_id=inner_id,
                    method=method,
                    parameters=json.dumps(parameters, sort_keys=True),
                    status=result["status"],
                )
                if result["status"] == "ok":
                    predictions = pd.DataFrame(result["predictions"])
                    entry.update(_loss_summary(predictions))
                    outputs.append(predictions)
                else:
                    entry["reason"] = result.get("reason")
                    complete = False
                self.tuning.append(entry)
            if complete and len(outputs) == len(ids):
                candidates.append(dict(parameters=parameters, **_loss_summary(pd.concat(outputs))))
        if not candidates:
            raise FitFailure(f"All inner candidates failed: {label}/{fold}/{method}")
        winner = min(candidates, key=lambda item: (item["log_loss"], item["brier"]))
        return winner["parameters"]

    def outer(self, variant, method, parameters, columns, label, fold, **context):
        train, valid, _ = split_frames(
            variant["features"], variant["outer"], fold, self.selected["horizon"]
        )
        result = self.case(train, valid, columns, method, parameters)
        return self.record(result, method, fold, label, **context)

    def references(self):
        self.log("Reference studies: fixed ridge, unpenalized logistic, form and 0.5.")
        prevalence = []
        for fold in ["A", "B"]:
            train, valid, _ = split_frames(
                self.baseline["features"], self.baseline["outer"], fold, "2025plus"
            )
            for method, columns, par in [
                ("ridge", FEATURE_BLOCKS["D_available"], {"lambda": 0.01}),
                ("logistic", FEATURE_BLOCKS["D_available"], {}),
                ("form", ["form_diff"], {}),
            ]:
                self.record(self.case(train, valid, columns, method, par), method, fold, "reference")
            self.predictions.append(
                _fixed(valid, np.full(len(valid), 0.5)).assign(
                    method="chance", fold=fold, variant="reference"
                )
            )
            prevalence.append(
                dict(
                    fold=fold,
                    train_prevalence=float(train.y.mean()),
                    diagnostic_only=True,
                    **probability_metrics(valid.y, np.full(len(valid), train.y.mean())),
                )
            )
        pd.DataFrame(prevalence).to_csv(
            self.run_dir / "orientation_prevalence_diagnostic.csv", index=False
        )

    def windows(self):
        self.log(
            "Window study: seven player windows × six requested training horizons; identical cohorts reuse caches."
        )
        rows, per_fold = [], []
        for days, half in PLAYER_WINDOWS:
            variant = self.variant(days, half, build=True)
            for horizon in HORIZONS:
                outputs, signatures, full, earliest = [], [], [], []
                for fold in ["A", "B"]:
                    train, valid, _ = split_frames(variant["features"], variant["outer"], fold, horizon)
                    ref_valid = split_frames(
                        self.baseline["features"], self.baseline["outer"], fold, "2025plus"
                    )[1]
                    if set(valid.map_key) != set(ref_valid.map_key):
                        raise ValueError("Window study changed evaluation cases")
                    signatures.append(dataframe_fingerprint(train, ["map_key"]))
                    m = variant["outer"].loc[
                        variant["outer"].fold.eq(fold) & variant["outer"].horizon.eq(horizon)
                    ]
                    full.append(bool(m.full_horizon_available.all()))
                    earliest.append(str(train.series_start.min()))
                    result = self.case(
                        train, valid, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01}
                    )
                    diagnostics = dict(
                        player_days=days,
                        half_life=half,
                        horizon=horizon,
                        fold=fold,
                        actual_train_maps=len(train),
                        actual_train_series=train.series_id.nunique(),
                        validation_maps=len(valid),
                        cohort_sha256=signatures[-1],
                        full_requested_calendar_span=full[-1],
                        actual_first_training_start=earliest[-1],
                        status=result["status"],
                        reason=result.get("reason"),
                    )
                    if result["status"] == "ok":
                        prediction = pd.DataFrame(result["predictions"])
                        outputs.append(prediction)
                        diagnostics.update(_loss_summary(prediction))
                    per_fold.append(diagnostics)
                if len(outputs) == 2:
                    rows.append(
                        dict(
                            player_days=days,
                            half_life=half,
                            horizon=horizon,
                            cohort_signature="/".join(signatures),
                            full_requested_horizon=all(full),
                            actual_first_training_start="/".join(earliest),
                            **_loss_summary(pd.concat(outputs)),
                        )
                    )
        table = pd.DataFrame(rows)
        if table.empty:
            raise FitFailure("No valid window/horizon comparisons")
        table["choice"] = table.apply(lambda q: f"{q.player_days}:{q.half_life}:{q.horizon}", axis=1)
        # Prefer the reference window; a fixed 2025 start accurately names the available target cohort.
        preference = table.assign(
            window_priority=(table.player_days.ne(90) | table.half_life.notna()).astype(int),
            horizon_priority=table.horizon.map(
                {"2025plus": 0, "12m": 1, "6m": 2, "2024plus": 3, "18m": 4, "24m": 5}
            ),
        )
        order = preference.sort_values(["window_priority", "horizon_priority"]).choice.tolist()
        selected = choose_simple(table, order, "choice")
        self.selected.update(
            player_days=int(selected["player_days"]),
            half_life=None if pd.isna(selected["half_life"]) else float(selected["half_life"]),
            horizon=selected["horizon"],
        )
        table["selected"] = table.choice.eq(selected["choice"])
        table.to_csv(self.run_dir / "window_study.csv", index=False)
        pd.DataFrame(per_fold).to_csv(self.run_dir / "window_by_fold.csv", index=False)
        self.status.append(
            dict(
                study="windows",
                status="development_selection",
                reason="Repeated A/B development selection, not independent validation; aliased cohorts cannot establish a true 24-month optimum.",
            )
        )

    def selected_variant(self):
        return self.variant(self.selected["player_days"], self.selected["half_life"], build=True)

    def models(self):
        self.log(
            "Model study: inner chronological tuning, A–D ablations, then seven estimator families."
        )
        variant = self.selected_variant()
        block_outputs, rows = {}, []
        for block, columns in FEATURE_BLOCKS.items():
            outputs = []
            for fold in ["A", "B"]:
                par = self.tune(variant, fold, self.selected["horizon"], columns, "ridge", block)
                result = self.outer(variant, "ridge", par, columns, "block:" + block, fold)
                if result is not None:
                    outputs.append(result)
            if len(outputs) == 2:
                block_outputs[block] = pd.concat(outputs)
                rows.append(dict(block=block, **_loss_summary(block_outputs[block])))
        block_table = pd.DataFrame(rows)
        chosen_block = choose_simple(block_table, list(FEATURE_BLOCKS), "block")["block"]
        self.selected["block"] = chosen_block
        block_table["selected"] = block_table.block.eq(chosen_block)
        block_table.to_csv(self.run_dir / "block_ablation.csv", index=False)
        columns, methods = FEATURE_BLOCKS[chosen_block], list(METHODS)
        if self.profile == "extended":
            try:
                from .compute_runtime import resolve_xgboost_device
                import_module("xgboost")  # Check native library availability before scheduling fits.
                self.device = resolve_xgboost_device(self.device)
                methods.append("xgboost")
            except (ImportError, RuntimeError, OSError, ValueError) as error:
                if self.device == "cuda":
                    raise
                self.status.append(
                    dict(study="xgboost", status="not_installed_or_unsupported", reason=str(error))
                )
        outputs, rows = [], []
        for method in methods:
            self.log("Tuning estimator: " + method)
            completed = []
            for fold in ["A", "B"]:
                try:
                    par = self.tune(variant, fold, self.selected["horizon"], columns, method, "families")
                except FitFailure as error:
                    self.status.append(
                        dict(
                            study="models", method=method, fold=fold, status="failed", reason=str(error)
                        )
                    )
                    continue
                result = self.outer(variant, method, par, columns, "models", fold)
                if result is not None:
                    completed.append(result)
            if len(completed) == 2:
                combined = pd.concat(completed)
                outputs.append(combined)
                rows.append(dict(method=method, **_loss_summary(combined)))
        table = pd.DataFrame(rows)
        selected = choose_simple(
            table, ["ridge", "logistic", "lasso", "pca", "spline", "rf", "gb", "xgboost"], "method"
        )
        self.selected["method"] = selected["method"]
        table["selected"] = table.method.eq(selected["method"])
        table.to_csv(self.run_dir / "model_comparison.csv", index=False)
        if outputs:
            combined = pd.concat(outputs, ignore_index=True)
            if "ridge" in set(combined.method):
                paired_loss_intervals(combined, reference="ridge", replicates=2000).to_csv(
                    self.run_dir / "paired_intervals.csv", index=False
                )
        train, _, _ = split_frames(variant["features"], variant["outer"], "A", self.selected["horizon"])
        save_json(self.run_dir / "dimension_diagnostics.json", dimension_diagnostics(train, columns))
        self._lasso_stability()

    def _lasso_stability(self):
        signs = []
        for state in self.states:
            if state["method"] != "lasso" or state["variant"] != "models":
                continue
            for name, coefficient in (state.get("coefficients") or {}).items():
                signs.append(
                    dict(
                        fold=state["fold"],
                        predictor=name,
                        coefficient=coefficient,
                        sign=int(np.sign(coefficient)),
                        selected=abs(coefficient) > 1e-8,
                    )
                )
        pd.DataFrame(signs).to_csv(self.run_dir / "lasso_coefficients.csv", index=False)

    def _matched(self, variant, transformed, name, columns=None, eligible=None, fixed_reference=False):
        """Fixed-parameter sensitivity; ref and challenger always use identical keys."""
        cols = list(columns or FEATURE_BLOCKS[self.selected["block"]])
        for fold in ["A", "B"]:
            train, valid, _ = split_frames(
                variant["features"], variant["outer"], fold, self.selected["horizon"]
            )
            if eligible is not None:
                train = train.loc[train.map_key.isin(eligible)]
                valid = valid.loc[valid.map_key.isin(eligible)]
            if (
                len(train) < 30
                or len(valid) < 20
                or min(train.y.value_counts().reindex([0, 1], fill_value=0)) < 5
            ):
                self.status.append(
                    dict(
                        study=name,
                        fold=fold,
                        status="not_evaluable",
                        reason="Insufficient matched support",
                        train_maps=len(train),
                        validation_maps=len(valid),
                    )
                )
                continue
            method = "ridge" if fixed_reference else self.selected["method"]
            base_cols = (
                FEATURE_BLOCKS["D_available"]
                if fixed_reference
                else FEATURE_BLOCKS[self.selected["block"]]
            )
            par = (
                {"lambda": 0.01}
                if fixed_reference
                else self.tune(
                    variant,
                    fold,
                    self.selected["horizon"],
                    base_cols,
                    method,
                    "sensitivity_fixed_params",
                )
            )
            index = transformed.set_index("map_key", drop=False)
            changed_train, changed_valid = (
                index.loc[train.map_key].reset_index(drop=True),
                index.loc[valid.map_key].reset_index(drop=True),
            )
            for label, a, b, features in [
                (name + ":control", train, valid, base_cols),
                (name + ":challenger", changed_train, changed_valid, cols),
            ]:
                self.record(self.case(a, b, features, method, par), method, fold, label)

    def robustness(self):
        from .part2_features import roster_features, raw_history_features, sealed_event_features

        self.log(
            "Robustness: matched cohorts, own delay manifests, roster rules, raw-history gate and sealed events."
        )
        variant, hist = self.selected_variant(), self.get_history()
        features, columns = variant["features"], FEATURE_BLOCKS[self.selected["block"]]
        # The 48h manifest excludes labels between cutoff−48h and cutoff−24h.
        # Both controls use the 48h cohort so the contrast does not mix population and feature changes.
        for delay, pseudo, name in [(48, 100, "delay48"), (24, 50, "r0_50"), (24, 200, "r0_200")]:
            alt = self.variant(
                self.selected["player_days"], self.selected["half_life"], delay, pseudo, build=True
            )
            matched = dict(alt, features=features)
            self._matched(matched, alt["features"], name)
        if QUALITY_FEATURES:
            self._matched(
                variant, features, "without_quality", [c for c in columns if c not in QUALITY_FEATURES]
            )
        for policy in ["exact_five", "four_overlap"]:
            transformed = roster_features(features, hist, policy)
            self._matched(variant, transformed, "roster:" + policy)
        path = variant["feature_path"].parent / "player_feature_snapshots.csv.gz"
        if not path.exists():
            path = variant["feature_path"].parent / "player_feature_snapshots.csv"
        raw = raw_history_features(features, path, hist)
        self._matched(
            variant,
            raw,
            "raw_sufficient_history",
            eligible=set(raw.loc[raw.audit_sufficient_raw_history, "map_key"]),
        )
        self.status.append(
            dict(
                study="raw_sufficient_history",
                status="coverage",
                eligible_maps=int(raw.audit_sufficient_raw_history.sum()),
                all_development_maps=len(raw),
                reason="All ten players, all four metrics: ≥20 valid maps and ≥400 valid rounds; primary population is unchanged.",
            )
        )
        for fold in ["A", "B"]:
            train, valid, _ = split_frames(features, variant["outer"], fold, self.selected["horizon"])
            method = self.selected["method"]
            par = self.tune(variant, fold, self.selected["horizon"], columns, method, "seed_sensitivity")
            for seed in [SEED + 1, SEED + 2]:
                self.record(
                    self.case(train, valid, columns, method, par, seed),
                    method,
                    fold,
                    "seed:" + str(seed),
                )
            self._temperature(variant, fold)
        # Predeclared largest validation event per fold uses counts, never its outcomes.
        for fold in ["A", "B"]:
            train, valid, _ = split_frames(features, variant["outer"], fold, self.selected["horizon"])
            event_counts = valid.tournament.dropna().value_counts()
            if event_counts.empty:
                continue
            event = sorted(event_counts.index, key=lambda e: (-event_counts[e], e))[0]
            holdout = valid.loc[valid.tournament.eq(event)]
            train = train.loc[~train.tournament.eq(event)]
            if len(holdout) < 20:
                self.status.append(
                    dict(
                        study="sealed_event",
                        fold=fold,
                        status="not_evaluable",
                        reason="Largest event has <20 maps",
                    )
                )
                continue
            target = pd.concat([train, holdout], ignore_index=True)
            cfg = dict(
                player_days=self.selected["player_days"],
                half_life_days=self.selected["half_life"],
                availability_delay_hours=24,
                pseudo_rounds=100,
            )
            changed, lineage = sealed_event_features(target, hist, [event], cfg)
            changed = _metadata(changed, self.data).set_index("map_key", drop=False)
            for label, a, b in [
                ("control", train, holdout),
                ("sealed", changed.loc[train.map_key], changed.loc[holdout.map_key]),
            ]:
                self.record(
                    self.case(a, b, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01}),
                    "ridge",
                    fold,
                    "sealed_event:" + label,
                    event=event,
                    lineage=lineage,
                )
        self._earlier_backtests(variant)
        self._warmup(variant)
        self._strata(variant)

    def _warmup(self, variant):
        columns = FEATURE_BLOCKS["D_available"]
        for fold in ["A", "B"]:
            train, valid, _ = split_frames(
                variant["features"], variant["outer"], fold, self.selected["horizon"]
            )
            eligible_train = train.loc[train.archive_left_censored_any.eq(0)]
            eligible_valid = valid.loc[valid.archive_left_censored_any.eq(0)]
            self.status.append(
                dict(
                    study="full_warmup",
                    fold=fold,
                    status="coverage",
                    all_training_maps=len(train),
                    full_warmup_training_maps=len(eligible_train),
                    matched_validation_maps=len(eligible_valid),
                    reason="Calendar coverage of the archive, not proof of complete player careers. Training population changes intentionally.",
                )
            )
            if len(eligible_train) == len(train) and len(eligible_valid) == len(valid):
                self.status.append(
                    dict(
                        study="full_warmup",
                        fold=fold,
                        status="same_cohort",
                        reason="All selected training and validation maps already satisfy the archive warm-up flag.",
                    )
                )
                continue
            for label, selected_train in [("control", train), ("full_archive", eligible_train)]:
                self.record(
                    self.case(selected_train, eligible_valid, columns, "ridge", {"lambda": 0.01}),
                    "ridge",
                    fold,
                    "full_warmup:" + label,
                )

    def _temperature(self, variant, fold):
        train, valid, cutoff = split_frames(
            variant["features"], variant["outer"], fold, self.selected["horizon"]
        )
        calibration_start = cutoff - pd.Timedelta(days=60)
        delay = pd.Timedelta(hours=24)
        prefix = train.loc[(train.series_start + delay).lt(calibration_start)]
        calibration = train.loc[train.series_start.ge(calibration_start)]
        counts = calibration.y.value_counts().reindex([0, 1], fill_value=0)
        if (
            len(prefix) < 10
            or prefix.y.nunique() != 2
            or len(calibration) < 200
            or counts.min() < 50
            or calibration.series_id.nunique() < 30
        ):
            self.status.append(
                dict(
                    study="temperature",
                    fold=fold,
                    status="not_evaluable",
                    reason="Needs 200 tail maps, 50/class, 30 series",
                )
            )
            return
        # Fixed ridge parameters prevent the calibration outcomes influencing base-model selection.
        model = StudyModel(
            "ridge", {"lambda": 0.01}, FEATURE_BLOCKS["D_available"], SEED, self.workers
        ).fit(prefix)
        fit = fit_temperature(calibration.y, model.probabilities(calibration)["p"])
        predictions = _predictions(valid, model)
        control = predictions.assign(method="ridge", fold=fold, variant="temperature:control")
        predictions["p"] = apply_temperature(predictions.p, fit["temperature"])
        predictions["p_swapped"] = 1 - predictions.p
        self.predictions.extend(
            [control, predictions.assign(method="ridge", fold=fold, variant="temperature:calibrated")]
        )
        self.status.append(
            {
                **fit,
                "study": "temperature",
                "fold": fold,
                "base_fit_maps": len(prefix),
                "calibration_maps": len(calibration),
                "refit_base_after_calibration": False,
            }
        )

    def _earlier_backtests(self, variant):
        f = variant["features"]
        for label, start, end in [
            ("2025Q3", "2025-07-01", "2025-10-01"),
            ("2025Q4", "2025-10-01", "2026-01-01"),
        ]:
            a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
            train = f.loc[(f.series_start + pd.Timedelta(hours=24)).lt(a)]
            valid = f.loc[f.series_start.ge(a) & f.series_start.lt(b)]
            self.record(
                self.case(train, valid, FEATURE_BLOCKS["D_available"], "ridge", {"lambda": 0.01}),
                "ridge",
                label,
                "earlier_backtest",
                limited_target_history=True,
            )

    def _strata(self, variant):
        f, rows = variant["features"], []
        model_frames = [
            p
            for p in self.predictions
            if p.variant.iloc[0] == "models" and p.method.iloc[0] == self.selected["method"]
        ]
        if model_frames:
            predictions = pd.concat(model_frames).merge(
                f.drop(columns=[c for c in KEY_COLUMNS if c != "map_key"]),
                on="map_key",
                suffixes=("", "_feature"),
            )
            predictions["month"] = pd.to_datetime(
                predictions.series_start, utc=True, format="ISO8601"
            ).dt.strftime("%Y-%m")
            # Difference=0 does not imply neither team is cold. Use saved audit counts.
            for col in [
                "month",
                "map_name",
                "map_pool_id",
                "archive_left_censored_any",
                "language_unknown_any",
            ]:
                if col not in predictions:
                    continue
                for value, group in predictions.groupby(col, dropna=False):
                    rows.append(dict(stratum=col, value=str(value), **_loss_summary(group)))
            for name in ["cold_start", "low_history"]:
                available = [c for c in predictions if name in c and c.startswith("audit_")]
                if available:
                    indicator = predictions[available].select_dtypes(include="number").gt(0).any(axis=1)
                    for value in [False, True]:
                        subset = predictions.loc[indicator.eq(value)]
                        if len(subset):
                            rows.append(
                                dict(stratum="any_" + name, value=str(value), **_loss_summary(subset))
                            )
            from .part2_features import roster_features

            roster = roster_features(f, self.get_history(), "organization")
            recent = roster.set_index("map_key").audit_any_unobserved_same_five90
            predictions["no_observed_same_five90"] = predictions.map_key.map(recent)
            snapshot_path = variant["feature_path"].parent / "player_feature_snapshots.csv.gz"
            if not snapshot_path.exists():
                snapshot_path = snapshot_path.with_suffix("")
            snapshots = pd.read_csv(
                snapshot_path, usecols=["series_id", "kd_valid_maps"], dtype={"series_id": "string"}
            )
            low = snapshots.groupby("series_id").kd_valid_maps.min().lt(5)
            predictions["any_low_history"] = predictions.series_id.map(low)
            for col in ["no_observed_same_five90", "any_low_history"]:
                for value, group in predictions.groupby(col, dropna=False):
                    rows.append(dict(stratum=col, value=str(value), **_loss_summary(group)))
            verified = predictions.loc[
                predictions.get("review_status", pd.Series(index=predictions.index, dtype=str)).eq(
                    "verified"
                )
            ]
            if "stage_band" in verified:
                for value, group in verified.groupby("stage_band", dropna=False):
                    rows.append(
                        dict(stratum="verified_stage_band", value=str(value), **_loss_summary(group))
                    )
            if "venue_type" in verified:
                lan = verified.loc[verified.venue_type.astype("string").str.upper().eq("LAN")]
                if len(lan):
                    rows.append(dict(stratum="verified_LAN", value="LAN", **_loss_summary(lan)))
        pd.DataFrame(rows).to_csv(self.run_dir / "stratified_metrics.csv", index=False)
        verified_lan = f.get("review_status", pd.Series(index=f.index, dtype=str)).eq(
            "verified"
        ) & f.get("venue_type", pd.Series(index=f.index, dtype=str)).astype("string").str.upper().eq(
            "LAN"
        )
        self.status.append(
            dict(
                study="verified_LAN",
                status="available_for_strata" if verified_lan.any() else "not_evaluable",
                verified_maps=int(verified_lan.sum()),
                reason="Use only independently verified venue labels; provisional overall stage labels cannot support playoff claims.",
            )
        )
        for variable in ["age_diff", "native_language_diff"]:
            measured = int(f[variable].notna().sum())
            self.status.append(
                dict(
                    study=variable,
                    status="available" if measured else "not_evaluable",
                    measured_maps=measured,
                    total_maps=len(f),
                    reason="No nationality-to-language substitution or invented biographies.",
                )
            )

    def opponent(self):
        from .part2_features import schedule_features, monthly_kd_features

        self.log(
            "Opponent context: schedule-adjusted ridge, with monthly joint-KD research only in extended."
        )
        variant, hist = self.selected_variant(), self.get_history()
        changed, extras = schedule_features(
            variant["features"], hist, self.selected["player_days"], self.selected["half_life"]
        )
        self._matched(
            variant,
            changed,
            "opponent_schedule",
            list(FEATURE_BLOCKS["D_available"]) + extras,
            fixed_reference=True,
        )
        if self.profile != "extended":
            self.status.append(
                dict(
                    study="joint_KD",
                    status="extended_only",
                    reason="Joint likelihood and monthly matched control are implemented; no host real-data fits.",
                )
            )
            return
        kd_states = []
        for days in [90, 180]:
            for penalty in [0.01, 0.1]:
                try:
                    adjusted, monthly, states = monthly_kd_features(
                        variant["features"], hist, days, penalty
                    )
                except RuntimeError as error:
                    self.status.append(
                        dict(
                            study="joint_KD",
                            window=days,
                            penalty=penalty,
                            status="failed",
                            reason=str(error),
                        )
                    )
                    continue
                monthly_variant = dict(variant, features=monthly)
                self._matched(
                    monthly_variant,
                    adjusted,
                    f"jointKD:{days}:{penalty}",
                    fixed_reference=True,
                    columns=FEATURE_BLOCKS["D_available"],
                )
                kd_states.extend(states)
        save_json(self.run_dir / "joint_kd_states.json", _safe_json(kd_states))

    def candidate(self):
        variant = self.selected_variant()
        columns, method = FEATURE_BLOCKS[self.selected["block"]], self.selected["method"]
        parameters = self.tune(
            variant, "final", self.selected["horizon"], columns, method, "candidate_final_prefix"
        )
        manifest = variant["outer"]
        keys = manifest.loc[
            manifest.fold.eq("final")
            & manifest.horizon.eq(self.selected["horizon"])
            & manifest.split.eq("train"),
            "map_key",
        ]
        train = variant["features"].set_index("map_key", drop=False).loc[keys].reset_index(drop=True)
        if not (train.series_start + pd.Timedelta(hours=24)).lt(CUTOFF).all():
            raise ValueError("Final fit includes unavailable labels")
        self.log(
            "Fitting the development-selected candidate on pre-July observations; final outcomes remain unevaluated."
        )
        with threadpool_limits(limits=self.workers):
            model = StudyModel(method, parameters, columns, SEED, self.workers, self.device).fit(train)
        directory = self.run_dir / "candidate"
        directory.mkdir(exist_ok=True)
        model_path = directory / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        with threadpool_limits(limits=self.workers):
            baselines = {
                "ridge_reference": StudyModel(
                    "ridge", {"lambda": 0.01}, FEATURE_BLOCKS["D_available"], SEED, self.workers
                ).fit(train),
                "form_reference": StudyModel("form", {}, ["form_diff"], SEED, self.workers).fit(train),
            }
        baseline_path = directory / "references.joblib"
        joblib.dump(baselines, baseline_path, compress=3)
        self.selected.update(
            parameters=parameters,
            columns=list(columns),
            protocol=PROTOCOL_VERSION,
            seed=SEED,
            training_maps=len(train),
            fit_cutoff=str(CUTOFF),
            feature_path=str(variant["feature_path"].resolve()),
            feature_sha256=sha256(variant["feature_path"].read_bytes()).hexdigest(),
            model_sha256=sha256(model_path.read_bytes()).hexdigest(),
            frozen=False,
            references_sha256=sha256(baseline_path.read_bytes()).hexdigest(),
            final_outcomes_evaluated=False,
            final_period="2026-07-01 <= series_start < 2026-11-08",
        )
        save_json(directory / "fit_state.json", _safe_json(model.state()))
        save_json(self.run_dir / "selected_config.json", _safe_json(self.selected))

    def write(self, run_status="complete"):
        predictions = (
            pd.concat(self.predictions, ignore_index=True) if self.predictions else pd.DataFrame()
        )
        if len(predictions):
            predictions.to_csv(
                self.run_dir / "predictions.csv.gz",
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )
            evaluate_predictions(predictions).to_csv(self.run_dir / "metrics.csv", index=False)
            bins, calibration = calibration_diagnostics(predictions)
            bins.to_csv(self.run_dir / "calibration_bins.csv", index=False)
            calibration.to_csv(self.run_dir / "calibration_diagnostics.csv", index=False)
            self._write_sensitivity_comparisons(predictions)
        pd.DataFrame(self.tuning).to_csv(self.run_dir / "inner_tuning.csv", index=False)
        pd.DataFrame(self.status).to_csv(self.run_dir / "robustness.csv", index=False)
        save_json(self.run_dir / "fit_states.json", _safe_json(self.states))
        result = dict(
            protocol=PROTOCOL_VERSION,
            profile=self.profile,
            dataset_result=True,
            run_status=run_status,
            completed_studies=self.completed_studies,
            development_only=True,
            final_outcomes_evaluated=False,
            predictions=len(predictions),
            run_dir=str(self.run_dir),
            selected=_safe_json(self.selected),
            uncertainty="Development intervals are descriptive after repeated model selection; final evaluation is separate.",
        )
        save_json(self.run_dir / "summary.json", result)
        return result

    def _write_sensitivity_comparisons(self, predictions):
        comparisons = []
        for variant, challenger in predictions.groupby("variant"):
            matched_suffixes = {
                ":challenger": ":control",
                ":sealed": ":control",
                ":calibrated": ":control",
                ":full_archive": ":control",
            }
            for suffix, control_suffix in matched_suffixes.items():
                if not variant.endswith(suffix):
                    continue
                experiment = variant.removesuffix(suffix)
                reference = predictions.loc[predictions.variant.eq(experiment + control_suffix)]
                complete = sorted(set(reference.fold).intersection(challenger.fold))
                if not complete:
                    continue
                a = reference.loc[reference.fold.isin(complete)].assign(
                    method="control", variant=experiment
                )
                b = challenger.loc[challenger.fold.isin(complete)].assign(
                    method="challenger", variant=experiment
                )
                comparisons.append(
                    paired_loss_intervals(pd.concat([a, b]), reference="control").assign(
                        folds=",".join(complete),
                        brier_difference=_loss_summary(b)["brier"] - _loss_summary(a)["brier"],
                    )
                )
        if comparisons:
            pd.concat(comparisons, ignore_index=True).to_csv(
                self.run_dir / "sensitivity_comparisons.csv", index=False
            )


def synthetic_fixture(n=240, seed=SEED):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({name: rng.normal(size=n) for name in FEATURE_BLOCKS["D_available"]})
    for side in [1, 2]:
        for name, mean, sd in [
            ("kd", 1, 0.15),
            ("apr", 0.22, 0.04),
            ("kast", 0.72, 0.05),
            ("adr", 80, 8),
        ]:
            f[f"team{side}_{name}"] = rng.normal(mean, sd, n)
    f["y"] = rng.binomial(1, 1 / (1 + np.exp(-3 * (f.team1_kd - f.team2_kd) - 0.4 * f.form_diff)))
    f["map_key"] = [f"synthetic:{i}" for i in range(n)]
    f["series_id"] = [f"synthetic:{i // 2}" for i in range(n)]
    f["series_start"] = pd.date_range("2025-01-01", periods=(n + 1) // 2, freq="D", tz="UTC").repeat(2)[
        :n
    ]
    f["event_id"], f["map_name"], f["availability_delay_hours"] = "synthetic", "mirage", 24
    return f


def debug_check(run_dir, workers=1):
    """Bounded estimator/inference exercise; numerical scores are not evidence."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    frame = synthetic_fixture()
    train, valid = frame.iloc[:180].copy(), frame.iloc[180:].copy()
    rows = []
    for method in METHODS:
        model = StudyModel(
            method, grid(method, "debug")[0], FEATURE_BLOCKS["D_available"], workers=workers
        ).fit(train)
        predictions = model.probabilities(valid)
        assert np.allclose(predictions["p"] + predictions["p_swapped"], 1, atol=1e-12)
        rows.append(
            dict(
                method=method,
                fit_status="ok",
                train_rows=len(train),
                validation_rows=len(valid),
                max_symmetry_gap=float(np.max(abs(predictions["p"] + predictions["p_swapped"] - 1))),
            )
        )
    pd.DataFrame(rows).to_csv(run_dir / "debug_checks.csv", index=False)
    result = dict(
        protocol=PROTOCOL_VERSION,
        profile="debug",
        synthetic_only=True,
        dataset_result=False,
        fitted_debug_estimators=len(rows),
        final_outcomes_evaluated=False,
        run_dir=str(run_dir),
    )
    save_json(run_dir / "summary.json", result)
    return result


def study_plan(root, profile="standard", studies=DEFAULT_STUDIES, workers=1, device="auto"):
    from .compute_runtime import inspect_runtime
    from .part2_features import roster_continuity_by_lag

    data = load_research_data(root)
    baseline = VariantStore(root, Path(root) / "reports/part2_runs/plan").get()
    features, manifest = baseline["features"], baseline["outer"]
    train, _, _ = split_frames(features, manifest, "A", "2025plus")
    support = []
    for fold in ["A", "B"]:
        for horizon in HORIZONS:
            training, validation, _ = split_frames(features, manifest, fold, horizon)
            specification = manifest.loc[manifest.fold.eq(fold) & manifest.horizon.eq(horizon)].iloc[0]
            signature = sha256("\n".join(sorted(training.map_key)).encode()).hexdigest()
            support.append(
                dict(
                    fold=fold,
                    horizon=horizon,
                    training_maps=len(training),
                    training_series=training.series_id.nunique(),
                    validation_maps=len(validation),
                    full_requested_calendar_span=bool(specification.full_horizon_available),
                    requested_first_start=str(specification.requested_train_start),
                    actual_first_start=str(training.series_start.min()),
                    train_keys_sha256=signature,
                )
            )
    from types import SimpleNamespace

    teams = pd.read_csv(
        Path(root) / "data/prepared/team_map_history.csv.gz",
        usecols=["map_key", "series_id", "series_start", "team_key", "roster_key", "roster_valid"],
        dtype={"series_id": "string"},
    )
    teams.series_start = pd.to_datetime(teams.series_start, utc=True)
    continuity = roster_continuity_by_lag(features, SimpleNamespace(teams=teams))
    return dict(
        protocol=PROTOCOL_VERSION,
        profile=profile,
        studies=list(studies),
        seed=SEED,
        development_maps=len(baseline["features"]),
        development_end=DEVELOPMENT_END,
        research_input_sha256=data.input_hashes,
        release_feature_sha256=baseline["manifest"]["output_sha256"],
        requested_player_windows=[dict(days=d, half_life=h) for d, h in PLAYER_WINDOWS],
        requested_training_horizons=HORIZONS,
        horizon_support=support,
        observed_lineup_overlap=continuity,
        core_grid_counts={method: len(grid(method, "standard")) for method in METHODS},
        core_grid_total=sum(len(grid(method, "standard")) for method in METHODS),
        selection_rule=dict(
            log_loss_tolerance=LL_TOLERANCE,
            brier_tolerance=BRIER_TOLERANCE,
            adopted="Development revision; not retroactively preregistered",
        ),
        dimensions=dimension_diagnostics(train, FEATURE_BLOCKS["D_available"]),
        runtime=inspect_runtime(),
        workers=workers,
        requested_device=device,
        final_outcomes_evaluated=False,
        scope_caveats=[
            "Wanted membership is selected using whole-period appearance counts; temporal validation does not undo this selection.",
            "Target cases start in January 2025. Aliased long horizons cannot identify a true 24-month training optimum.",
            "Age, communication language, map-specific roles, verified stage and venue labels require separate evidence.",
            "PCA compresses only the shared four player metrics. This is PCA plus logistic, not ordinary linear PCR.",
            "The raw dataset has undergone label QA; July onward has not been used for this protocol's model evaluation.",
        ],
    )


def run_part2(
    root=None,
    profile="standard",
    device="auto",
    workers=1,
    resume=True,
    run_dir=None,
    studies=DEFAULT_STUDIES,
    plan_only=False,
):
    if profile not in ["debug", "standard", "extended"]:
        raise ValueError("Unknown profile")
    if workers < 1:
        raise ValueError("workers must be positive")
    if any(name not in DEFAULT_STUDIES for name in studies):
        raise ValueError("Unknown study")
    root = project_root(root)
    default_directory = root / "reports/part2_runs" / ("plans" if plan_only else "") / profile
    directory = Path(run_dir or default_directory).resolve()
    plan = study_plan(root, profile, studies, workers, device)
    directory.mkdir(parents=True, exist_ok=True)
    if not plan_only and (directory / "freeze.json").exists():
        raise ValueError(
            "This run directory contains a frozen candidate. Choose a new --run-dir for development."
        )
    save_json(directory / "plan.json", _safe_json(plan))
    if plan_only:
        return plan
    if profile == "debug":
        return debug_check(directory, workers)
    save_json(
        directory / "summary.json",
        dict(
            protocol=PROTOCOL_VERSION,
            profile=profile,
            run_status="in_progress",
            dataset_result=False,
            final_outcomes_evaluated=False,
        ),
    )
    study = Study(root, directory, profile, device, workers, resume)
    try:
        for name in DEFAULT_STUDIES:
            if name in studies:
                getattr(study, "references" if name == "reference" else name)()
                study.completed_studies.append(name)
        if "models" in studies:
            study.candidate()
        result = study.write()
        (directory / "run_error.json").unlink(missing_ok=True)
        return result
    except Exception as error:
        study.write(run_status="incomplete")
        save_json(
            directory / "run_error.json",
            dict(
                error_type=type(error).__name__,
                message=str(error),
                status="incomplete",
                completed_case_checkpoints_preserved=True,
            ),
        )
        raise
