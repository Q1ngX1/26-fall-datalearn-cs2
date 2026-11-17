"""Chronological, series-grouped Part II comparisons without reserved-test use.

All candidates see the same maps. Inner prefixes tune hyperparameters; outer
quarters are development comparisons. Published probabilities use team-swap
symmetrization. CPU estimators make the same notebook portable to Windows.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

from .features import CORE_FEATURES, FEATURE_BLOCKS, swap_raw_features
from .preprocessing import TrainOnlyPreprocessor
from .research_data import SOURCE_RELEASE, load_research_data, project_root, save_json
from .research_statistics import bootstrap_means

METHODS = ["logistic", "ridge", "lasso", "pca", "spline", "rf", "gb"]
HORIZONS = ["6m", "12m", "18m", "24m", "2024plus", "2025plus"]
EPSILON = 1e-7


def candidate_grid(method, profile="standard"):
    lam = [1e-4, 1e-3, .01, .1, 1, 10]
    if profile == "smoke": lam = [.01]
    if method == "logistic": return [{}]
    if method in ["ridge", "lasso"]: return [{"lambda": x} for x in lam]
    if method == "pca":
        components = [2, 4, 6, 8] if profile == "extended" else ([4] if profile == "smoke" else [3, 5, 8])
        penalties = lam if profile == "extended" else ([.01] if profile == "smoke" else [.001, .01])
        return [{"components": k, "lambda": l} for k in components for l in penalties]
    if method == "spline":
        knots = [3] if profile == "smoke" else [3, 4]
        penalties = lam if profile == "extended" else ([.01] if profile == "smoke" else [.01, .1])
        return [{"knots": k, "lambda": l} for k in knots for l in penalties]
    if method == "rf":
        if profile == "extended":
            return [{"trees": 700, "depth": d, "leaf": l, "max_features": f}
                    for d in [4, 8, None] for l in [5, 10, 20] for f in ["sqrt", .7]]
        return [{"trees": 100 if profile == "smoke" else 350, "depth": d, "leaf": l, "max_features": "sqrt"}
                    for d in ([4] if profile == "smoke" else [4, 8]) for l in ([15] if profile == "smoke" else [10, 20])]
    if method == "gb":
        if profile == "extended":
            return [{"iterations": n, "learning_rate": r, "leaves": l, "l2": k}
                    for n in [150, 300] for r in [.03, .08] for l in [7, 15, 31] for k in [0, 1]]
        return [{"iterations": 100 if profile == "smoke" else 200, "learning_rate": r, "leaves": l, "l2": 1}
                for r in ([.05] if profile == "smoke" else [.05, .1]) for l in ([7] if profile == "smoke" else [7, 15])]
    raise ValueError(method)


@dataclass
class ProbabilityModel:
    method: str
    parameters: dict
    columns: list
    seed: int = 20261116
    workers: int = 2
    preprocessor: object = None
    estimator: object = None

    def fit(self, train):
        if train.empty or train.y.nunique() < 2: raise ValueError("Training requires nonempty data with both outcomes")
        self.preprocessor = TrainOnlyPreprocessor(list(self.columns)).fit(train)
        scaled = self.method not in ["rf", "gb"]
        X = self.preprocessor.transform(train, standardize=scaled)
        n, p = X.shape
        par = self.parameters
        # sklearn's loss convention: lambda = 1 / (C * number of training maps).
        C = 1 / (n * par.get("lambda", .01))
        if self.method in ["logistic", "ridge", "lasso", "form"]:
            self.estimator = LogisticRegression(C=np.inf if self.method in ["logistic", "form"] else C,
                    l1_ratio=1 if self.method == "lasso" else 0,
                    solver="saga" if self.method == "lasso" else "lbfgs",
                    max_iter=10000, tol=1e-6, random_state=self.seed)
        elif self.method == "pca":
            if par["components"] > min(n, p): raise ValueError("PCA components exceed active training dimension")
            self.estimator = Pipeline([("pca", PCA(n_components=par["components"], svd_solver="full")),
                ("logistic", LogisticRegression(C=C, l1_ratio=0, solver="lbfgs", max_iter=10000, tol=1e-6))])
        elif self.method == "spline":
            continuous = [c for c in CORE_FEATURES if c in X]
            transform = ColumnTransformer([("splines", SplineTransformer(n_knots=par["knots"], degree=3,
                     knots="quantile", include_bias=False, extrapolation="linear"), continuous)], remainder="passthrough")
            self.estimator = Pipeline([("basis", transform),
                  ("logistic", LogisticRegression(C=C, l1_ratio=0, solver="lbfgs", max_iter=10000, tol=1e-6))])
        elif self.method == "rf":
            self.estimator = RandomForestClassifier(n_estimators=par["trees"], max_depth=par["depth"],
                 min_samples_leaf=par["leaf"], max_features=par["max_features"],
                 n_jobs=self.workers, random_state=self.seed)
        elif self.method == "gb":
            self.estimator = HistGradientBoostingClassifier(max_iter=par["iterations"], learning_rate=par["learning_rate"],
                 max_leaf_nodes=par["leaves"], min_samples_leaf=20, l2_regularization=par["l2"],
                 early_stopping=False, random_state=self.seed)
        else: raise ValueError(self.method)
        self.estimator.fit(X, train.y.to_numpy(int))
        self.training_keys_sha256 = sha256("\n".join(sorted(train.map_key)).encode()).hexdigest()
        self.training_maps = len(train)
        return self

    def raw_probability(self, frame):
        X = self.preprocessor.transform(frame, standardize=self.method not in ["rf", "gb"])
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, frame):
        return (self.raw_probability(frame) + 1 - self.raw_probability(swap_raw_features(frame))) / 2


def score(y, probability):
    clipped = np.clip(probability, EPSILON, 1 - EPSILON)
    return {"log_loss": float(log_loss(y, clipped, labels=[0, 1])),
            "brier": float(brier_score_loss(y, probability)),
            "auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
            "accuracy": float(accuracy_score(y, probability >= .5)), "maps": len(y)}


def split_frames(features, manifest, fold, horizon, inner_id=None):
    mask = manifest.fold.eq(fold) & manifest.horizon.eq(horizon)
    if inner_id is not None: mask &= manifest.inner_id.eq(inner_id)
    selected = manifest.loc[mask]
    assert not selected.empty
    assert selected.groupby("series_id").split.nunique().le(1).all(), "A series crosses training and validation"
    trainkeys = selected.loc[selected.split.eq("train"), "map_key"]
    valkeys = selected.loc[selected.split.eq("validation"), "map_key"]
    indexed = features.set_index("map_key", drop=False)
    train, val = indexed.loc[trainkeys].copy(), indexed.loc[valkeys].copy()
    assert set(train.series_id).isdisjoint(set(val.series_id))
    cutoff = pd.Timestamp(selected.model_fit_cutoff.iloc[0])
    assert ((train.series_start + pd.Timedelta(hours=24)) < cutoff).all()
    assert train.series_start.max() < val.series_start.min()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def tune(features, inner, fold, horizon, block, method, profile, seed, workers):
    candidates = candidate_grid(method, profile)
    inner_ids = sorted(inner.loc[inner.fold.eq(fold) & inner.horizon.eq(horizon), "inner_id"].unique())
    rows = []
    for candidate_id, params in enumerate(candidates):
        truths, probabilities = [], []
        for inner_id in inner_ids:
            train, val = split_frames(features, inner, fold, horizon, inner_id)
            fitted = ProbabilityModel(method, params, FEATURE_BLOCKS[block], seed, workers).fit(train)
            predictions = fitted.predict(val)
            truths.extend(val.y); probabilities.extend(predictions)
        rows.append({"fold": fold, "horizon": horizon, "block": block, "method": method,
                    "candidate_id": candidate_id, "parameters": json.dumps(params, sort_keys=True),
                    "inner_log_loss": score(np.array(truths), np.array(probabilities))["log_loss"],
                    "inner_validation_maps": len(truths), "inner_prefixes": len(inner_ids)})
    table = pd.DataFrame(rows)
    best = table.sort_values(["inner_log_loss", "candidate_id"]).iloc[0]
    return json.loads(best.parameters), table


def prediction_rows(val, probability, method, fold, stage):
    result = val[["map_key", "series_id", "series_start", "map_name", "y"]].copy()
    result["probability"], result["method"], result["fold"], result["stage"] = probability, method, fold, stage
    return result


def run_training(root=None, profile="standard", seed=20261116, workers=2,
                 feature_path=None, output_name="part2_model", replicates=2000):
    if profile not in ["smoke", "standard", "extended"]: raise ValueError("Unknown search profile")
    root = project_root(root)
    data = load_research_data(root)
    f = data.features.copy()
    if feature_path is not None:
        variant = pd.read_csv(feature_path, dtype={"series_id": "string"})
        variant["series_start"] = pd.to_datetime(variant.series_start, utc=True)
        variant = variant.loc[variant.series_start < data.cutoff].copy()
        assert set(variant.map_key) == set(f.map_key)
        assert variant.set_index("map_key").y.sort_index().equals(f.set_index("map_key").y.sort_index())
        f = variant
    assert f.series_start.lt(pd.Timestamp("2026-07-01", tz="UTC")).all()
    outer_all = pd.read_csv(root / "data/prepared/split_manifest.csv.gz", dtype={"series_id": "string"})
    inner_all = pd.read_csv(root / "data/prepared/inner_split_manifest.csv.gz", dtype={"series_id": "string"})
    outer, inner = outer_all.copy(), inner_all.copy()
    outer = outer.loc[outer.fold.isin(["A", "B"])].copy()
    inner = inner.loc[inner.fold.isin(["A", "B"])].copy()
    assert not outer.split.eq("reserved_test").any()
    out = root / "reports" / output_name
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    logs, prediction_tables, fitted_states = [], [], []
    with threadpool_limits(limits=1):
        # The horizon screen uses fixed ridge lambda=.01 and the reference player window.
        horizon_rows = []
        for horizon in HORIZONS:
            for fold in ["A", "B"]:
                train, val = split_frames(f, outer, fold, horizon)
                fitted = ProbabilityModel("ridge", {"lambda": .01}, FEATURE_BLOCKS["D_available"], seed, workers).fit(train)
                metrics = score(val.y, fitted.predict(val))
                meta = outer.loc[outer.fold.eq(fold) & outer.horizon.eq(horizon)]
                horizon_rows.append(dict(fold=fold, horizon=horizon, training_maps=len(train),
                       training_series=train.series_id.nunique(), first_training_case=str(train.series_start.min()),
                       full_requested_horizon_available=bool(meta.full_horizon_available.all()),
                       training_keys_sha256=fitted.training_keys_sha256, **metrics))
        horizons = pd.DataFrame(horizon_rows)
        pooled_horizons = horizons.groupby("horizon").apply(
              lambda d: np.average(d.log_loss, weights=d.maps), include_groups=False).rename("pooled_log_loss").reset_index()
        # Deterministic tie preference: the documented 18m reference, then shorter requested rolling windows.
        preference = {h: i for i, h in enumerate(["18m", "6m", "12m", "24m", "2025plus", "2024plus"])}
        pooled_horizons["tie_order"] = pooled_horizons.horizon.map(preference)
        chosen_horizon = pooled_horizons.sort_values(["pooled_log_loss", "tie_order"]).horizon.iloc[0]

        block_rows, ridge_cache = [], {}
        for block in FEATURE_BLOCKS:
            for fold in ["A", "B"]:
                params, tuning = tune(f, inner, fold, chosen_horizon, block, "ridge", profile, seed, workers)
                logs.append(tuning)
                train, val = split_frames(f, outer, fold, chosen_horizon)
                fitted = ProbabilityModel("ridge", params, FEATURE_BLOCKS[block], seed, workers).fit(train)
                probability = fitted.predict(val)
                ridge_cache[(block, fold)] = (params, fitted, probability)
                block_rows.append(dict(block=block, fold=fold, parameters=json.dumps(params),
                            training_maps=len(train), **score(val.y, probability)))
        blocks = pd.DataFrame(block_rows)
        pooled_blocks = blocks.groupby("block").apply(
                 lambda d: np.average(d.log_loss, weights=d.maps), include_groups=False).rename("pooled_log_loss").reset_index()
        pooled_blocks["tie_order"] = pooled_blocks.block.map({b: i for i, b in enumerate(FEATURE_BLOCKS)})
        chosen_block = pooled_blocks.sort_values(["pooled_log_loss", "tie_order"]).block.iloc[0]

        model_rows = []
        for method in METHODS:
            for fold in ["A", "B"]:
                train, val = split_frames(f, outer, fold, chosen_horizon)
                if method == "ridge":
                    params, fitted, probability = ridge_cache[(chosen_block, fold)]
                else:
                    params, tuning = tune(f, inner, fold, chosen_horizon, chosen_block, method, profile, seed, workers)
                    logs.append(tuning)
                    fitted = ProbabilityModel(method, params, FEATURE_BLOCKS[chosen_block], seed, workers).fit(train)
                    probability = fitted.predict(val)
                reverse = fitted.predict(swap_raw_features(val))
                symmetry_error = float(np.max(np.abs(probability + reverse - 1)))
                assert symmetry_error < 1e-12
                model_rows.append(dict(method=method, fold=fold, parameters=json.dumps(params),
                         training_maps=len(train), symmetry_error=symmetry_error, **score(val.y, probability)))
                prediction_tables.append(prediction_rows(val, probability, method, fold, "comparison"))
                fitted_states.append({"method": method, "fold": fold, "parameters": params,
                     "training_maps": len(train), "training_keys_sha256": fitted.training_keys_sha256,
                     "preprocessing": fitted.preprocessor.as_dict()})
                models = out / "models"
                models.mkdir(exist_ok=True)
                joblib.dump(fitted, models / f"{method}_{fold}.joblib")
                print(f"{method:8s} fold {fold}: log loss {model_rows[-1]['log_loss']:.4f}", flush=True)
        for fold in ["A", "B"]:
            train, val = split_frames(f, outer, fold, chosen_horizon)
            for method, probability in [("0.5 baseline", np.full(len(val), .5)),
                    ("Form-only logistic", ProbabilityModel("form", {}, ["form_diff"], seed, workers).fit(train).predict(val))]:
                model_rows.append(dict(method=method, fold=fold, parameters="{}", training_maps=len(train),
                                        symmetry_error=0, **score(val.y, probability)))
                prediction_tables.append(prediction_rows(val, probability, method, fold, "comparison"))
        # Increasing the amount of strictly earlier training data; same validation maps.
        curve_rows = []
        for fold in ["A", "B"]:
            train, val = split_frames(f, outer, fold, chosen_horizon)
            series_order = train.groupby("series_id").series_start.min().sort_values()
            for fraction in [.25, .5, .75, 1]:
                ids = series_order.tail(max(20, int(len(series_order) * fraction))).index
                subset = train.loc[train.series_id.isin(ids)]
                fitted = ProbabilityModel("ridge", {"lambda": .01}, FEATURE_BLOCKS[chosen_block], seed, workers).fit(subset)
                curve_rows.append(dict(fold=fold, fraction=fraction, training_maps=len(subset),
                              training_series=len(ids), **score(val.y, fitted.predict(val))))

    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions["log_loss_per_map"] = -(predictions.y * np.log(np.clip(predictions.probability, EPSILON, 1 - EPSILON)) +
                      (1 - predictions.y) * np.log(np.clip(1 - predictions.probability, EPSILON, 1 - EPSILON)))
    predictions["squared_error"] = (predictions.y - predictions.probability) ** 2
    pooled_rows = []
    for method, part in predictions.groupby("method"):
        pooled_rows.append({"method": method, **score(part.y, part.probability)})
    pooled = pd.DataFrame(pooled_rows).sort_values("log_loss")
    ci = bootstrap_means(predictions, "method", "log_loss_per_map", "series_id", replicates, seed)
    pooled = pooled.merge(ci[["method", "ci_low", "ci_high"]], on="method", validate="one_to_one").sort_values("log_loss")
    selected_method = pooled.loc[pooled.method.isin(METHODS)].iloc[0].method
    # Fit a usable candidate on all eligible pre-July training cases after
    # tuning its parameters on the final prefix's April/May/June inner folds.
    # No reserved-test row enters either operation.
    with threadpool_limits(limits=1):
        final_parameters, final_tuning = tune(f, inner_all, "final", chosen_horizon,
                       chosen_block, selected_method, profile, seed, workers)
        logs.append(final_tuning)
        final_rows = outer_all.loc[outer_all.fold.eq("final") & outer_all.horizon.eq(chosen_horizon) & outer_all.split.eq("train")]
        final_train = f.set_index("map_key", drop=False).loc[final_rows.map_key].reset_index(drop=True)
        assert ((final_train.series_start + pd.Timedelta(hours=24)) < data.cutoff).all()
        final_candidate = ProbabilityModel(selected_method, final_parameters,
                    FEATURE_BLOCKS[chosen_block], seed, workers).fit(final_train)
        joblib.dump(final_candidate, out / "models/final_candidate.joblib")
        fitted_states.append({"method": selected_method, "fold": "final", "parameters": final_parameters,
                "training_maps": len(final_train), "training_keys_sha256": final_candidate.training_keys_sha256,
                "preprocessing": final_candidate.preprocessor.as_dict()})
    # Fold-paired differences against ridge. Selection uncertainty is not covered.
    pivot = predictions.pivot(index=["map_key", "series_id"], columns="method", values="log_loss_per_map")
    differences = []
    for method in METHODS:
        part = pivot.reset_index()[["map_key", "series_id", method, "ridge"]].copy() if method != "ridge" else None
        if part is None: continue
        part["difference"], part["method"] = part[method] - part["ridge"], method
        differences.append(part[["series_id", "method", "difference"]])
    loss_differences = bootstrap_means(pd.concat(differences), "method", "difference", "series_id", replicates, seed)
    reliability = []
    for method, part in predictions.groupby("method"):
        part = part.copy()
        if part.probability.nunique() < 2:
            part["bin"] = 0
        else:
            part["bin"] = pd.qcut(part.probability, 6, labels=False, duplicates="drop")
        a = bootstrap_means(part, "bin", "y", "series_id", replicates, seed)
        a["predicted_mean"] = a.bin.map(part.groupby("bin").probability.mean())
        a["method"] = method
        reliability.append(a)
    tables = {"horizon_scores": horizons, "pooled_horizon_scores": pooled_horizons,
        "block_scores": blocks, "pooled_block_scores": pooled_blocks, "candidate_tuning": pd.concat(logs, ignore_index=True),
        "fold_model_scores": pd.DataFrame(model_rows), "pooled_model_scores": pooled,
        "development_predictions": predictions, "loss_difference_vs_ridge": loss_differences,
        "learning_curves": pd.DataFrame(curve_rows), "reliability": pd.concat(reliability, ignore_index=True)}
    for name, table in tables.items(): table.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
    save_json(out / "preprocessing_and_fit_provenance.json", fitted_states)
    equivalent = []
    wanted_hashes = horizons.loc[horizons.horizon.eq(chosen_horizon)].set_index("fold").training_keys_sha256
    for horizon, part in horizons.groupby("horizon"):
        if part.set_index("fold").training_keys_sha256.sort_index().equals(wanted_hashes.sort_index()): equivalent.append(horizon)
    summary = {"source_release_commit": SOURCE_RELEASE, "input_sha256": data.input_hashes,
        "profile": profile, "seed": seed, "workers": workers,
        "selected_horizon": chosen_horizon, "selected_block": chosen_block, "best_development_method": selected_method,
        "horizons_with_identical_training_keys": equivalent,
        "full_requested_horizon_available_in_both_folds": bool(horizons.loc[horizons.horizon.eq(chosen_horizon), "full_requested_horizon_available"].all()),
        "final_candidate_training_maps": len(final_train), "final_candidate_parameters": final_parameters,
        "best_development_log_loss": float(pooled.loc[pooled.method.eq(selected_method), "log_loss"].iloc[0]),
        "development_validation_maps": int(predictions.loc[predictions.method.eq(selected_method), "map_key"].nunique()),
        "development_validation_series": int(predictions.loc[predictions.method.eq(selected_method), "series_id"].nunique()),
        "player_window": {"days": int(f.player_days.iloc[0]),
                          "half_life_days": float(f.half_life_days.iloc[0]) if pd.notna(f.half_life_days.iloc[0]) else None,
                          "status": "reference_or_explicit_variant_not_automatically_optimized"},
        "reserved_test_outcomes_examined": False, "probability_symmetry_verified": True,
        "outer_validation_used_for_development_selection": True,
        "hyperparameter_tuning": "three chronological inner prefixes per outer training set",
        "training_target_scope": "all eligible wanted maps in the declared training prefix",
        "gpu_required": False, "epsilon_for_log_loss": EPSILON,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__}
    save_json(out / "summary.json", summary)
    save_json(out / "candidate_configuration_to_review.json", {"configuration_frozen": False,
              "horizon": chosen_horizon, "feature_block": chosen_block, "method": selected_method,
              "parameters": final_parameters, "training_maps": len(final_train),
              "training_keys_sha256": final_candidate.training_keys_sha256,
              "player_days": summary["player_window"]["days"], "half_life_days": summary["player_window"]["half_life_days"],
              "reserved_test_not_evaluated": True})
    result = {"summary": summary, "tables": tables, "out": out}
    from .model_plots import plot_training
    result["figures"] = plot_training(result)
    return result


def run_player_window_study(root=None, seed=20261116, workers=2):
    """Optional roadmap screen: seven player windows × six training horizons.

    Every variant is rebuilt without publishing over data/prepared. This is a
    separate development selection stage, not an independent performance test.
    """
    root = project_root(root)
    outer = pd.read_csv(root / "data/prepared/split_manifest.csv.gz", dtype={"series_id": "string"})
    configs = [(30, None), (60, None), (90, None), (180, None), (90, 30), (90, 60), (60, 30)]
    rows = []
    for days, half_life in configs:
        label = f"w{days}_h{half_life or 'uniform'}"
        path = root / "data/processed/window_study" / label
        if not (path / "feature_snapshots.csv").is_file():
            command = [sys.executable, str(root / "scripts/prepare_data.py"), "--player-days", str(days),
                    "--output", str(path), "--reports", str(root / "reports/window_study" / label), "--no-publish"]
            if half_life is not None: command += ["--half-life", str(half_life)]
            subprocess.run(command, cwd=root, check=True)
        features = pd.read_csv(path / "feature_snapshots.csv", dtype={"series_id": "string"})
        features["series_start"] = pd.to_datetime(features.series_start, utc=True)
        features = features.loc[features.series_start < pd.Timestamp("2026-07-01", tz="UTC")]
        for horizon in HORIZONS:
            for fold in ["A", "B"]:
                train, val = split_frames(features, outer, fold, horizon)
                with threadpool_limits(limits=1):
                    fitted = ProbabilityModel("ridge", {"lambda": .01}, FEATURE_BLOCKS["D_available"], seed, workers).fit(train)
                    metrics = score(val.y, fitted.predict(val))
                rows.append({"window": label, "player_days": days, "half_life_days": half_life,
                           "horizon": horizon, "fold": fold, "feature_path": str(path.relative_to(root) / "feature_snapshots.csv"),
                           **metrics})
    table = pd.DataFrame(rows)
    out = root / "reports/window_study"
    out.mkdir(exist_ok=True, parents=True)
    table.to_csv(out / "window_horizon_scores.csv", index=False, lineterminator="\n")
    pooled = table.groupby(["window", "horizon"]).apply(lambda d: np.average(d.log_loss, weights=d.maps),
                         include_groups=False).rename("development_log_loss").reset_index().sort_values("development_log_loss")
    pooled.to_csv(out / "pooled_window_horizon_scores.csv", index=False, lineterminator="\n")
    return table, pooled
