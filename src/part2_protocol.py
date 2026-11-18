"""The roadmap-aligned Part II estimators, separate from the archived pilot.

PCA projects one shared four-metric player space; context/quality variables
remain outside it. Every transform and diagnostic is training-prefix-only.
"""

from dataclasses import dataclass
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from .features import CORE_FEATURES, EXTRA_FEATURES, QUALITY_FEATURES
from .preprocessing import TrainOnlyPreprocessor

PROTOCOL_VERSION = "part2-roadmap-v2"
SEED = 20261112
LAMBDAS = [1e-4, 1e-3, 0.01, 0.1, 1, 10]
METHODS = ["logistic", "ridge", "lasso", "pca", "spline", "rf", "gb"]
HORIZONS = ["6m", "12m", "18m", "24m", "2024plus", "2025plus"]
PLAYER_WINDOWS = [(30, None), (60, None), (90, None), (180, None), (90, 30), (90, 60), (60, 30)]
SPLINE_COLUMNS = ["form_diff", "map_wr_diff", "observed_start_gap_diff", "delayed_map_load_diff"]


def grid(method, profile="standard"):
    penalties = [0.01] if profile == "debug" else LAMBDAS
    if method in ["logistic", "form"]:
        return [{}]
    if method in ["ridge", "lasso"]:
        return [{"lambda": x} for x in penalties]
    if method == "pca":
        return [
            {"components": k, "lambda": x}
            for k in ([2] if profile == "debug" else [1, 2, 3, 4])
            for x in penalties
        ]
    if method == "spline":
        return [
            {"knots": k, "lambda": x} for k in ([3] if profile == "debug" else [3, 5]) for x in penalties
        ]
    if method == "rf":
        return (
            [{"trees": 20, "depth": 3, "leaf": 5, "max_features": 0.5}]
            if profile == "debug"
            else [
                {"trees": 500, "depth": d, "leaf": l, "max_features": f}
                for d in [3, 5, 8]
                for l in [10, 25, 50]
                for f in [0.5, 1.0]
            ]
        )
    if method == "gb":
        return (
            [{"iterations": 20, "learning_rate": 0.1, "depth": 1, "leaf": 5}]
            if profile == "debug"
            else [
                {"iterations": n, "learning_rate": r, "depth": d, "leaf": l}
                for n in [100, 300]
                for r in [0.03, 0.1]
                for d in [1, 2, 3]
                for l in [20, 50]
            ]
        )
    if method == "xgboost":
        return (
            [{"iterations": 20, "learning_rate": 0.1, "depth": 2}]
            if profile == "debug"
            else [
                {"iterations": n, "learning_rate": r, "depth": d}
                for n in [150, 300]
                for r in [0.03, 0.1]
                for d in [2, 4]
            ]
        )
    raise ValueError("Unknown estimator: " + method)


def swap(frame):
    out = frame.copy()
    for name in frame.columns:
        if name.startswith("team1_"):
            opposite = "team2_" + name[6:]
            if opposite in frame:
                out[name], out[opposite] = frame[opposite], frame[name]
        elif name.endswith("_diff") and name in EXTRA_FEATURES + QUALITY_FEATURES:
            out[name] = -frame[name]
    return out


class PairedPreprocessor(TrainOnlyPreprocessor):
    """Extend pooled team scales to separately declared schedule summaries."""

    def fit(self, train):
        super().fit(train)
        for name in self.columns:
            if not name.startswith("team1_") or name in CORE_FEATURES:
                continue
            other = "team2_" + name[6:]
            if other not in self.columns:
                continue
            values = train[[name, other]].to_numpy(float).ravel()
            values = values[np.isfinite(values)]
            for col in [name, other]:
                self.parameters.pop(col, None)
                self.inactive.pop(col, None)
            if not len(values):
                self.inactive.update({col: "all_missing_in_train" for col in [name, other]})
                continue
            median = float(np.median(values))
            completed = (
                train[[name, other]].replace([np.inf, -np.inf], np.nan).fillna(median).to_numpy(float)
            )
            mean, sd = float(completed.mean()), float(completed.std(ddof=0))
            if sd == 0:
                self.inactive.update({col: "constant_in_train" for col in [name, other]})
                continue
            for col in [name, other]:
                self.parameters[col] = dict(
                    median=median, mean=mean, std=sd, pooled_columns=[name, other]
                )
        return self


class SharedPlayerPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y=None):
        self.metrics_ = ["kd", "apr", "kast", "adr"]
        self.team_columns_ = [[f"team{s}_{m}" for m in self.metrics_] for s in [1, 2]]
        if not all(col in X for group in self.team_columns_ for col in group):
            raise ValueError("Shared player PCA needs four active metrics for both teams")
        self.context_ = [col for col in X if col not in CORE_FEATURES]
        stacked = np.vstack([X[columns].to_numpy() for columns in self.team_columns_])
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full").fit(stacked)
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for side, columns in enumerate(self.team_columns_, 1):
            pc = self.pca_.transform(X[columns].to_numpy())
            for k in range(self.n_components):
                out[f"team{side}_PC{k + 1}"] = pc[:, k]
        return pd.concat([out, X[self.context_]], axis=1)

    def state(self):
        return {
            "input_metrics": self.metrics_,
            "fit_population": "stacked 2n by 4 training teams",
            "components": self.pca_.components_.tolist(),
            "mean": self.pca_.mean_.tolist(),
            "explained_variance_ratio": self.pca_.explained_variance_ratio_.tolist(),
            "unchanged_context_columns": self.context_,
            "rotation_only": self.n_components == 4,
        }


class ContextSplines(BaseEstimator, TransformerMixin):
    def __init__(self, n_knots=3):
        self.n_knots = n_knots

    def fit(self, X, y=None):
        self.transformers_, self.notes_ = {}, {}
        for name in SPLINE_COLUMNS:
            if name not in X:
                self.notes_[name] = {"status": "inactive_in_training"}
                continue
            knots = np.unique(np.quantile(X[name], np.linspace(0, 1, self.n_knots)))
            if len(knots) < 2:
                self.notes_[name] = {"status": "constant_no_spline"}
                continue
            transformer = SplineTransformer(
                knots=knots[:, None], degree=3, include_bias=False, extrapolation="linear"
            ).fit(X[[name]])
            self.transformers_[name] = transformer
            self.notes_[name] = {
                "status": "fitted",
                "requested_knots": self.n_knots,
                "unique_knots": knots.tolist(),
                "degree": 3,
                "output_basis": transformer.n_features_out_,
            }
        self.linear_ = [name for name in X if name not in self.transformers_]
        return self

    def transform(self, X):
        result = X[self.linear_].copy()
        for name, transformer in self.transformers_.items():
            basis = transformer.transform(X[[name]])
            for j in range(basis.shape[1]):
                result[f"{name}_spline{j + 1}"] = basis[:, j]
        return result

    def state(self):
        return {"curved_columns": self.notes_, "unchanged_linear_columns": self.linear_}


class FitFailure(RuntimeError):
    pass


@dataclass
class StudyModel:
    method: str
    parameters: dict
    columns: list
    seed: int = SEED
    workers: int = 2
    device: str = "cpu"

    def fit(self, train):
        if len(train) < 10 or train.y.nunique() != 2:
            raise FitFailure("Insufficient two-class training support")
        self.preprocessor = PairedPreprocessor(list(self.columns)).fit(train)
        self.scaled = self.method not in ["rf", "gb", "xgboost"]
        X = self.preprocessor.transform(train, standardize=self.scaled)
        self.transformer = None
        if self.method == "pca":
            self.transformer = SharedPlayerPCA(self.parameters["components"]).fit(X)
        if self.method == "spline":
            self.transformer = ContextSplines(self.parameters["knots"]).fit(X)
        if self.transformer is not None:
            X = self.transformer.transform(X)
        self.output_columns = X.columns.tolist()
        par, n = self.parameters, len(train)
        C = 1 / (n * par.get("lambda", 0.01))
        estimator_errors = ()
        if self.method in ["logistic", "ridge", "lasso", "pca", "spline", "form"]:
            self.estimator = LogisticRegression(
                C=np.inf if self.method in ["logistic", "form"] else C,
                l1_ratio=1 if self.method == "lasso" else 0,
                solver="saga" if self.method == "lasso" else "lbfgs",
                tol=1e-7,
                max_iter=10000,
                random_state=self.seed,
            )
        elif self.method == "rf":
            self.estimator = RandomForestClassifier(
                n_estimators=par["trees"],
                max_depth=par["depth"],
                min_samples_leaf=par["leaf"],
                max_features=par["max_features"],
                bootstrap=True,
                class_weight=None,
                oob_score=False,
                n_jobs=self.workers,
                random_state=self.seed,
            )
        elif self.method == "gb":
            self.estimator = GradientBoostingClassifier(
                loss="log_loss",
                n_estimators=par["iterations"],
                learning_rate=par["learning_rate"],
                max_depth=par["depth"],
                min_samples_leaf=par["leaf"],
                subsample=1,
                n_iter_no_change=None,
                random_state=self.seed,
            )
        elif self.method == "xgboost":
            from .compute_runtime import resolve_xgboost_device
            from xgboost import XGBClassifier
            from xgboost.core import XGBoostError

            estimator_errors = (XGBoostError,)
            self.device = resolve_xgboost_device(self.device)
            self.estimator = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                device=self.device,
                n_estimators=par["iterations"],
                max_depth=par["depth"],
                learning_rate=par["learning_rate"],
                min_child_weight=10,
                reg_lambda=1,
                subsample=1,
                colsample_bytree=1,
                n_jobs=self.workers,
                random_state=self.seed,
            )
        else:
            raise ValueError(self.method)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                self.estimator.fit(X, train.y.to_numpy(int))
            except estimator_errors as error:
                raise FitFailure(f"XGBoost {self.device} fit failed: {error}") from error
        self.fit_warnings = [str(w.message) for w in caught]
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise FitFailure("Estimator did not converge")
        if self.method == "xgboost" and self.device == "cuda":
            actual = json.loads(self.estimator.get_booster().save_config())["learner"]["generic_param"][
                "device"
            ]
            if not actual.startswith("cuda"):
                raise FitFailure("XGBoost silently fell back from requested CUDA: " + actual)
        self.training_maps = n
        self.regularization_C = (
            C if self.method not in ["rf", "gb", "xgboost", "logistic", "form"] else None
        )
        self.coefficients = None
        if hasattr(self.estimator, "coef_"):
            values = self.estimator.coef_.ravel()
            if not np.isfinite(values).all():
                raise FitFailure("Nonfinite coefficient")
            self.coefficients = dict(zip(self.output_columns, values.tolist()))
        return self

    def raw_probability(self, frame):
        X = self.preprocessor.transform(frame, standardize=self.scaled)
        if self.transformer is not None:
            X = self.transformer.transform(X)
        return self.estimator.predict_proba(X)[:, 1]

    def probabilities(self, frame):
        q, qs = self.raw_probability(frame), self.raw_probability(swap(frame))
        p, ps = (q + 1 - qs) / 2, (qs + 1 - q) / 2
        return dict(q=q, q_swapped=qs, p=p, p_swapped=ps)

    def state(self):
        maximum = max([abs(v) for v in (self.coefficients or {}).values()], default=0)
        return {
            "method": self.method,
            "parameters": self.parameters,
            "training_maps": self.training_maps,
            "seed": self.seed,
            "compute_device": self.device if self.method == "xgboost" else "cpu",
            "preprocessing": self.preprocessor.as_dict(),
            "output_columns": self.output_columns,
            "basis": self.transformer.state() if self.transformer is not None else None,
            "regularization_C": self.regularization_C,
            "coefficients": self.coefficients,
            "fit_warnings": self.fit_warnings,
            "separation_risk_diagnostic": bool(self.method == "logistic" and maximum > 50),
            "n_iter": np.asarray(getattr(self.estimator, "n_iter_", [])).ravel().tolist(),
        }


def dimension_diagnostics(train, columns):
    prep = PairedPreprocessor(list(columns)).fit(train)
    X = prep.transform(train)
    U = np.vstack([X[[f"team{s}_{m}" for m in ["kd", "apr", "kast", "adr"]]] for s in [1, 2]])
    pca = PCA(n_components=4, svd_solver="full").fit(U)
    singular = np.linalg.svd(X.to_numpy(), compute_uv=False)
    threshold = max(X.shape) * np.finfo(float).eps * singular[0]
    return {
        "training_maps": len(train),
        "active_predictors": X.shape[1],
        "full_matrix_rank": int((singular > threshold).sum()),
        "full_condition_number": float(singular[0] / singular[-1]) if singular[-1] > threshold else None,
        "shared_player_matrix_shape": list(U.shape),
        "shared_player_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "shared_player_loadings": pca.components_.tolist(),
        "metric_order": ["kd", "apr", "kast", "adr"],
        "raw_float64_matrix_bytes": int(X.size * 8),
        "uses_validation_outcomes": False,
    }
