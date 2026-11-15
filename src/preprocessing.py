"""Train-fold-only medians/scales, with shared parameters for paired teams.

The class has no access to y or validation rows while fitting. Missing entire
candidate fields are reported inactive instead of being invented.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np
import pandas as pd

from .features import CORE_FEATURES


@dataclass
class TrainOnlyPreprocessor:
    columns: list[str]
    parameters: dict = field(default_factory=dict)
    inactive: dict = field(default_factory=dict)
    fitted: bool = False

    def fit(self, train):
        if train.empty:
            raise ValueError("Cannot fit preprocessing without training cases")
        self.parameters, self.inactive = {},{}
        done = set()
        for column in self.columns:
            if column in done:
                continue
            group = [column]
            if column in CORE_FEATURES:
                metric = column.split("_",1)[1]
                group = [f"team1_{metric}",f"team2_{metric}"]
            done.update(group)
            values = train[group].astype(float).to_numpy().ravel()
            values = values[np.isfinite(values)]
            if not len(values):
                self.inactive.update({c:"all_missing_in_train" for c in group})
                continue
            median = 0.0 if column=="native_language_diff" else float(np.median(values))
            complete = train[group].astype(float).replace([np.inf,-np.inf],np.nan).fillna(median).to_numpy().ravel()
            mean, std = float(complete.mean()),float(complete.std(ddof=0))
            if std==0:
                self.inactive.update({c:"constant_in_train" for c in group})
                continue
            self.parameters.update({c:{"median":median,"mean":mean,"std":std,"pooled_columns":group} for c in group})
        self.fitted = True
        return self

    def transform(self, frame, standardize=True):
        if not self.fitted:
            raise ValueError("Fit preprocessing on the training fold first")
        output = pd.DataFrame(index=frame.index)
        for column, p in self.parameters.items():
            values = frame[column].astype(float).replace([np.inf,-np.inf],np.nan).fillna(p["median"])
            output[column] = (values-p["mean"])/p["std"] if standardize else values
        if not np.isfinite(output.to_numpy()).all():
            raise ValueError("Non-finite values remain after preprocessing")
        return output

    def as_dict(self):
        if not self.fitted:
            raise ValueError("Unfitted preprocessor")
        return {"input_columns":self.columns,"parameters":self.parameters,"inactive":self.inactive,
                "fitted_only_on":"training_rows","scale_ddof":0}

    @classmethod
    def from_dict(cls,state):
        if state.get("fitted_only_on")!="training_rows" or state.get("scale_ddof")!=0:
            raise ValueError("Unsupported preprocessing state")
        return cls(columns=state["input_columns"],parameters=state["parameters"],
                   inactive=state["inactive"],fitted=True)
