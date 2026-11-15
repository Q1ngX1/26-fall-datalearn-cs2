"""Chronological, whole-series development and reserved-test manifests."""
from __future__ import annotations
import pandas as pd

FOLDS = (
    ("A", "2026-01-01", "2026-04-01", "development"),
    ("B", "2026-04-01", "2026-07-01", "development"),
    ("final", "2026-07-01", "2026-11-08", "reserved_test"),
)
HORIZONS = ("6m", "12m", "18m", "24m", "2025plus", "2024plus")


def build_split_manifest(snapshots, delay_hours=24, target_scope_start="2025-01-01"):
    if snapshots.groupby("series_id").series_start.nunique().gt(1).any():
        raise ValueError("A series must have a single prediction cutoff")
    scope_start = pd.Timestamp(target_scope_start,tz="UTC")
    parts, summary = [], []
    for fold, start, end, kind in FOLDS:
        cutoff, until = pd.Timestamp(start,tz="UTC"),pd.Timestamp(end,tz="UTC")
        for horizon in HORIZONS:
            lower = pd.Timestamp(horizon[:4]+"-01-01",tz="UTC") if horizon.endswith("plus") else cutoff-pd.DateOffset(months=int(horizon[:-1]))
            train = snapshots.series_start.ge(lower)&(snapshots.series_start+pd.Timedelta(hours=delay_hours)).lt(cutoff)
            evaluate = snapshots.series_start.ge(cutoff)&snapshots.series_start.lt(until)
            q = snapshots.loc[train|evaluate,["map_key","series_id","series_start"]].copy()
            q["fold"], q["horizon"] = fold,horizon
            q["split"] = "train"
            q.loc[evaluate.loc[q.index],"split"] = "validation" if kind=="development" else "reserved_test"
            q["model_fit_cutoff"] = cutoff
            q["requested_train_start"] = lower
            q["full_horizon_available"] = lower>=scope_start
            if q.groupby("series_id").split.nunique().gt(1).any():
                raise AssertionError("Series crossed train/evaluation boundary")
            parts.append(q)
            summary.append({"fold":fold,"horizon":horizon,"requested_start":str(lower.date()),"fit_cutoff":str(cutoff.date()),
                            "full_horizon_available":bool(lower>=scope_start),"train_maps":int(train.sum()),
                            "evaluation_maps":int(evaluate.sum()),"train_series":int(snapshots.loc[train,"series_id"].nunique()),
                            "evaluation_series":int(snapshots.loc[evaluate,"series_id"].nunique())})
    return pd.concat(parts,ignore_index=True),pd.DataFrame(summary)


def build_inner_split_manifest(snapshots, outer_manifest, delay_hours=24):
    """Last three full months inside each outer training prefix; no outer eval."""
    pieces=[]
    for (fold,horizon),outer in outer_manifest.groupby(["fold","horizon"],sort=False):
        fit=outer.model_fit_cutoff.iloc[0]
        lower=outer.requested_train_start.iloc[0]
        outer_train=set(outer.loc[outer.split.eq("train"),"map_key"])
        available=snapshots.loc[snapshots.map_key.isin(outer_train)]
        for offset in (3,2,1):
            start=fit-pd.DateOffset(months=offset)
            end=start+pd.DateOffset(months=1)
            train=available.series_start.ge(lower)&(available.series_start+pd.Timedelta(hours=delay_hours)).lt(start)
            validate=available.series_start.ge(start)&available.series_start.lt(end)
            q=available.loc[train|validate,["map_key","series_id","series_start"]].copy()
            q["fold"],q["horizon"],q["inner_id"]=fold,horizon,start.strftime("%Y-%m")
            q["split"]="train"
            q.loc[validate.loc[q.index],"split"]="validation"
            q["model_fit_cutoff"]=start
            q["outer_fit_cutoff"]=fit
            q["requested_train_start"]=lower
            span=(start.year-lower.year)*12+start.month-lower.month
            q["inner_prefix_calendar_months"]=span
            q["outer_full_horizon_available"]=bool(outer.full_horizon_available.iloc[0])
            q["full_horizon_available"]=bool(outer.full_horizon_available.iloc[0]) and (horizon.endswith("plus") or span>=int(horizon[:-1]))
            if q.groupby("series_id").split.nunique().gt(1).any():
                raise AssertionError("Series crosses an inner split")
            pieces.append(q)
    return pd.concat(pieces,ignore_index=True)
