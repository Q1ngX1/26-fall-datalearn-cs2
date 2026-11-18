"""Independently reconcile research outputs, scope, fitted states and notebooks."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.research_data import load_research_data, save_json


def validate():
    data = load_research_data(ROOT)
    eda, model = ROOT / "reports/part1_eda", ROOT / "reports/part2_model"
    e = json.loads((eda / "summary.json").read_text())
    m = json.loads((model / "summary.json").read_text())
    for report in [e, m]:
        assert report["reserved_test_outcomes_examined"] is False
    for path, digest in m["input_sha256"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest
    # Exercise Git's Windows-style checkout filter while preserving source
    # bytes. This is not a claim that the notebooks were run on Windows.
    checkout_checks = 0
    for path in m["input_sha256"]:
        raw = subprocess.check_output(["git", "-c", "core.autocrlf=true", "cat-file", "--filters", "--path=" + path, "HEAD:" + path], cwd=ROOT)
        assert sha256(raw).hexdigest() == m["input_sha256"][path], path
        checkout_checks += 1
    bo = data.series.loc[data.series.bo3_eligible]
    assert e["bo3"]["eligible"] == len(bo)
    assert e["bo3"]["sweeps"] == int(bo.full_length.eq(0).sum())
    assert e["bo3"]["full"] == int(bo.full_length.eq(1).sum())
    assert np.isclose(e["ot"]["share"], data.maps.overtime.mean())
    blocks = pd.read_csv(eda / "ot_block_distribution.csv")
    assert blocks.maps.sum() == int(data.maps.overtime.sum())
    assert np.isclose(blocks.share.sum(), 1)
    exposure = pd.read_csv(eda / "complete_series_map_exposure.csv")
    assert exposure.maps_played.le(exposure.complete_series_opportunities).all()
    for row in exposure.itertuples():
        s = data.series.loc[data.series.map_coverage_complete & data.series.map_pool_id.eq(row.map_pool_id) & data.series.calendar_half.eq(row.calendar_half)]
        maps = data.maps.loc[data.maps.series_id.isin(s.series_id)]
        assert row.complete_series_opportunities == len(s)
        assert row.maps_played == maps.map_name_clean.eq(row.map_name_clean).sum()
    role_means = pd.read_csv(eda / "role_means.csv")
    for row in role_means.itertuples():
        values = data.players.loc[data.players.role_primary_plan.eq(row.role_primary_plan), row.metric].dropna()
        assert row.n == len(values) and np.isclose(row.mean, values.mean())
    profiles = pd.read_csv(eda / "radar_selected_profiles.csv", dtype={"player_id": "string"})
    for row in profiles.itertuples():
        assert row.maps >= 20 and row.rounds >= 400
        assert np.isclose(row.KD, row.kills / row.deaths)
        assert np.isclose(row.APR, row.assists / row.rounds)
        assert np.isclose(row.Survival, 1 - row.deaths / row.rounds)
    diversity = pd.read_csv(eda / "role_diversity_fixed20.csv")
    assert diversity.maps_used.eq(20).all() and diversity.role_entropy.between(0, 1).all()
    assert diversity.role_richness.gt(1).sum() == e["diversity"]["players_with_multiple_labels"]
    extremes = pd.read_csv(eda / "role_matchup_extremes.csv")
    for metric, part in extremes.groupby("metric"):
        assert np.allclose(part.signed_difference, part[metric + "_1"] - part[metric + "_2"])
        assert np.allclose(part.absolute_difference, part.signed_difference.abs())
        assert part.player_id_1.ne(part.player_id_2).all()

    predictions = pd.read_csv(model / "development_predictions.csv", dtype={"series_id": "string"})
    predictions["series_start"] = pd.to_datetime(predictions.series_start, utc=True)
    assert predictions.series_start.lt(data.cutoff).all()
    assert not predictions.duplicated(["method", "map_key"]).any()
    methods = predictions.method.unique()
    keys = set(predictions.loc[predictions.method.eq(methods[0]), "map_key"])
    for _, part in predictions.groupby("method"):
        assert set(part.map_key) == keys
        assert part.probability.between(0, 1).all()
    scores = pd.read_csv(model / "pooled_model_scores.csv").set_index("method")
    for method, part in predictions.groupby("method"):
        probability = np.clip(part.probability.to_numpy(), 1e-7, 1 - 1e-7)
        y = part.y.to_numpy()
        loss = np.mean(-y * np.log(probability) - (1 - y) * np.log(1 - probability))
        assert np.isclose(scores.loc[method, "log_loss"], loss, rtol=1e-12)
        assert np.isclose(scores.loc[method, "brier"], ((y - part.probability) ** 2).mean(), rtol=1e-12)

    states = json.loads((model / "preprocessing_and_fit_provenance.json").read_text())
    manifest = pd.read_csv(ROOT / "data/prepared/split_manifest.csv.gz")
    for fold in ["A", "B"]:
        subsets = [set(part.map_key) for _, part in manifest.loc[manifest.fold.eq(fold) & manifest.split.eq("validation")].groupby("horizon")]
        assert all(part == subsets[0] for part in subsets), "Horizon comparisons must use the same validation maps"
    parameter_checks = 0
    for state in states:
        selected = manifest.loc[manifest.fold.eq(state["fold"]) & manifest.horizon.eq(m["selected_horizon"]) & manifest.split.eq("train")]
        train_keys = set(selected.map_key)
        assert sha256("\n".join(sorted(train_keys)).encode()).hexdigest() == state["training_keys_sha256"]
        train = data.features.loc[data.features.map_key.isin(train_keys)]
        assert len(train) == state["training_maps"]
        assert set(train.map_key).isdisjoint(set(predictions.loc[predictions.fold.eq(state["fold"]), "map_key"]))
        cutoff = pd.Timestamp(selected.model_fit_cutoff.iloc[0])
        assert ((train.series_start + pd.Timedelta(hours=24)) < cutoff).all()
        for column, params in state["preprocessing"]["parameters"].items():
            values = train[params["pooled_columns"]].to_numpy(dtype=float).ravel()
            values = values[np.isfinite(values)]
            median = 0 if column == "native_language_diff" else float(np.median(values))
            complete = train[params["pooled_columns"]].fillna(median).to_numpy(dtype=float).ravel()
            assert np.isclose(params["median"], median)
            assert np.isclose(params["mean"], complete.mean())
            assert np.isclose(params["std"], complete.std(ddof=0))
            parameter_checks += 1
    notebook_checks = {}
    for filename in ["01_eda_report.ipynb", "02_model_training.ipynb"]:
        book = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
        nbformat.validate(book)
        cells = [cell for cell in book.cells if cell.cell_type == "code"]
        assert all(cell.execution_count is not None for cell in cells)
        assert not [o for cell in cells for o in cell.outputs if o.output_type == "error"]
        notebook_checks[filename] = {"executed_code_cells": len(cells), "errors": 0}
    result = {"status": "passed", "input_release_hashes_match": True,
       "windows_style_git_checkout_hash_checks": checkout_checks,
       "independent_EDA_denominators_and_formulas": True, "same_map_cohort_for_all_models": True,
       "independent_probability_losses": True, "model_fit_states_checked": len(states),
       "independent_model_preprocessing_parameter_checks": parameter_checks,
       "whole_series_and_label_availability_checked": True, "reserved_test_scores_examined": False,
       "model_score_provenance": "archived Part II pilot in reports/part2_model",
       "notebooks": notebook_checks}
    save_json(ROOT / "reports/data_readiness/research_validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    validate()
