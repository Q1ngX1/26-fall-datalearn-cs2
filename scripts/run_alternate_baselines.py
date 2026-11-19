"""Evaluate small Part II baselines or calculate a BO3 from known map inputs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.features import FEATURE_BLOCKS
from src.part2_alternate import (
    DifferenceLogit,
    MARGIN_SUPPORT,
    OvertimeMarginBaseline,
    bo3_probabilities,
    exact_score_losses,
    margin_losses,
    margin_prediction_intervals,
    score_outcomes,
)
from src.part2_artifacts import VariantStore
from src.part2_evaluation import (
    _cluster_intervals,
    evaluate_predictions,
    paired_loss_intervals,
    probability_metrics,
)
from src.part2_pipeline import split_frames
from src.part2_protocol import StudyModel
from src.research_data import DEVELOPMENT_END, load_research_data, save_json


def audit_map_order(data):
    """Test an order proxy without accepting it as an ordering field."""
    series = data.series.loc[data.series.bo3_eligible & data.series.selected_maps.gt(0)]
    maps = data.maps[["map_key", "series_id", "series_start"]].merge(
        data.features[["map_key", "y"]],
        on="map_key",
        validate="one_to_one",
    )
    eligible = maps.loc[maps.series_id.isin(series.series_id)].copy()
    # The aligned release constructs map_key as source:series_id:game_id.
    eligible["game_id"] = pd.to_numeric(eligible.map_key.str.rsplit(":", n=1).str[-1])
    complete = (
        eligible.groupby("series_id")
        .y.agg(map_rows="size", team1_wins="sum")
        .join(
            series.set_index("series_id")[["games_played", "score1_match", "score2_match"]],
        )
    )
    smaller = np.minimum(complete.team1_wins, complete.map_rows - complete.team1_wins)
    consistent = complete.loc[
        complete.map_rows.eq(complete.games_played)
        & complete[["score1_match", "score2_match"]].min(axis=1).eq(smaller)
    ]
    three_map = eligible.loc[eligible.series_id.isin(consistent.index[consistent.map_rows.eq(3)])]
    order = three_map.sort_values(["series_id", "game_id"])
    impossible = order.groupby("series_id").y.agg(lambda outcomes: outcomes.iloc[0] == outcomes.iloc[1])
    return {
        "eligible_bo3_with_observed_maps": len(series),
        "complete_score_consistent_bo3": len(consistent),
        "complete_three_map_series": len(impossible),
        "impossible_game_id_order_series": impossible.index[impossible].tolist(),
        "bo3_series_with_only_one_timestamp": int(
            eligible.groupby("series_id").series_start.nunique().eq(1).sum()
        ),
    }


def run(root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output is not None else root / "reports/part2_alternate"
    output.mkdir(parents=True, exist_ok=True)
    data = load_research_data(root)
    variant = VariantStore(root, output).get()
    meta = data.maps[["map_key", "event_id", "score1_game", "score2_game"]]
    features = variant["features"].merge(meta, on="map_key", validate="one_to_one")
    if len(features) != len(variant["features"]):
        raise ValueError("Score labels fail to cover the baseline development maps")
    features = pd.concat([features, score_outcomes(features)], axis=1)
    archived = pd.read_csv(
        root / "reports/part2_model/development_predictions.csv",
        dtype={"map_key": "string", "series_id": "string"},
    )
    archived = archived.loc[archived.method.eq("rf")].set_index(["fold", "map_key"])
    predictions, score_losses, interval_rows, state = [], [], [], {}
    for fold in ("A", "B"):
        train, validation, cutoff = split_frames(features, variant["outer"], fold, "2025plus")
        metadata = validation[["map_key", "series_id", "series_start", "event_id", "map_name", "y"]]
        fold_state = {
            "cutoff": cutoff.isoformat(),
            "train_maps": len(train),
            "training_overtimes": int(train.overtime.sum()),
            "validation_maps": len(validation),
        }
        map_probabilities = {"chance": np.full(len(validation), 0.5)}
        for name, model in [
            ("form_only", DifferenceLogit(players=False, form=True)),
            ("raw_player4", DifferenceLogit(players=True, form=False)),
            ("raw_player4_plus_form", DifferenceLogit(players=True, form=True)),
        ]:
            fitted = model.fit(train)
            fold_state[name] = fitted.state()
            map_probabilities[name] = fitted.predict(validation)
        ridge = StudyModel("ridge", {"lambda": 0.01}, FEATURE_BLOCKS["D_available"], workers=1)
        map_probabilities["ridge_D_reference"] = ridge.fit(train).probabilities(validation)["p"]
        fold_state["ridge_D_reference"] = ridge.state()
        archive_fold = archived.xs(fold, level="fold")
        if archive_fold.index.has_duplicates or set(archive_fold.index) != set(validation.map_key):
            raise ValueError("Archived RF and alternate baselines use different maps")
        archive_fold = archive_fold.loc[validation.map_key]
        if not np.array_equal(archive_fold.y, validation.y) or not np.array_equal(
            archive_fold.series_id, validation.series_id
        ):
            raise ValueError("Archived RF labels do not match the current cohort")
        map_probabilities["archived_rf"] = archive_fold.probability.to_numpy()
        for method, model in [
            ("pooled_OT", OvertimeMarginBaseline(conditional=False)),
            ("form_OT", OvertimeMarginBaseline(players=False)),
            ("player4_form_OT", OvertimeMarginBaseline()),
        ]:
            model.fit(train)
            forecast = model.predict(validation)
            fold_state[method] = model.state()
            map_probabilities[method] = forecast.win
            scores = metadata[["map_key", "series_id"]].assign(
                method=method,
                fold=fold,
                overtime=validation.overtime.astype(int),
                p_overtime=forecast.overtime,
            )
            scores["regulation_zero_is_mode"] = np.isclose(
                forecast.regulation[:, MARGIN_SUPPORT == 0].ravel(),
                forecast.regulation.max(axis=1),
                rtol=0,
                atol=1e-12,
            )
            for label, pmf in [("regulation", forecast.regulation), ("final_round", forecast.final)]:
                observed_margin = validation[f"{label}_margin"].to_numpy(int)
                result = margin_losses(pmf, observed_margin)
                scores[f"{label}_absolute_error"] = result["absolute_error"]
                scores[f"{label}_crps"] = result["crps"]
                scores[f"{label}_accuracy"] = result["accuracy"]
                scores[f"{label}_log_loss"] = result["log_loss"]
                for level in (0.80, 0.95):
                    interval = margin_prediction_intervals(pmf, level)
                    interval_rows.append(
                        metadata[["map_key", "series_id", "series_start", "map_name"]].assign(
                            method=method,
                            fold=fold,
                            target=label,
                            nominal_coverage=level,
                            median=result["median_prediction"],
                            lower=interval.lower,
                            upper=interval.upper,
                            predicted_mass=interval.model_mass,
                            observed_margin=observed_margin,
                            **interval.score(observed_margin),
                        )
                    )
            scoreboard = exact_score_losses(forecast, validation)
            scores["exact_score_accuracy"] = scoreboard["accuracy"]
            scores["exact_score_log_loss"] = scoreboard["log_loss"]
            score_losses.append(scores)
        for method, p in map_probabilities.items():
            predictions.append(metadata.assign(fold=fold, method=method, p=p))
        state[fold] = fold_state

    map_predictions = pd.concat(predictions, ignore_index=True)
    pooled = map_predictions.assign(fold="pooled")
    metrics = evaluate_predictions(pd.concat([map_predictions, pooled], ignore_index=True))
    metrics = metrics.drop(columns=["symmetry_gap_mean", "symmetry_gap_max"])
    map_intervals = paired_loss_intervals(map_predictions, reference="form_only")
    losses = pd.concat(score_losses, ignore_index=True)
    scored = []
    for (method, fold), part in pd.concat([losses, losses.assign(fold="pooled")]).groupby(
        ["method", "fold"]
    ):
        ot_scores = probability_metrics(part.overtime, part.p_overtime)
        scored.append(
            {
                "method": method,
                "fold": fold,
                "map_count": len(part),
                "overtime_maps": int(part.overtime.sum()),
                "overtime_log_loss": ot_scores["log_loss"],
                "overtime_brier": ot_scores["brier"],
                "regulation_mae": part.regulation_absolute_error.mean(),
                "regulation_crps": part.regulation_crps.mean(),
                "final_round_mae": part.final_round_absolute_error.mean(),
                "final_round_crps": part.final_round_crps.mean(),
                "regulation_accuracy": part.regulation_accuracy.mean(),
                "regulation_zero_mode_share": part.regulation_zero_is_mode.mean(),
                "regulation_log_loss": part.regulation_log_loss.mean(),
                "final_round_accuracy": part.final_round_accuracy.mean(),
                "final_round_log_loss": part.final_round_log_loss.mean(),
                "exact_score_accuracy": part.exact_score_accuracy.mean(),
                "exact_score_log_loss": part.exact_score_log_loss.mean(),
            }
        )
    score_intervals = paired_score_intervals(losses)
    interval_predictions = pd.concat(interval_rows, ignore_index=True)
    interval_metrics = summarize_prediction_intervals(interval_predictions)
    # Select example maps by timestamp/key, without looking at their outcomes.
    examples = (
        interval_predictions.sort_values(["series_start", "map_key"])
        .groupby(["fold", "method", "target", "nominal_coverage"], as_index=False)
        .first()
    )
    summary = {
        "evaluation": "fixed development folds A/B, all maps equally weighted in the headline table",
        "training_horizon": "2025plus",
        "historical_features": "90 days, uniform, original frozen rates with historical shrinkage",
        "validation_maps": int(map_predictions.map_key.nunique()),
        "validation_series": int(map_predictions.series_id.nunique()),
        "development_end_exclusive": DEVELOPMENT_END,
        "reserved_model_performance_evaluated": False,
        "score_accuracy": "exact mode match, averaging uniformly over tied modal predictions",
        "exact_overtime_score": "geometric number of OT blocks with a training-only pooled finish probability",
        "prediction_intervals": {
            "levels": [0.80, 0.95],
            "method": "central integer intervals from the training-fitted margin distributions",
            "calibrated_on_validation": False,
            "coverage_uncertainty": "95% percentile intervals using 2,000 whole-series bootstrap replicates",
        },
        "feature_release_sha256": variant["manifest"]["output_sha256"],
        "bo3": {
            "historical_update_fit": False,
            "reason": "Verified map order, pre-known veto and decision times are absent from the release",
            "map_order_audit": audit_map_order(data),
            "example_known_map_probabilities": [0.60, 0.55, 0.60],
            "example_team1_chances": {
                "pre_series": bo3_probabilities([0.60, 0.55, 0.60])["team1_series_win"],
                "after_W": bo3_probabilities([None, 0.55, 0.60], [1])["team1_series_win"],
                "after_L": bo3_probabilities([None, 0.55, 0.60], [0])["team1_series_win"],
                "after_WL": bo3_probabilities([None, None, 0.60], [1, 0])["team1_series_win"],
            },
        },
    }
    metrics.to_csv(output / "map_metrics.csv", index=False)
    map_intervals.to_csv(output / "paired_log_loss_vs_form.csv", index=False)
    pd.DataFrame(scored).to_csv(output / "score_metrics.csv", index=False)
    score_intervals.to_csv(output / "paired_scores_vs_form_OT.csv", index=False)
    interval_metrics.to_csv(output / "prediction_interval_metrics.csv", index=False)
    examples.to_csv(output / "prediction_interval_examples.csv", index=False)
    save_json(output / "fitted_state.json", state)
    save_json(output / "summary.json", summary)
    return metrics.loc[metrics.fold.eq("pooled") & metrics.weight_scheme.eq("map_equal")]


def paired_score_intervals(losses):
    names = [
        "regulation_absolute_error",
        "regulation_crps",
        "final_round_absolute_error",
        "final_round_crps",
        "regulation_log_loss",
        "final_round_log_loss",
        "exact_score_log_loss",
    ]
    reference = (
        losses.loc[losses.method.eq("form_OT")].set_index("map_key", verify_integrity=True).sort_index()
    )
    result = []
    for method in ("pooled_OT", "player4_form_OT"):
        challenger = (
            losses.loc[losses.method.eq(method)].set_index("map_key", verify_integrity=True).sort_index()
        )
        if not challenger.series_id.equals(reference.series_id):
            raise ValueError("Margin comparisons require the same validation maps and series")
        diffs = challenger[names].to_numpy() - reference[names].to_numpy()
        n_clusters, lower, upper, status = _cluster_intervals(diffs, reference.series_id, 2000, 20261112)
        for name, mean, lo, hi in zip(names, diffs.mean(axis=0), lower, upper):
            result.append(
                {
                    "method": method,
                    "reference": "form_OT",
                    "loss": name,
                    "mean_difference": mean,
                    "series": n_clusters,
                    "ci_low": lo,
                    "ci_high": hi,
                    "status": status,
                }
            )
    return pd.DataFrame(result)


def summarize_prediction_intervals(predictions):
    """Map-weighted coverage and interval loss, with series-cluster uncertainty."""
    groups = ["target", "nominal_coverage", "method", "fold"]
    expanded = pd.concat([predictions, predictions.assign(fold="pooled")])
    reference_keys = ["target", "nominal_coverage", "fold", "map_key"]
    pooled_scores = expanded.loc[expanded.method.eq("pooled_OT")].set_index(
        reference_keys,
        verify_integrity=True,
    )["interval_score"]
    metrics = []
    for names, part in expanded.groupby(groups):
        reference = pooled_scores.reindex(pd.MultiIndex.from_frame(part[reference_keys]))
        if reference.isna().any():
            raise ValueError("Interval-score comparisons require the same validation maps")
        difference = part.interval_score.to_numpy() - reference.to_numpy()
        clusters, lo, hi, status = _cluster_intervals(
            np.column_stack([part.covered, difference]),
            part.series_id,
            2000,
            20261112,
        )
        metrics.append(
            {
                **dict(zip(groups, names)),
                "maps": len(part),
                "series": clusters,
                "covered_maps": int(part.covered.sum()),
                "coverage": part.covered.mean(),
                "coverage_ci_low": lo[0],
                "coverage_ci_high": hi[0],
                "below": part.below.mean(),
                "above": part.above.mean(),
                "mean_width": part.width.mean(),
                "min_width": int(part.width.min()),
                "max_width": int(part.width.max()),
                "mean_predicted_mass": part.predicted_mass.mean(),
                "interval_score": part.interval_score.mean(),
                "interval_score_difference_vs_pooled": difference.mean(),
                "interval_score_difference_ci_low": lo[1],
                "interval_score_difference_ci_high": hi[1],
                "status": status,
            }
        )
    return pd.DataFrame(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write development result tables to this directory")
    parser.add_argument(
        "--bo3",
        nargs=3,
        metavar=("MAP1", "MAP2", "MAP3"),
        help="supply ordered Team 1 probabilities, using '?' for an unavailable map",
    )
    parser.add_argument("--observed", default="", help="earlier map results as W and L, e.g. WL")
    args = parser.parse_args()
    if args.bo3 is not None:
        if set(args.observed.upper()) - {"W", "L"}:
            parser.error("--observed uses W for win and L for loss")
        try:
            prior = [None if value == "?" else float(value) for value in args.bo3]
            result = bo3_probabilities(prior, [int(value == "W") for value in args.observed.upper()])
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return
    if args.observed:
        parser.error("--observed requires --bo3")
    output = args.output or ROOT / "reports/part2_alternate"
    print(run(output=output).to_string(index=False))
    scores = pd.read_csv(output / "score_metrics.csv")
    columns = [
        "method",
        "regulation_accuracy",
        "regulation_log_loss",
        "final_round_accuracy",
        "final_round_log_loss",
        "exact_score_accuracy",
        "exact_score_log_loss",
    ]
    print("\nExact round-score metrics, pooled development folds")
    print(scores.loc[scores.fold.eq("pooled"), columns].to_string(index=False))
    intervals = pd.read_csv(output / "prediction_interval_metrics.csv")
    final = intervals.fold.eq("pooled") & intervals.target.eq("final_round")
    columns = ["method", "nominal_coverage", "coverage", "mean_width", "interval_score"]
    print("\nFinal round-margin prediction intervals")
    print(intervals.loc[final, columns].to_string(index=False))


if __name__ == "__main__":
    main()
