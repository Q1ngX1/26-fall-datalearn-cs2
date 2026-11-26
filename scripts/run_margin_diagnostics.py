"""Compare accuracy and dispersion of the alternate score distributions on A/B maps."""

# ruff: noqa: E402
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.part2_alternate import (
    OvertimeMarginBaseline,
    margin_losses,
    margin_prediction_intervals,
    score_outcomes,
)
from src.part2_artifacts import VariantStore
from src.part2_evaluation import EPSILON, _cluster_intervals
from src.part2_margin_checks import (
    BUCKETS,
    asof_volatility,
    fixed_width_hits,
    forecast_summary,
    load_volatility_history,
    margin_buckets,
)
from src.part2_pipeline import split_frames
from src.research_data import load_research_data, save_json

OUTPUT = ROOT / "reports/part2_alternate"


def evaluate_fold(train, valid, fold):
    # Cut points depend on past inputs in this training fold only.
    cuts = np.quantile(train.historical_volatility.dropna(), [1 / 3, 2 / 3])
    group = np.digitize(valid.historical_volatility, cuts)
    strata = np.where(
        valid.historical_volatility.notna(),
        np.take(["low", "mid", "high"], group),
        "unknown",
    )
    outcomes = valid.final_round_margin.to_numpy()
    bucket_outcome = margin_buckets(valid.regulation_margin)
    results = []
    for name, model in [
        ("pooled_OT", OvertimeMarginBaseline(conditional=False)),
        ("form_OT", OvertimeMarginBaseline(players=False)),
        ("player4_form_OT", OvertimeMarginBaseline()),
    ]:
        forecast = model.fit(train).predict(valid)
        profiles = forecast_summary(forecast)
        performance = margin_losses(forecast.final, outcomes)
        tight_hit, tight_mass = fixed_width_hits(forecast.final, outcomes)
        interval = margin_prediction_intervals(forecast.final, 0.80)
        interval_scores = interval.score(outcomes)
        bucket_probabilities = profiles[
            [f"p_{bucket}" for bucket in BUCKETS]
        ].to_numpy()
        # Index is positional because each probability matrix follows valid's row order.
        frame = pd.concat(
            [
                valid[
                    [
                        "map_key",
                        "series_id",
                        "series_start",
                        "map_name",
                        "historical_volatility",
                        "minimum_team_history_maps",
                    ]
                ].reset_index(drop=True),
                profiles,
            ],
            axis=1,
        )
        results.append(
            frame.assign(
                method=name,
                fold=fold,
                volatility_group=strata,
                median_margin=performance["median_prediction"],
                actual_margin=outcomes,
                absolute_error=performance["absolute_error"],
                error=outcomes - profiles.mean_margin,
                within_two=performance["absolute_error"] <= 2,
                four_round_hit=tight_hit,
                four_round_mass=tight_mass,
                crps=performance["crps"],
                margin_log_loss=performance["log_loss"],
                bucket_log_loss=-np.log(
                    np.clip(
                        bucket_probabilities[np.arange(len(valid)), bucket_outcome],
                        EPSILON,
                        1,
                    )
                ),
                cover_80=interval_scores["covered"],
                mass_80=interval.model_mass,
                width_80=interval_scores["width"],
                interval_score_80=interval_scores["interval_score"],
                lower_80=interval.lower,
                upper_80=interval.upper,
            )
        )
    return pd.concat(results, ignore_index=True), cuts.tolist()


def summarize(predictions):
    by_fold = pd.concat(
        [predictions, predictions.assign(fold="pooled")], ignore_index=True
    )
    expanded = pd.concat(
        [by_fold, by_fold.assign(volatility_group="overall")], ignore_index=True
    )
    reference = by_fold.loc[by_fold.method.eq("pooled_OT")].set_index(
        ["fold", "map_key"],
        verify_integrity=True,
    )
    rows = []
    for (method, fold, group), part in expanded.groupby(
        ["method", "fold", "volatility_group"]
    ):
        mse = np.mean(part.error**2)
        variance = part.variance.mean()
        gap = (part.error**2 - part.variance).to_numpy()
        coverage_gap = (part.cover_80 - part.mass_80).to_numpy()
        tight_gap = (part.four_round_hit - part.four_round_mass).to_numpy()
        base = reference.reindex(pd.MultiIndex.from_frame(part[["fold", "map_key"]]))
        if not np.array_equal(base.actual_margin, part.actual_margin):
            raise ValueError(
                "Dispersion comparisons require the same validation maps and scores"
            )
        hit_gain = part.four_round_hit.to_numpy() - base.four_round_hit.to_numpy()
        crps_difference = part.crps.to_numpy() - base.crps.to_numpy()
        series, lo, hi, status = _cluster_intervals(
            np.column_stack([gap, tight_gap, hit_gain, crps_difference, coverage_gap]),
            part.series_id,
            2000,
            20261112,
        )
        rows.append(
            {
                "method": method,
                "fold": fold,
                "volatility_group": group,
                "maps": len(part),
                "series": series,
                "historical_volatility_mean": part.historical_volatility.mean(),
                "median_minimum_team_history_maps": part.minimum_team_history_maps.median(),
                "mean_actual_minus_forecast": part.error.mean(),
                "rmse_of_mean_forecast": np.sqrt(mse),
                "predicted_rms_sd": np.sqrt(variance),
                "rmse_to_spread_ratio": np.sqrt(mse / variance),
                "mse_minus_mean_variance": gap.mean(),
                "variance_gap_ci_low": lo[0],
                "variance_gap_ci_high": hi[0],
                "mae_of_median_forecast": part.absolute_error.mean(),
                "median_within_two": part.within_two.mean(),
                "four_round_window_coverage": part.four_round_hit.mean(),
                "four_round_window_mean_model_mass": part.four_round_mass.mean(),
                "four_round_calibration_gap_ci_low": lo[1],
                "four_round_calibration_gap_ci_high": hi[1],
                "four_round_coverage_gain_vs_pooled": hit_gain.mean(),
                "four_round_coverage_gain_ci_low": lo[2],
                "four_round_coverage_gain_ci_high": hi[2],
                "crps": part.crps.mean(),
                "crps_difference_vs_pooled": crps_difference.mean(),
                "crps_difference_ci_low": lo[3],
                "crps_difference_ci_high": hi[3],
                "margin_log_loss": part.margin_log_loss.mean(),
                "five_outcome_log_loss": part.bucket_log_loss.mean(),
                "coverage_80": part.cover_80.mean(),
                "model_mass_80": part.mass_80.mean(),
                "coverage_80_gap_ci_low": lo[4],
                "coverage_80_gap_ci_high": hi[4],
                "mean_width_80": part.width_80.mean(),
                "interval_score_80": part.interval_score_80.mean(),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def run():
    data = load_research_data(ROOT)
    variant = VariantStore(ROOT, OUTPUT).get()
    features = variant["features"].merge(
        data.maps[["map_key", "score1_game", "score2_game"]],
        on="map_key",
        validate="one_to_one",
    )
    if len(features) != len(variant["features"]):
        raise ValueError("The development score cohort changed")
    history = load_volatility_history(ROOT, data.cutoff)
    features = pd.concat(
        [features, score_outcomes(features), asof_volatility(history, features)], axis=1
    )
    results, cuts = [], {}
    for fold in ("A", "B"):
        train, valid, _ = split_frames(features, variant["outer"], fold, "2025plus")
        predictions, cuts[fold] = evaluate_fold(train, valid, fold)
        results.append(predictions)
    predictions = pd.concat(results, ignore_index=True)
    metrics = summarize(predictions)
    # A representative 60% example is chosen by its prediction, not its result.
    form = predictions.loc[predictions.method.eq("form_OT")]
    index = (form.team1_win - 0.60).abs().idxmin()
    example = form.loc[
        [index],
        [
            "map_key",
            "map_name",
            "fold",
            "team1_win",
            "mean_margin",
            "variance",
            "median_margin",
            "lower_80",
            "upper_80",
            "actual_margin",
            *[f"p_{bucket}" for bucket in BUCKETS],
        ],
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "margin_variability_metrics.csv", index=False)
    example.to_csv(OUTPUT / "interpretable_margin_example.csv", index=False)
    save_json(
        OUTPUT / "margin_variability_design.json",
        {
            "history_residual_maps": len(history),
            "volatility_history_days": 180,
            "availability_delay_hours": 24,
            "prior_pseudo_maps": 20,
            "fixed_interval_radius_rounds": 2,
            "training_volatility_tertiles": cuts,
            "volatility_is_diagnostic_not_a_model_input": True,
            "example_selected_by": "Form OT forecast closest to 0.60 win probability",
            "reserved_outcomes_evaluated": False,
        },
    )
    return metrics


def main():
    metrics = run()
    display = metrics.loc[metrics.fold.eq("pooled") & metrics.method.eq("form_OT")]
    print(
        display[
            [
                "volatility_group",
                "maps",
                "rmse_of_mean_forecast",
                "predicted_rms_sd",
                "four_round_window_coverage",
                "crps",
                "coverage_80",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
