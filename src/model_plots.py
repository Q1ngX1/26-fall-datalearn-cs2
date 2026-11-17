"""Probability-model development plots using the same CS2 visual palette."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .research_plots import style, tidy, title, save, ORANGE, BLUE, GREEN, MUTED


def plot_training(result):
    style()
    t, s = result["tables"], result["summary"]
    out, paths = result["out"] / "figures", {}
    d = t["pooled_model_scores"].sort_values("log_loss", ascending=False)
    fig, ax = plt.subplots(figsize=(10.8, 6))
    ax.errorbar(d.log_loss, np.arange(len(d)), xerr=np.maximum(0, np.vstack([d.log_loss - d.ci_low, d.ci_high - d.log_loss])),
                 fmt="o", color=ORANGE, markersize=8, capsize=4, elinewidth=1.6)
    ax.set_yticks(range(len(d)), d.method)
    ax.axvline(np.log(2), color=MUTED, ls="--", lw=1)
    title(ax, "Chronological development comparison")
    ax.set_xlabel("Map log loss · 95% series-bootstrap CI"); tidy(ax)
    paths["comparison"] = save(fig, out, "model_log_loss")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
    methods = list(dict.fromkeys([s["best_development_method"], "ridge", "Form-only logistic"]))
    for method, color in zip(methods, [ORANGE, BLUE, GREEN]):
        d = t["reliability"].loc[lambda x: x.method.eq(method)].sort_values("predicted_mean")
        ax.errorbar(d.predicted_mean, d["mean"], yerr=np.maximum(0, np.vstack([d["mean"] - d.ci_low, d.ci_high - d["mean"]])),
                     fmt="o-", color=color, markersize=7, capsize=3.5, lw=1.6, label=method)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Mean predicted Team 1 win probability"); ax.set_ylabel("Observed Team 1 map win rate")
    title(ax, "Development reliability"); tidy(ax, "y"); ax.legend(frameon=False)
    paths["reliability"] = save(fig, out, "model_reliability")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for fold, color in [("A", ORANGE), ("B", BLUE)]:
        d = t["learning_curves"].loc[lambda x: x.fold.eq(fold)]
        axes[0].plot(d.training_maps, d.log_loss, "o-", color=color, lw=1.8, label=f"Fold {fold}")
        d = t["horizon_scores"].loc[lambda x: x.fold.eq(fold)]
        axes[1].plot(d.horizon, d.log_loss, "o-", color=color, lw=1.8, label=f"Fold {fold}")
    axes[0].set_xlabel("Earlier training maps included"); axes[0].set_ylabel("Validation log loss")
    axes[1].set_xlabel("Requested training horizon"); axes[1].set_ylabel("Validation log loss")
    title(axes[0], "Training-data sensitivity"); title(axes[1], "Training-horizon comparison")
    for ax in axes: tidy(ax, "y"); ax.legend(frameon=False)
    fig.subplots_adjust(wspace=.3)
    paths["scale"] = save(fig, out, "model_training_scale")
    return paths
