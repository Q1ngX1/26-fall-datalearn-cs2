"""CS2 palette for training-only structure and completed development results."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .research_plots import style, tidy, title, save, PANEL, INK, ORANGE, BLUE


def plot_dimensions(diagnostics, output):
    style()
    ratio = np.asarray(diagnostics["shared_player_explained_variance_ratio"])
    loadings = np.asarray(diagnostics["shared_player_loadings"])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=0.07, right=0.94, bottom=0.16, top=0.84, wspace=0.35)
    x = np.arange(1, 5)
    axes[0].bar(x, ratio, color=[ORANGE, BLUE, BLUE, BLUE], width=0.58, zorder=3)
    axes[0].plot(x, np.cumsum(ratio), "o-", color=INK, lw=1.5, markersize=5, label="Cumulative")
    for i, value in enumerate(ratio):
        axes[0].text(
            i + 1,
            value + 0.035,
            f"{value:.1%}",
            color=ORANGE if i == 0 else BLUE,
            ha="center",
            fontsize=11,
        )
    axes[0].set(
        xticks=x, xticklabels=[f"PC{i}" for i in x], ylim=(0, 1.13), ylabel="Share of training variance"
    )
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, loc="center right")
    title(axes[0], "Shared player-metric structure")
    tidy(axes[0], "y")
    cmap = LinearSegmentedColormap.from_list("cs2_loading", [BLUE, PANEL, ORANGE])
    heat = axes[1].imshow(
        loadings, cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto"
    )
    axes[1].set(
        xticks=np.arange(4),
        xticklabels=["KD", "APR", "KAST", "ADR"],
        yticks=np.arange(4),
        yticklabels=[f"PC{i}" for i in x],
    )
    axes[1].tick_params(length=0, pad=10)
    for row in range(4):
        for col in range(4):
            axes[1].text(
                col, row, f"{loadings[row, col]:+.2f}", ha="center", va="center", color=INK, fontsize=11
            )
    title(axes[1], "One projection for both teams")
    fig.colorbar(heat, ax=axes[1], fraction=0.045, pad=0.04).set_label("Loading")
    return save(fig, Path(output), "P2_shared_player_pca")


def plot_model_comparison(run_dir):
    """Only called after a real development run, never with synthetic scores."""
    directory = Path(run_dir)
    frame = pd.read_csv(directory / "model_comparison.csv").sort_values("log_loss", ascending=False)
    style()
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    y = np.arange(len(frame))
    colors = [ORANGE if selected else BLUE for selected in frame.selected]
    ax.scatter(frame.log_loss, y, color=colors, s=85, zorder=3)
    ax.set_yticks(
        y, frame.method.str.replace("pca", "PCA + logistic").str.replace("rf", "Random forest")
    )
    for i, value in enumerate(frame.log_loss):
        ax.text(value + 0.0005, i, f"{value:.4f}", va="center", color=INK)
    lo, hi = frame.log_loss.min(), frame.log_loss.max()
    padding = max(0.012, (hi - lo) * 0.35)
    ax.set_xlim(max(0, lo - padding), hi + padding)
    ax.set_xlabel("Development log loss · lower is better")
    title(ax, "Chronological model comparison")
    tidy(ax)
    return save(fig, directory / "figures", "P2_model_comparison")
