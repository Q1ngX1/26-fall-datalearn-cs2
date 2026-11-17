"""CS2-inspired statistical figures: charcoal, orange and steel blue.

Figures contain standard plot titles/labels, with analysis prose kept in the
notebook. The colors are a visual palette, not claims about T/CT sides.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

BG, PANEL, INK, MUTED, GRID = "#101820", "#151F29", "#ECF0F4", "#A7B3C0", "#2C3B48"
ORANGE, BLUE, GREEN, PURPLE = "#F0A23A", "#69ACD6", "#A0C984", "#BA9AD0"
COLORS = [ORANGE, BLUE, GREEN, PURPLE, "#E58F88", "#8ECBC0", "#D2C58A", "#B8C2CC"]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def tidy(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.75, alpha=.8)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=8)


def title(ax, text):
    ax.set_title(text, loc="left", pad=18, fontsize=16, fontweight="bold")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ".png")
    fig.savefig(path, dpi=260, bbox_inches="tight", pad_inches=.22)
    fig.savefig(out / (name + ".svg"), bbox_inches="tight", pad_inches=.22,
                metadata={"Date": None})
    plt.close(fig)
    return path


def interval_dots(ax, frame, labels, color=ORANGE, percent=False):
    y = np.arange(len(frame))
    v = frame["mean"].to_numpy()
    ax.errorbar(v, y, xerr=np.maximum(0, np.vstack([v - frame.ci_low, frame.ci_high - v])),
                fmt="o", markersize=8, color=color, markeredgecolor=PANEL,
                markeredgewidth=1.3, capsize=4, elinewidth=1.6, label="95% CI")
    ax.set_yticks(y, labels)
    ax.set_ylim(len(frame) - .35, -.65)
    if percent: ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    tidy(ax)


def plot_eda(result):
    style()
    t, s, data = result["tables"], result["summary"], result["data"]
    out = result["out"] / "figures"
    paths = {}
    pool = s["largest_recorded_pool"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(wspace=.35)
    full = s["bo3"]["full_share"]
    axes[0].barh(0, 1 - full, color=ORANGE, height=.5)
    axes[0].barh(0, full, left=1 - full, color=BLUE, height=.5)
    axes[0].text((1 - full) / 2, 0, f"2–0\n{s['bo3']['sweeps']:,} series\n{1 - full:.1%}",
                 ha="center", va="center", color=BG, fontsize=14, fontweight="bold", linespacing=1.5)
    axes[0].text(1 - full / 2, 0, f"2–1\n{s['bo3']['full']:,} series\n{full:.1%}",
                 ha="center", va="center", color=BG, fontsize=14, fontweight="bold", linespacing=1.5)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(-.55, .55); axes[0].set_yticks([])
    axes[0].xaxis.set_major_formatter(PercentFormatter(1)); axes[0].set_xlabel("Share of eligible BO3 series", labelpad=12)
    title(axes[0], "BO3 final score")
    a = pd.concat([t["bo3_summary"].rename(columns={"period": "label"}),
                   t["bo3_by_year"].rename(columns={"year": "label"})])
    labels = [f"{'2026 Jan–Jun' if str(r.label) == '2026' else r.label}\nn={r.n:,}" for r in a.itertuples()]
    interval_dots(axes[1], a, labels, BLUE, True)
    axes[1].set_xlim(0, 1); axes[1].set_xlabel("Share ending 2–1", labelpad=12)
    title(axes[1], "Three-map BO3s")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    paths["E1_bo3"] = save(fig, out, "E1_bo3_outcomes")

    a = t["map_outcomes"].loc[t["map_outcomes"].map_pool_id.eq(pool)]
    margin = a.loc[a.metric.eq("round_margin")].sort_values("mean")
    names = margin.map_name_clean.tolist()
    overtime = a.loc[a.metric.eq("overtime")].set_index("map_name_clean").loc[names].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.6), sharey=True)
    fig.subplots_adjust(left=.18, wspace=.18)
    for ax, part, color, label, pct in zip(axes, [margin, overtime], [ORANGE, BLUE],
                          ["Mean round-score margin", "Overtime rate"], [False, True]):
        interval_dots(ax, part, [f"{r.map_name_clean}  (n={r.n})" for r in part.itertuples()], color, pct)
        for y, value in enumerate(part["mean"]):
            ax.annotate(f"{value:.1%}" if pct else f"{value:.2f}", (value, y), xytext=(0, -19),
                        textcoords="offset points", ha="center", color=color, fontsize=10)
        title(ax, label)
    axes[0].set_xlim(4, 7); axes[0].set_xlabel("Winner rounds − loser rounds", labelpad=12)
    axes[1].set_xlim(0, .25); axes[1].set_xlabel("Maps reaching overtime", labelpad=12)
    axes[1].tick_params(labelleft=False)
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    paths["E2_E3_maps"] = save(fig, out, "E2_E3_map_closeness")

    pools = t["pool_scope"].sort_values("first_observed").map_pool_id.tolist()
    fig, axes = plt.subplots(2, len(pools), figsize=(17, 9))
    fig.subplots_adjust(hspace=.35, wspace=.38)
    for j, era in enumerate(pools):
        scope = t["pool_scope"].set_index("map_pool_id").loc[era]
        period = pd.Timestamp(scope.first_observed).strftime("%b %Y") + " – " + pd.Timestamp(scope.last_observed).strftime("%b %Y")
        for i, (metric, pct) in enumerate([("round_margin", False), ("overtime", True)]):
            part = t["map_outcomes"].loc[lambda x: x.map_pool_id.eq(era) & x.metric.eq(metric)].sort_values("map_name_clean")
            interval_dots(axes[i, j], part, part.map_name_clean, COLORS[i], pct)
            title(axes[i, j], period if i == 0 else "Overtime rate")
            axes[i, j].set_xlabel("Round-score margin" if i == 0 else "Maps reaching overtime")
            axes[i, j].set_xlim((3.5, 8) if i == 0 else (0, .3))
    paths["map_pool_sensitivity"] = save(fig, out, "map_outcomes_all_recorded_pools")

    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    for color, (name, part) in zip(COLORS, data.maps.loc[data.maps.map_pool_id.eq(pool)].groupby("map_name_clean")):
        x = np.sort(part.round_margin.to_numpy()); y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=color, lw=1.8, label=f"{name}  n={len(part)}")
    ax.set_xlabel("Final round-score margin"); ax.set_ylabel("Cumulative share of maps")
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlim(0, 13); ax.set_ylim(0, 1.02)
    title(ax, "Distribution of final round margins")
    tidy(ax, "y"); ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=9)
    paths["E2_ecdf"] = save(fig, out, "E2_margin_ecdf")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    a = t["ot_block_distribution"]
    axes[0].bar(a.ot_blocks.astype(int).astype(str), a.share, color=ORANGE, width=.6)
    for x, y in enumerate(a.share): axes[0].text(x, y + .02, f"{y:.1%}", ha="center", color=ORANGE)
    axes[0].set_ylim(0, min(1, a.share.max() + .15)); axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_xlabel("Overtime blocks"); axes[0].set_ylabel("Share of overtime maps")
    title(axes[0], "Overtime length"); tidy(axes[0], "y")
    for ax, column, condition, heading, color in [
        (axes[1], "regulation_rounds", data.maps.overtime.eq(0), "Regulation maps", BLUE),
        (axes[2], "ot_rounds", data.maps.overtime.eq(1), "Additional overtime rounds", ORANGE)]:
        x = np.sort(data.maps.loc[condition, column].dropna().to_numpy())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=2.2)
        ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylabel("Cumulative share")
        ax.set_xlabel("Rounds" if column == "regulation_rounds" else "Rounds after 12–12")
        title(ax, heading); tidy(ax, "y")
    paths["E3_length"] = save(fig, out, "E3_overtime_and_round_counts")

    a = t["map_occurrence"].copy()
    pool_names = {p: chr(65 + i) for i, p in enumerate(pools)}
    keys = sorted(set(zip(a.calendar_half, a.map_pool_id)), key=lambda v: (v[0], pool_names[v[1]]))
    names = sorted(data.maps.map_name_clean.unique())
    values = np.full((len(names), len(keys)), np.nan); counts = np.zeros_like(values)
    sets = data.maps.groupby("map_pool_id").maps_available.first()
    for j, (half, era) in enumerate(keys):
        available = {x.strip() for x in sets[era].split(";")}
        for i, name in enumerate(names):
            if name not in available: continue
            q = a.loc[a.calendar_half.eq(half) & a.map_pool_id.eq(era) & a.map_name_clean.eq(name)]
            values[i, j] = float(q.share.iloc[0]) if len(q) else 0
            counts[i, j] = int(q.maps.iloc[0]) if len(q) else 0
    fig, ax = plt.subplots(figsize=(12, 6.6))
    cmap = LinearSegmentedColormap.from_list("orange", [PANEL, "#9D6634", ORANGE])
    cmap.set_bad(BG)
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=max(.25, np.nanmax(values)), aspect="auto")
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(len(keys)), [f"{half}\nPool {pool_names[era]}" for half, era in keys])
    for i in range(len(names)):
        for j in range(len(keys)):
            label = "—" if np.isnan(values[i, j]) else f"{int(counts[i, j])}\n{values[i, j]:.1%}"
            ax.text(j, i, label, ha="center", va="center", color=MUTED if np.isnan(values[i, j]) else INK, fontsize=11)
    title(ax, "Played-map occurrence")
    ax.set_xlabel("Half-year × recorded map pool", labelpad=12); ax.tick_params(length=0, pad=10)
    for spine in ax.spines.values(): spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=.03, fraction=.035, format=PercentFormatter(1))
    cb.set_label("Share of observed maps"); cb.outline.set_visible(False)
    paths["E4_occurrence"] = save(fig, out, "E4_map_occurrence")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.subplots_adjust(hspace=.35, wspace=.35)
    for ax, metric, label, color in zip(axes.flat, ["metric_kda", "metric_adr", "metric_kast", "metric_apr"],
                                       ["KDA", "ADR", "KAST", "Assists per round"], COLORS):
        a = t["role_means"].loc[lambda x: x.metric.eq(metric)].set_index("role_primary_plan").reindex(["Entry", "Rifler", "IGL", "Support", "Lurker"]).reset_index()
        interval_dots(ax, a, a.role_primary_plan, color, metric == "metric_kast")
        title(ax, label); ax.set_xlabel(label, labelpad=10)
    paths["E5_roles"] = save(fig, out, "E5_role_performance")

    metrics = ["KPR", "APR", "KD", "ADR", "KAST", "Survival"]
    a = t["radar_selected_profiles"].sort_values("ADR", ascending=False)
    reference = t["radar_reference"].set_index("metric").loc[metrics]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    close = np.r_[angles, angles[0]]
    fig, ax = plt.subplots(figsize=(9.6, 8), subplot_kw={"projection": "polar"})
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    max_radius = max(1.3, float((a[metrics] / reference.P90.to_numpy()).to_numpy().max()) + .12)
    ax.set_ylim(0, max_radius); ax.set_xticks(angles, metrics); ax.tick_params(pad=13, labelsize=12)
    ax.set_yticks([.5, 1], ["0.5", "P90"]); ax.set_rlabel_position(15)
    ax.grid(color=GRID); ax.spines["polar"].set_color(GRID)
    ax.plot(close, np.ones(len(close)), color=MUTED, ls="--", lw=1)
    for color, row in zip([ORANGE, BLUE], a.itertuples()):
        values = np.array([getattr(row, k) for k in metrics]) / reference.P90.to_numpy()
        ax.plot(close, np.r_[values, values[0]], color=color, lw=2, label=f"{row.name}  ·  n={row.maps} maps")
        ax.fill(close, np.r_[values, values[0]], color=color, alpha=.08)
        ci = t["radar_pointwise_intervals"].loc[lambda x: x.player_id.eq(row.player_id)].set_index("metric").loc[metrics]
        for angle, low, high in zip(angles, ci.ci_low / reference.P90, ci.ci_high / reference.P90):
            ax.plot([angle, angle], [low, high], color=color, lw=3.2, alpha=.6)
    avg = reference.player_balanced_mean / reference.P90
    ax.plot(close, np.r_[avg, avg.iloc[0]], color=GREEN, ls="--", lw=1.8, label="Player-balanced mean")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), frameon=False, fontsize=10)
    ax.set_title("Recent 90-day player profiles", pad=32, loc="center", fontsize=17, fontweight="bold")
    paths["E6_profiles"] = save(fig, out, "E6_player_profiles")

    a = t["stage_event_differences"].sort_values("mean_difference")
    fig, ax = plt.subplots(figsize=(12.5, max(4.8, .43 * len(a) + 1.5)))
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.scatter(a.mean_difference, range(len(a)), s=65,
               c=[ORANGE if v >= 0 else BLUE for v in a.mean_difference], zorder=3)
    ax.set_yticks(range(len(a)), [f"{r.tournament}  (n={r.player_event_pairs})" for r in a.itertuples()], fontsize=10)
    ax.set_xlabel("Mean within-player ADR difference"); title(ax, "Playoff − pre-playoff performance")
    tidy(ax); paths["E7_stages"] = save(fig, out, "E7_stage_differences")

    a = t["role_diversity_fixed20"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    if len(a):
        axes[0].scatter(a.role_entropy, a.KDA, s=35, c=ORANGE, edgecolors=PANEL, linewidths=.5, alpha=.65)
        rng = np.random.default_rng(20261116)
        axes[1].scatter(a.role_richness + rng.uniform(-.055, .055, len(a)), a.KDA, s=35,
                        c=BLUE, edgecolors=PANEL, linewidths=.5, alpha=.65)
        axes[0].set_xlim(-.025, min(1.03, max(.35, a.role_entropy.max() + .05)))
        axes[1].set_xticks(sorted(a.role_richness.unique()))
    axes[0].set_xlabel("Normalized role-label entropy"); axes[1].set_xlabel("Distinct primary-role labels")
    axes[0].set_ylabel("Pooled KDA in the same 20 maps")
    title(axes[0], "Role-label diversity and performance"); title(axes[1], "Role-label count and performance")
    for ax in axes: tidy(ax, "y")
    paths["E8_diversity"] = save(fig, out, "E8_role_diversity")

    a = t["role_matchup_extremes"].loc[lambda x: x.metric.eq("metric_adr")].head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.barh(range(len(a)), a.signed_difference,
             color=[ORANGE if v > 0 else BLUE for v in a.signed_difference], height=.58)
    labels = [f"{r.canonical_player_name_1} vs {r.canonical_player_name_2}  ·  {r.role_primary_plan}\n{r.map_name_clean}  ·  {pd.Timestamp(r.series_start):%d %b %Y}" for r in a.itertuples()]
    ax.set_yticks(range(len(a)), labels, fontsize=10); ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("ADR difference: source Team 1 − Team 2"); title(ax, "Largest observed same-role ADR gaps")
    tidy(ax); paths["E9_matchups"] = save(fig, out, "E9_same_role_gaps")

    a = t["selection_audit"].set_index("sample")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels = ["Selected wanted", "Excluded in same period"]
    values = a.loc[labels, "maps"]
    bars = ax.barh(labels[::-1], values.iloc[::-1], color=[BLUE, ORANGE], height=.48)
    for rect, value in zip(bars, values.iloc[::-1]):
        ax.text(value + values.max() * .025, rect.get_y() + rect.get_height() / 2,
                f"{value:,}", va="center", fontsize=12)
    ax.set_xlim(0, values.max() * 1.2); ax.set_xlabel("Tier 1 maps in the same observed calendar period")
    title(ax, "Selection coverage"); tidy(ax)
    paths["selection"] = save(fig, out, "selection_coverage")
    return paths
