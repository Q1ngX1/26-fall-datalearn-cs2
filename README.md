# Counter-Strike 2: Match Structure and Win Probability

**DataLearn · Fall 2026**

**Team** · Rain, Ellie, William, and Bryan

**Status** · Development analysis complete. Held-out evaluation pending.

As four students who play and follow Counter-Strike 2, we often find ourselves debating which team has the advantage before a match. Does recent team performance tell us enough? Can individual player statistics make our predictions more reliable? And beyond predicting winners, what can match data tell us about the game itself?

We explored these questions using professional CS2 match data, from best-of-three series and player roles to round margins and win probabilities.

**[Read the Colab report](https://colab.research.google.com/drive/1KiOXIiIUch1ngwZ3jWYumGIJHY2lpeK9?usp=sharing)** · [Reproducibility bundle](https://github.com/Q1ngX1/26-fall-datalearn-cs2/releases/tag/research-report-2026-11-25) · [Notebook source](notebooks/03_integrated_research_report.ipynb)

## Technologies

Python 3.12 · pandas · NumPy · SciPy · Matplotlib · scikit-learn · Jupyter

## What We Studied

Our selected Tier 1 archive contains **3,569 maps**, with **2,946 development maps** and **623 held out** for later evaluation.

- **Match structure.** Best-of-three outcomes, map closeness, overtime, and tournament patterns.
- **Player performance.** Role profiles, role changes, and matched comparisons within teams and maps.
- **Round-margin forecasting.** Separate models for regulation scores and overtime.
- **Win probability.** Seven model families compared through chronological validation.

We reconstruct player and team histories using information available before each series and keep entire series together in validation splits. Retrospective role labels are used only for exploratory analysis.

## Key Findings

**1. Best-of-three series end early more often than a fair-coin model predicts.**

Of 1,200 eligible series, 713 (59.4%) ended in two-map sweeps. This is useful context when anticipating a deciding map, although differences in team strength could explain the result without any momentum effect.

**2. Player responsibilities appear in the scoreboard.**

Across 4,546 matched team-maps, in-game leaders (IGLs) averaged **6.41 less damage per round** and **3.87 more assists per 100 rounds** than generic rifleman teammates. The comparison helps us ask how tactical responsibilities relate to performance, although it remains observational.

**3. Recent team form is a surprisingly demanding baseline.**

On 1,008 forward-validation maps, Ridge achieved **60.62% accuracy** and **0.6641 log loss**. A model using recent team form alone achieved **0.6691 log loss**. The 95% paired improvement interval spans zero, so the additional predictive value of player history remains uncertain.

## Visual Sneak Peek

![Observed BO3 sweep frequencies](docs/figures/bo3-sweeps.png)

*Observed BO3 outcomes compared with the evenly matched, independent-map benchmark.*

![Matched IGL and rifleman performance](docs/figures/igl-rifleman.png)

*Matched performance contrasts between IGLs and generic riflemen playing on the same team and map.*

## How to Run

Download the [reproducibility bundle](https://github.com/Q1ngX1/26-fall-datalearn-cs2/releases/tag/research-report-2026-11-25).

**Google Colab**

Upload `CS2_Paper_Report_2026-11-25.zip` to the Colab runtime and select **Run All**.

**Local Jupyter**

Extract the ZIP, open a Python 3.12 environment, and run these commands from the extracted bundle's top-level directory.

```bash
python -m pip install -r project/requirements-analysis.txt
python -m jupyter lab
```

Open `CS2_Paper_Report_2026-11-25.ipynb`.

By default, the notebook reruns exploratory analyses, score baselines, and the final Ridge fit while displaying saved seven-family comparison results. Set `REFIT_MODELS = True` to rerun the full comparison.

## Repository Guide

| Path | Contents |
|---|---|
| [`data/prepared/`](data/prepared/) | Prepared research datasets |
| [`src/`](src/) | Analysis and modeling code |
| [`scripts/`](scripts/) | Research execution scripts |
| [Data workflow](docs/data_workflow.md) | Data alignment and preprocessing |
| [Part II methodology](docs/part2_methodology.md) | Predictive modeling design |
| [Part II alternate analysis](docs/part2_alternate.md) | Additional modeling experiments |

## What's Next

The **623 held-out maps** remain reserved for evaluating the frozen models. Our results also have limits. Retrospective cohort selection affects generalization, and scoreboard statistics cannot fully explain positioning, communication, or utility decisions.

## Data Source and Attribution

Match data comes from the [Counter-Strike Pro Matches dataset](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches) by ektarr on Kaggle. Counter-Strike 2 belongs to Valve. Visual sources and image credits are documented in the report.
