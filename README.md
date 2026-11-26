# Counter-Strike 2: Match Structure and Win Probability

A DataLearn research project exploring professional Counter-Strike 2 through statistical analysis and predictive modeling.

As four students who play and follow CS2, we wanted to investigate questions that come up naturally while watching matches. How often does a series reach its deciding map? How differently do players perform across roles? Can individual player statistics help us predict match outcomes beyond what we already know about recent team form?

**Team** · Rain, Ellie, William, and Bryan

**Status** · Development analysis complete. Held-out evaluation pending.

[Colab report](https://colab.research.google.com/drive/1KiOXIiIUch1ngwZ3jWYumGIJHY2lpeK9?usp=sharing) · [Reproducibility bundle](https://github.com/Q1ngX1/26-fall-datalearn-cs2/releases/tag/research-report-2026-11-25) · [Notebook source](notebooks/03_integrated_research_report.ipynb)

## Technologies

Python 3.12, pandas, NumPy, SciPy, Matplotlib, scikit-learn, and Jupyter.

## Research Workflow

Our selected Tier 1 archive contains 3,569 maps, including 2,946 development maps and 623 held-out maps.

- **Exploratory analysis** examines series structure, map closeness, overtime, player profiles, role changes, and tournament stages.
- **Feature engineering** reconstructs player and team histories using information available before each series. Retrospective role labels remain exclusive to descriptive analysis.
- **Round-margin estimation** models regulation scores and overtime separately.
- **Winner estimation** compares seven model families using chronological validation splits that keep entire series together.

## What We Found

- **Series structure.** Of 1,200 eligible best-of-three series, 713 (59.4%) ended in sweeps. Unequal team strengths could explain this departure from the fair-coin benchmark without requiring momentum.
- **Player responsibilities.** Across 4,546 matched team-maps, in-game leaders (IGLs) averaged 6.41 less damage per round and 3.87 more assists per 100 rounds than generic rifleman teammates. These observational differences invite further investigation into tactical responsibilities.
- **Win probability.** Ridge achieved 60.62% accuracy and 0.6641 log loss across 1,008 forward-validation maps. Recent team form alone achieved 0.6691 log loss. The 95% paired improvement interval spans zero, leaving the additional value of individual player history uncertain.

## What Remains

Our 623 held-out maps are reserved for evaluating the frozen models. Retrospective cohort selection limits generalization, while scoreboard statistics cannot isolate tactical mechanisms involving positioning, communication, or utility use.

## How to Run

### Google Colab

Download the ZIP from the [reproducibility bundle](https://github.com/Q1ngX1/26-fall-datalearn-cs2/releases/tag/research-report-2026-11-25), upload it to the Colab runtime, and select **Run All**.

### Local Jupyter

Extract the ZIP and run the following commands from the extracted bundle's root directory in a Python 3.12 environment.

```bash
python -m pip install -r project/requirements-analysis.txt
python -m jupyter lab
```

Open `CS2_Paper_Report_2026-11-25.ipynb`.

By default, the notebook reruns exploratory analyses, score baselines, and the final Ridge fit while displaying saved seven-family comparison results. Set `REFIT_MODELS = True` to rerun the model comparison as well.

## Visual Sneak Peek

![Observed BO3 sweep frequencies](docs/figures/bo3-sweeps.png)

*Observed BO3 outcomes compared with the evenly matched, independent-map benchmark.*

![Matched IGL and rifleman performance](docs/figures/igl-rifleman.png)

*Matched performance contrasts between IGLs and generic riflemen playing on the same team and map.*

## Repository Guide

| Path | Contents |
|---|---|
| [`data/prepared/`](data/prepared/) | Prepared research datasets |
| [`src/`](src/) | Analysis and modeling code |
| [`scripts/`](scripts/) | Research execution scripts |
| [Data workflow](docs/data_workflow.md) | Alignment and preprocessing |
| [Part II methodology](docs/part2_methodology.md) | Predictive modeling design |
| [Part II alternate analysis](docs/part2_alternate.md) | Additional modeling experiments |

## Data Source and Attribution

Our research builds on the [Counter-Strike Pro Matches dataset](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches) by ektarr on Kaggle. Counter-Strike 2 belongs to Valve. Additional visual sources and their respective attributions are documented in our report.
