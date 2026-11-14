# DataLearn Fall 2026 — Counter-Strike 2

A DataLearn group project exploring player contributions and teamwork in professional Counter-Strike 2 matches. The research question is still being developed.

## Data

[Counter-Strike Pro Matches on Kaggle](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches/data)

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `uv sync --group dev` to create the project environment and install its dependencies. Select the resulting `.venv` Python interpreter as the kernel when running the notebooks.

## Project structure

- [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) is the group's main notebook for the analysis and final figures.
- [`notebooks/exploration/`](notebooks/exploration/) is for individual notebooks and draft visualizations.
- [`src/data.py`](src/data.py) is reserved for shared data loading and cleaning functions.
- [`src/preprocess/`](src/preprocess/README.md) contains the raw-data audit and the reproducible Tier 1 cleaning workflow.
- `data/raw/` is where you put the original files downloaded from Kaggle. Git ignores this directory.
