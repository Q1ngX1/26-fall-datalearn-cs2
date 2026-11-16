# DataLearn Fall 2026 — Counter-Strike 2

A DataLearn group project exploring player contributions and teamwork in professional Counter-Strike 2 matches. The research question is still being developed.

## Data

[Counter-Strike Pro Matches on Kaggle](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches/data)

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `uv sync --group dev` to create the project environment and install its dependencies. Select the resulting `.venv` Python interpreter as the kernel when running the notebooks.

## Project structure

- [`notebooks/prepared_data_handoff.ipynb`](notebooks/prepared_data_handoff.ipynb) loads the approved Tier 1 prepared data and demonstrates fold-specific transforms.
- [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) preserves the original all-tiers exploration; its initial data loader is not the approved modeling cohort.
- [`notebooks/exploration/`](notebooks/exploration/) is for individual notebooks and draft visualizations.
- [`src/data.py`](src/data.py) is reserved for shared data loading and cleaning functions.
- [`src/preprocess/`](src/preprocess/README.md) contains the raw-data audit and the reproducible Tier 1 cleaning workflow.
- `data/raw/` is where you put the original files downloaded from Kaggle. Git ignores this directory.

## Rain's data preparation

The latest five tables in `Final csv/` define the target cohort. Earlier CSVs
and notebooks are preserved; the original Tier 1 archive supplies strictly
earlier history. The aligned data repairs seven map names and six score pairs.

Ready-to-use tables, feature matrices, labels, split manifests and train-only
preprocessing states are committed in [`data/prepared/`](data/prepared/).
The default dataset has **3,569 maps, 1,652 series and 35,690 player-map rows**.
Separate EDA series data retains **1,703 series**, including summary-only records.

```bash
uv run python scripts/prepare_rain_data.py
uv run python -m unittest discover -s tests -v
uv run python scripts/validate_rain_outputs.py
```

Full builds are under `data/processed/rain_v2/`; audit findings, source hashes,
repair records and validation evidence are under [`reports/rain_data_v2/`](reports/rain_data_v2/).
For the validated Python 3.12 environment, install `requirements-preprocessing.txt`.

The pipeline prepares A/B/C/D feature blocks and 288 outer/inner preprocessing
states. Sensitivity runs use separate output directories and `--no-publish`.
This step does not train a win model or evaluate reserved-test scores. DOB,
verified communication language, venue/stage, veto and real end/publication
timestamps still require evidence; missing facts remain explicit.

See [the Chinese handoff](docs/Rain_data_handoff.md) for schemas, timing rules,
missing metadata and chronological folds, and [opponent-adjusted KD](docs/Opponent_adjusted_KD.md)
for the proposed research extension.
