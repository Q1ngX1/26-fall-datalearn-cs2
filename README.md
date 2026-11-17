# Counter-Strike 2: Match Structure and Win Probability

A DataLearn research project studying professional Tier 1 CS2. We examine how series, maps and player contributions vary, then estimate single-map win probabilities from information available before a series begins.

**Status:** Competition cleaning and the frozen feature release pass validation. The two research notebooks run end to end with saved findings and figures. EDA interpretations remain limited by provisional role/stage labels and missing veto/time data. Model results are development comparisons; the reserved test has not been evaluated.

| Start here | Purpose |
| --- | --- |
| [Part I: EDA research report](notebooks/01_eda_report.ipynb) | Paper-style report covering E1–E9, formulas, results, figures and evidence limits. |
| [Part II: probability-model development](notebooks/02_model_training.ipynb) | Runnable chronological comparison of seven model families, training-size sensitivity and a fitted full-development candidate. |
| [Data readiness](reports/data_readiness/readiness.json) | Current checks and question-by-question readiness. |
| [Data workflow](docs/data_workflow.md) | Canonical tables, evidence fields, source checks and reproduction instructions. |

## Technologies

Python 3.12, Jupyter, NumPy, pandas, SciPy, Matplotlib, statsmodels and scikit-learn. The research environment is pinned in [`requirements-analysis.txt`](requirements-analysis.txt). The existing `uv.lock` belongs to the earlier competition-cleaning environment; it does not install the new notebook environment by itself.

The implemented estimators run on CPU. The notebooks can run locally, including on the teammate's RTX 5070 Ti computer, without requiring CUDA or Colab. The extended search increases the number of declared fits while retaining the same eligible data.

## Research capabilities

**Part I — EDA**

- BO3 sweeps versus three-map series, counted once per series.
- Map margins, overtime incidence, overtime blocks and round-count distributions.
- Map occurrence by half-year and recorded pool, with a complete-series exposure sensitivity.
- Observed duty-group performance, recent six-axis player profiles and traceable same-role opposing comparisons.
- Limited within-player/event stage comparisons and an audit of whether role-diversity variation supports the proposed question.
- CS2-inspired statistical figures exported as PNG and SVG, with accompanying aggregate and trace tables.

**Part II — win probability**

- Strictly earlier player history, roster/form/map features and metric-specific quality controls.
- Whole-series chronological outer/inner splits and training-only preprocessing.
- Logistic, ridge, lasso, PCA + logistic, spline logistic, random forest and histogram gradient boosting.
- Team-swap-symmetric probabilities, log loss/Brier/AUC/accuracy, reliability diagnostics and training-size comparisons.
- A locally generated candidate fitted to eligible pre-July development cases. Configurations, predictions and provenance are saved; binary estimators are rebuilt locally.

## Research workflow

1. **Audit and clean competition records.** Separate maps from series, repair verified scores/formats, retain missingness and assign stable team identities.
2. **Apply the selected cohort.** Match the approved wanted maps to cleaned records; retain additional trusted series summaries for series-level EDA.
3. **Join evidence and prepare histories.** Keep retrospective annotations separate from pre-series predictors. Freeze each series' historical features before play.
4. **Run Part I.** Generate results and assess what the available measurements can support.
5. **Run Part II.** Compare the declared configurations on chronological development periods, then review a candidate before any final test.

The full selected release contains **3,569 maps, 1,652 map-observed series and 35,690 player-map slots**. Series EDA retains **1,703 selected summaries**, including summary-only cases. The reports use development data before **1 July 2026**: **2,946 maps and 1,200 eligible BO3s**. These denominators answer different questions.

## Findings and design decisions

- **BO3 structure:** 713 of 1,200 eligible development series ended 2–0 (**59.4%**); 487 ended 2–1 (**40.6%**).
- **Overtime:** 374 of 2,946 development maps reached overtime (**12.7%**); **71.1%** of overtime maps ended in the first block.
- **Selection scope:** Wanted retains **78.4%** of available Tier 1 maps over the same development calendar period and **99.7%** within selected events. This supports a conditional event-selected study, not a claim that retrospective selection bias has disappeared.
- **Role diversity:** Only one of 91 eligible fixed-exposure players changes observed duty labels in the recent window. The current annotations cannot establish the intended flexibility/performance relationship.
- **Model development:** All seven families have been compared on **1,008 validation maps / 468 series**. Their small differences remain provisional; the independent test is unopened.

![BO3 outcomes](reports/part1_eda/figures/E1_bo3_outcomes.png)

## What remains

Actual per-map duties, verified stage formats and knockout rounds, official pool/patch details, vetoes and real map/phase timestamps still need evidence. Age and verified communication language are not available for the main feature matrix. The analysis records these limits instead of filling them with inferred facts.

The reference player-history window is 90 days. The optional seven-configuration window study is implemented but is not automatically treated as completed or as proof that 90 days is optimal. Some requested training horizons contain identical map keys because the target cohort begins in 2025.

Next steps are independent reproduction, review of the declared candidate and a locked final test. Opponent-adjusted KD remains a separate research extension; the existing context tables are not a fitted adjusted rating.

## Run the notebooks

Use **Python 3.12** in a separate virtual environment. The committed cleaned/prepared tables are sufficient for both notebooks; downloading raw Kaggle data is only needed for a full competition-cleaning rebuild.

**Windows / PowerShell**

```powershell
py -3.12 -m venv .venv-analysis
.venv-analysis\Scripts\python.exe -m pip install -r requirements-analysis.txt
.venv-analysis\Scripts\python.exe -m ipykernel install --user --name cs2-analysis --display-name "CS2 Analysis (Python 3.12)"
.venv-analysis\Scripts\python.exe -m jupyter lab
```

**macOS / Linux**

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
.venv-analysis/bin/python -m ipykernel install --user --name cs2-analysis --display-name "CS2 Analysis (Python 3.12)"
.venv-analysis/bin/python -m jupyter lab
```

Open `notebooks/01_eda_report.ipynb` or `notebooks/02_model_training.ipynb`, select **CS2 Analysis (Python 3.12)** and run all cells. The separate `.venv-analysis` leaves any earlier cleaning environment intact. Inside that environment, command-line reproduction is also available:

```bash
python scripts/execute_notebooks.py --part eda
python scripts/execute_notebooks.py --part model --profile standard
python -m unittest discover -s tests -v
python scripts/validate_data.py
python scripts/validate_research.py
```

The runner saves executed notebook outputs and code-hidden HTML reports under `reports/part1_eda/` and `reports/part2_model/`. Select `--profile extended` for the wider declared model grid. Add `--window-study` to rebuild and compare the seven player-history configurations; this takes longer and writes separate local caches.

### Rebuild or validate the data

```bash
python scripts/prepare_data.py
python scripts/validate_data.py
```

These public entry points retain the validated existing implementation. For the original raw competition pipeline and its versioned environment, use [the cleaning instructions](src/preprocess/README.md). The [independent rebuild record](reports/data_readiness/cleaning_rebuild.json) documents the byte-identical output check performed for this research release.

## Repository guide

| Location | Contents |
| --- | --- |
| `notebooks/01_eda_report.ipynb` | Primary EDA report. |
| `notebooks/02_model_training.ipynb` | Primary probability-model workflow. |
| `src/preprocess/` | Raw audit, verified repairs and canonical competition tables. |
| `src/align_match/` | Selection alignment and coverage audit. |
| `data/prepared/` | Frozen features, player-map records, chronological manifests and preprocessing states. |
| `Ellie/` | Event/stage lookup tables and their evidence limitations. |
| `src/research_data.py`, `src/eda_analysis.py`, `src/research_statistics.py` | Research joins, definitions and EDA calculations. |
| `src/model_training.py`, `src/research_plots.py`, `src/model_plots.py` | Model comparison and figure generation. |
| `reports/data_readiness/`, `reports/part1_eda/`, `reports/part2_model/` | Validation records, findings and generated outputs. |
| `11.13 William/`, `11.14 William/`, `Final csv/` | Preserved upstream handoffs and original alignment material. |

Earlier notebooks, including `notebooks/analysis.ipynb` and `notebooks/eda.ipynb`, preserve the original all-tier exploration. Their totals and loaders are not the approved Tier 1 modeling population.

## Video showcase

A walkthrough video has not been recorded. The executed notebooks and exported figures currently demonstrate the work.

## Sources and project documents

- [Counter-Strike Pro Matches — Kaggle](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches)
- [Data workflow and evidence limits](docs/data_workflow.md)
- [Competition cleaning](src/preprocess/README.md) and [selection audit](src/align_match/audit/alignment_report.md)
- [Event metadata](Ellie/README.md)
- [Opponent-adjusted KD proposal](docs/Opponent_adjusted_KD.md)

Team: Rain, Ellie, William and Bryan. No project `LICENSE` file is currently included; dataset terms should be checked at the original source.
