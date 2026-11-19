# Counter-Strike 2: Match Structure and Win Probability

A DataLearn research project studying professional Tier 1 CS2. We examine how series, maps and player contributions vary, then estimate single-map win probabilities from information available before a series begins.

**Status.** Part I has executed findings and figures. Part II has a revised training workflow and an executed implementation check. The full revised development search is ready to run. Reserved test scores remain pending.

| Start here | Purpose |
| --- | --- |
| [Part I: EDA research report](notebooks/01_eda_report.ipynb) | Paper-style report covering E1–E9, formulas, results, figures and evidence limits. |
| [Part II: probability-model development](notebooks/02_model_training.ipynb) | Research notebook with training matrix diagnostics and a runnable, chronological model comparison. |
| [Part II methods and handoff](docs/part2_methodology.md) | Estimator formulas, historical windows, sensitivity studies and instructions for the teammate running the search. |
| [Lightweight baselines and BO3](docs/part2_alternate.md) | Executed logistic and overtime-aware score comparisons, feature units, and a conditional BO3 calculator. |
| [Data readiness](reports/data_readiness/readiness.json) | Current checks and question-by-question readiness. |
| [Data workflow](docs/data_workflow.md) | Canonical tables, evidence fields, source checks and reproduction instructions. |

## Technologies

Python 3.12, Jupyter, NumPy, pandas, SciPy, Matplotlib, statsmodels and scikit-learn. The research environment is pinned in [`requirements-analysis.txt`](requirements-analysis.txt). The existing `uv.lock` belongs to the earlier competition-cleaning environment; it does not install the new notebook environment by itself.

The seven core estimators run on CPU. The extended profile adds a joint opponent-adjusted KD study and an optional XGBoost challenger. The device check reads the actual NVIDIA model and driver on the training machine.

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
- Logistic, ridge, lasso, shared player PCA + ridge logistic, spline logistic, random forest and classic gradient boosting.
- Seven player lookbacks, six requested classifier training horizons, and A–D feature blocks. The same validation maps support the main comparisons.
- Team-swap probabilities, paired log-loss intervals, calibration, and sensitivity to opponent history, roster continuity and availability delay.
- Resumable development runs and a separate final evaluation entry point. The study writes the selected candidate, fit states and predictions to a local run directory.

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
- **Training matrix:** Fold A has **1,938 training maps and 18 active predictors** under the reference configuration. The first two shared player components explain **93.4%** of the four-metric input variance. Predictive performance determines how many components to retain.
- **Lineup continuity:** Among comparable team lineups, all five players match **76.8%** of the time at a 30–60 day lag and **27.2%** at 180–210 days. The notebook reports comparable-sample counts. These differences describe observed lineups, which can change because of substitutes as well as transfers.

![BO3 outcomes](reports/part1_eda/figures/E1_bo3_outcomes.png)

## What remains

Actual per-map duties, verified stage formats and knockout rounds, official pool/patch details, vetoes and real map/phase timestamps still need evidence. Age and verified communication language are not available for the main feature matrix. The analysis records these limits instead of filling them with inferred facts.

The reference player-history window is 90 days. We compare it with shorter, longer and time-decayed player windows. The wanted targets begin in January 2025, so the 18-month, 24-month and fixed-start choices reuse the same A/B training maps. Resolving the value of a full 24 months needs comparable target coverage in 2024.

The next research step is the full revised development run. The previous [pilot notebook](https://github.com/Q1ngX1/26-fall-datalearn-cs2/blob/3f627687049697c5a8de271a0506ac1dbc497b86/notebooks/02_model_training.ipynb) and its [saved results](reports/part2_model/) document the earlier implementation.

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

Open `notebooks/01_eda_report.ipynb` or `notebooks/02_model_training.ipynb` with the **CS2 Analysis (Python 3.12)** kernel. Part I calculates the EDA. Part II's default Run All checks real input structure and fits seven small models on synthetic data. Inside the analysis environment, the following commands reproduce the notebooks and validate the repository.

```bash
python scripts/execute_notebooks.py --part eda
python scripts/execute_notebooks.py --part model
python -m unittest discover -s tests -v
python scripts/validate_data.py
python scripts/validate_research.py
```

The runner saves executed notebooks and HTML reading copies. Part II's lightweight checks and PCA figure live under `reports/part2_protocol_check/`.

### Run the full Part II development study

Invoke the Python executable from the analysis environment. Use `.venv-analysis\Scripts\python.exe` in PowerShell if you have not activated it.

```bash
python scripts/run_part2.py --doctor
python scripts/run_part2.py --plan-only --profile standard
python scripts/run_part2.py --profile standard --workers 8
```

Standard runs the seven core estimator grids, window comparisons and sensitivity checks on CPU. To add the optional XGBoost study, install [the accelerated requirements](requirements-accelerated.txt) and run:

```bash
python -m pip install -r requirements-accelerated.txt
python scripts/run_part2.py --profile extended --device auto --workers 8
```

`--device auto` selects CUDA for the XGBoost challenger when the detected GPU and installed build support it. On Windows, see [XGBoost's installation guide](https://xgboost.readthedocs.io/en/stable/install.html) for the Visual C++ runtime if needed. The optional device path can be selected explicitly with `--device cpu` or `--device cuda`.

Formal results are written to `reports/part2_runs/<profile>/`. Start with `summary.json`, `window_by_fold.csv`, `model_comparison.csv`, and `paired_intervals.csv`. Rerunning the same command reuses completed fit checkpoints. In the notebook, set `RUN_STUDIES = True` and select the desired profile to launch the study there.

Run `python scripts/run_alternate_baselines.py` for the CPU-only comparison using the original player rates, form, and separate regulation and overtime outcomes. The [baseline report](docs/part2_alternate.md) also gives an example BO3 calculation using an observed series score and supplied map probabilities.

The final evaluation uses the separate freeze and evaluation commands in the [Part II methods and handoff](docs/part2_methodology.md#7--冻结与最终评价).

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
| `src/part2_pipeline.py`, `src/part2_protocol.py`, `src/adjusted_kd.py` | Part II experiments and opponent model. |
| `reports/data_readiness/`, `reports/part1_eda/`, `reports/part2_protocol_check/` | Data validation, EDA findings and Part II implementation checks. |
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
