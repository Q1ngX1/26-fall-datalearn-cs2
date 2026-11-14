# Tier 1 Preprocessing

[简体中文](README_zh-CN.md)

- [Raw data audit](audit/audit_report.md) documents the source data and missing values.
- [Games report](games/games_report.md) documents map fields, verified repairs, player coverage, and validation.
- [Series report](series/series_report.md) documents series fields, map coverage, format corrections, and validation.
- [Handoff validation](handoff_validation.md) records the comparison with William's data and provides reproduction commands.

## Inputs and environment

1. Download [Kaggle Counter-Strike Pro Matches v10](https://www.kaggle.com/api/v1/datasets/download/ektarr/counter-strike-pro-matches?datasetVersionNumber=10). Extract its seven CSVs to `data/raw/` at the repository root. The audit uses all seven. Cleaning reads `cs2_tier1_games.csv` and `players.csv`.
2. From the repository root, run `uv sync --locked --python 3.14.0 --group dev`. Validation used uv 0.9.5, Python 3.14.0, and pandas 3.1.1. The repository's `uv.lock` records dependency versions.

The Tier 1 source CSV has SHA-256 `56e51c3da85fcbdec5e8b6b766e4184a0ca55f3e74715d7f116c995c66a54142`. All seven local inputs were compared byte for byte with the v10 archive.

## Run the pipeline

Run this from the repository root.

```bash
uv run --no-sync python src/preprocess/run_pipeline.py
```

| Step | Code | Output |
| --- | --- | --- |
| 1. Audit and split | [audit_raw_data.py](utils/audit_raw_data.py) and [split.py](utils/split.py) | Regenerate the raw audit in [English](utils/audit_raw_data.txt) and [Simplified Chinese](utils/audit_raw_data_zh-CN.txt). Split the source by `is_total`. |
| 2. Verify results and formats | [series_results.py](utils/series_results.py) and [bestof.py](utils/bestof.py) | Apply verified score, winner, and format corrections before resolving `bestOf`. |
| 3. Clean series | [clean_series.py](series/clean_series.py) | Deduplicate reviewed records, exclude `match_id=10095505` because it lacks a final score, and drop map fields from summaries. |
| 4. Assign canonical team IDs | [team_ids.py](utils/team_ids.py) | Build the [team crosswalk](output/tier1_team_id_crosswalk.tsv) and add `team1_canonical_id` and `team2_canonical_id` to both tables. |
| 5. Clean maps and export | [clean_games.py](games/clean_games.py) and [run_pipeline.py](run_pipeline.py) | [Games](output/tier1_games_cleaned.csv) has 7,796 rows × 107 columns. [Series](output/tier1_series_cleaned.csv) has 5,163 rows × 95 columns. |
| 6. Export the review queue | [series_results.py](utils/series_results.py) | The [series review queue](output/tier1_series_review_queue.tsv) lists missing or conflicting formats and the number of available map rows. |

To regenerate only the English raw audit, run the following command. For Simplified Chinese, add `--lang zh-CN` and redirect to `src/preprocess/utils/audit_raw_data_zh-CN.txt`. Use `--raw-dir` to specify a different source directory.

```bash
uv run --no-sync python -X utf8 src/preprocess/utils/audit_raw_data.py > src/preprocess/utils/audit_raw_data.txt
```
