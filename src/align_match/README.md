# Phase 2 Match Alignment

[简体中文](README_zh-CN.md)

Run from the repository root after generating the [phase 1 cleaned tables](../preprocess/README.md).

```bash
uv run --no-sync python src/align_match/run_pipeline.py
```

[utils/selection.py](utils/selection.py) reads the map rows marked `is_total=False` in William's [selection CSV](https://github.com/Q1ngX1/26-fall-datalearn-cs2/blob/4e0202503047624c7095fe20ca99cb600369252d/11.13%20William/cs2_wanted_games.csv) directly from the pinned Git commit. If the commit is unavailable locally, run `git fetch origin`.

[run_pipeline.py](run_pipeline.py) uses `game_id` to select the cleaned map rows and checks that their `match_id` values agree with William's. It then selects the cleaned series referenced by those maps. The exports follow the phase 1 row order and standardize `BETBOOM TEAM` to `BetBoom Team` in both team name columns.

| Output | Rows × columns | Unique key |
| --- | ---: | --- |
| [Aligned maps](output/tier1_games_aligned.csv) | 3,569 × 107 | `game_id` |
| [Aligned series](output/tier1_series_aligned.csv) | 1,652 × 95 | `match_id` |

See the [alignment audit](audit/alignment_report.md) for coverage and validation.
