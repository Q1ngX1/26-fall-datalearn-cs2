# 第二阶段比赛对齐

[English](README.md)

生成[第一阶段清洗表](../preprocess/README_zh-CN.md)后，在仓库根目录运行以下命令。

```bash
uv run --no-sync python src/align_match/run_pipeline.py
```

[utils/selection.py](utils/selection.py) 从固定的 Git 提交中读取 [William 的选样表](https://github.com/Q1ngX1/26-fall-datalearn-cs2/blob/4e0202503047624c7095fe20ca99cb600369252d/11.13%20William/cs2_wanted_games.csv)，选取 `is_total=False` 的地图行。本地缺少该提交时，运行 `git fetch origin`。

[run_pipeline.py](run_pipeline.py) 按 `game_id` 筛选已清洗的地图，核对两边的 `match_id` 一致，再选出地图对应的已清洗系列赛。输出沿用第一阶段的行顺序，并在双方队名列中将 `BETBOOM TEAM` 统一为 `BetBoom Team`。

| 输出 | 行数 × 列数 | 唯一键 |
| --- | ---: | --- |
| [对齐后地图表](output/tier1_games_aligned.csv) | 3,569 × 107 | `game_id` |
| [对齐后系列赛表](output/tier1_series_aligned.csv) | 1,652 × 95 | `match_id` |

覆盖情况和验收结果见[对齐审计报告](audit/alignment_report_zh-CN.md)。
