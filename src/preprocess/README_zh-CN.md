# Tier 1 数据预处理流程

[English](README.md)

- 原始数据审计：[简体中文](audit/audit_report_zh-CN.md) · [English](audit/audit_report.md)
- [Games 报告](games/games_report_zh-CN.md) 记录地图字段、地图和比分补录、选手覆盖与验收。
- [Series 报告](series/series_report_zh-CN.md) 记录系列赛字段、地图覆盖、赛制修正与验收。
- [交接验收](handoff_validation_zh-CN.md) 记录与 William 新增资料的匹配结果，并提供复跑命令。

## 准备输入和环境

1. 下载 [Kaggle Counter-Strike Pro Matches v10](https://www.kaggle.com/api/v1/datasets/download/ektarr/counter-strike-pro-matches?datasetVersionNumber=10)，将七个 CSV 解压到仓库根目录的 `data/raw/`。审计需要四个比赛 CSV 和 `players.csv`、`teams.csv`、`tournaments.csv`。清洗读取 `cs2_tier1_games.csv` 和 `players.csv`。
2. 在仓库根目录运行 `uv sync --locked --python 3.14.0 --group dev`。本次验证使用 uv 0.9.5、Python 3.14.0、pandas 3.1.1，依赖版本记录在仓库的 `uv.lock` 中。

用于本次审计的 Tier 1 CSV 的 SHA-256 为 `56e51c3da85fcbdec5e8b6b766e4184a0ca55f3e74715d7f116c995c66a54142`。本地七个输入文件已逐字节与 v10 压缩包核对。

## 运行流程

在仓库根目录运行：

```bash
uv run --no-sync python src/preprocess/run_pipeline.py
```

| 顺序 | 代码 | 产物 |
| --- | --- | --- |
| 1. 审计与拆表 | [utils/](utils/) 下的 `audit_raw_data.py` 和 `split.py` | 更新 [原始审计 TXT](utils/audit_raw_data_zh-CN.txt)，按 `is_total` 拆成地图和系列赛表。 |
| 2. 核对比分与赛制 | [utils/series_results.py](utils/series_results.py)、[utils/bestof.py](utils/bestof.py) | 同步修正已核实的系列赛比分、胜负和赛制，再按共用规则处理 `bestOf`。 |
| 3. 清洗系列赛 | [series/clean_series.py](series/clean_series.py) | 按已核对的记录去重，排除缺少最终比分的 `match_id=10095505`，删除汇总行的地图级字段。 |
| 4. 统一队伍编号 | [utils/team_ids.py](utils/team_ids.py) | 用系列赛建立[队伍对照表](output/tier1_team_id_crosswalk.tsv)，为两张表加上 `team1_canonical_id` 和 `team2_canonical_id`。 |
| 5. 清洗地图并导出 | [games/clean_games.py](games/clean_games.py) 和 [run_pipeline.py](run_pipeline.py) | [地图表](output/tier1_games_cleaned.csv) 7,796 行 × 107 列。[系列赛表](output/tier1_series_cleaned.csv) 5,163 行 × 95 列。 |
| 6. 导出待核实清单 | [utils/series_results.py](utils/series_results.py) | [系列赛待核实清单](output/tier1_series_review_queue.tsv) 记录缺赛制或标记冲突的场次及其地图明细条数。 |

流程直接读取原始 CSV，重新生成同名产物。单独复跑原始审计可执行：

```bash
uv run --no-sync python -X utf8 src/preprocess/utils/audit_raw_data.py --lang zh-CN > src/preprocess/utils/audit_raw_data_zh-CN.txt
```

可给审计脚本传入 `--raw-dir` 指定其他源文件目录。
