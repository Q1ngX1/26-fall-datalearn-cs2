# Tier 1 系列赛表报告 / Series report

本报告覆盖 Kaggle v10 系列赛汇总与地图覆盖、共用赛制修正及验收。地图字段、比分补录和选手覆盖见 [Games 报告](../games/games_report.md)。复跑方式见 [流程 README](../README.md)。

## Source inventory

| File | Rows | Columns | Map rows | Series summary rows | Blank cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cs2_all_tiers_games.csv` | 24,001 | 98 | 12,569 | 11,432 | 490,314 |
| `cs2_tier1_games.csv` | 12,962 | 98 | 7,796 | 5,166 | 141,975 |
| `cs2_tier2_games.csv` | 9,635 | 98 | 4,277 | 5,358 | 289,425 |
| `cs2_tier3_games.csv` | 1,404 | 98 | 496 | 908 | 58,914 |
| `players.csv` | 1,569 | 2 | — | — | 226 |
| `teams.csv` | 22,856 | 2 | — | — | 2 |
| `tournaments.csv` | 402 | 1 | — | — | 0 |

## 系列赛字段和地图覆盖

`match_id` 标识系列赛。原始表用 `is_total=True` 标识汇总行。系列赛字段包括 `datetime`、`tournament`、双方队伍 ID 和名称、`bestOf`、`games_played`、`score1_match`、`score2_match` 和原始 `team1_win`。比分表示双方赢下的地图数。`games_played` 是实际地图数。汇总行上的 `game_id`、地图名、地图比分和选手表现需要按来源核对才能用于地图分析。

| 核查项 | Tier 1 结果 |
| --- | ---: |
| 汇总行 | 5,166 |
| 不同 `match_id` | 5,164 |
| 只有系列赛汇总，缺地图明细 | 1,424 |
| 有地图行但少于 `games_played` | 466 |
| 汇总结果缺失 | 1 |
| 汇总行缺 `map_name` | 3,466 |
| 汇总行各缺 `score1_game`、`score2_game` | 3,462 |

上表描述原始数据。原始和清洗输出的时间顺序为从新到旧。做历史窗口时按 `datetime` 升序处理，同时间戳互不使用对方结果，按 `match_id` 成组切分。

## 系列赛去重记录

| `match_id` | 对阵 | 保留的汇总 `game_id` | 移除的汇总 `game_id` | 依据 |
| --- | --- | --- | --- | --- |
| `7287899` | K27 vs. WW Team | `-153225` | `-153223` | K27 在 Mirage 和 Dust2 分别赢 13–6 和 13–7，支持保留行的系列赛比分 2–0 和 `team1_win=1`。移除行记录了 `team1_win=0` 和 Overpass 0–0。 |
| `7298940` | Lavked vs. 100 Thieves | `-153267` | `-153266` | 两条汇总的系列赛比分均为 1–2，与三条地图记录一致。保留行的赛事名称与该场的三条地图行一致。 |

去重规则纳入 [clean_series.py](clean_series.py)。去重后，汇总行的 `game_id` 有 1,424 / 5,164 个空值（27.6%）。脚本在导出时删除该列。需要追溯汇总行的标识时，可按 `match_id` 回查原始 CSV。

`match_id=10095505`（美国对加拿大）的 `score1_match` 和 `score2_match` 均为空，地图表也没有对应记录。去重后从系列赛输出中移除这一行。原始记录可按 `match_id` 回查。

系列赛导出同时删除 `score1_game`、`score2_game`、`map_id` 和 `map_name`。原始汇总行的这些单图字段可能留空，也可能带有未开打的地图。例如 `match_id=7302876` 的汇总行记录了 Nuke 0–0，Falcons 以 3–0 结束系列赛，Nuke 未开打。汇总行上的原值可按 `match_id` 回查原始 CSV。[HLTV 比赛页](https://www.hltv.org/matches/2395002/furia-vs-falcons-iem-cologne-major-2026)

清洗后 5,163 个 `match_id` 全部非空且唯一，两列系列赛比分均无缺失。以地图表为左表按 `match_id` 做多对一关联，7,796 条地图行全部匹配。单张地图的 ID、名称和比分从 `games` 表读取。系列赛的总比分从 `score1_match` 和 `score2_match` 读取。

`bestof.py` 把 `1.0`、`3.0`、`5.0` 等表示统一为 `1`、`3`、`5`，并优先用同一 `match_id` 下已有且一致的赛制补齐。当两张表都缺有效赛制时，脚本检查队伍和系列赛比分是否一致、地图 ID 是否完整且唯一、地图行数是否等于 `games_played`，以及逐图算出的胜场是否等于最终系列赛比分。符合这些条件的多地图系列赛，按标准先到目标胜场的规则推断：胜方赢 2 张填 BO3，赢 3 张填 BO5。只有一张地图、证据不完整或存在冲突时，空值保留。由于推断使用了赛后结果，若将 `bestOf` 作为赛前特征，应仅使用赛前可知的赛制。

## 外部赛制核实记录

2026 年 11 月 12 日核对下列比赛。`utils/bestof.py` 按 `match_id` 将已核实的赛制填入两张表的空值，复跑时直接使用代码中记录的值。

| `match_id` | 比赛 | 填入 `bestOf` | 来源和核对备注 |
| --- | --- | ---: | --- |
| `1518000` | QUAZAR vs. ROFLAN SQUAD | `1` | HLTV 标注 BO1。Kaggle 汇总行记录 Mirage `13–10`，HLTV 记录 `13–11`，比分差异留待单独核对。 [HLTV 比赛页](https://www.hltv.org/matches/2374732/quazar-vs-roflan-squad-iem-rio-2024-europe-open-qualifier-1) |
| `1518003` | B8 vs. BLEED | `1` | HLTV 归入 BO1，Nuke `13–8` 与原始地图记录一致。 [HLTV 比赛页](https://www.hltv.org/matches/2374727/b8-vs-bleed-iem-rio-2024-europe-open-qualifier-1) · [HLTV BO1 结果](https://www.hltv.org/results?bestOfX=BestOf1&player=13670) |

## 赛制更正

以下 20 场原为 BO1，比赛记录确认是 BO3。同步修正 24 条地图行和 20 条系列赛汇总行。

| match_id | 比赛 | 赛制证据 |
| --- | --- | --- |
| `10080161` | EYEBALLERS – Hesta | [BO3 比赛记录](https://www.hltv.org/stats/matches/mapstatsid/195864/hesta-vs-eyeballers) |
| `1820216` | Legacy – RED Canids | [BO3 比赛记录](https://www.hltv.org/matches/2376995/legacy-vs-red-canids-perfect-world-shanghai-major-2024-americas-rmr) |
| `1263575` | OG – ATOX | [BO3 比赛记录](https://www.hltv.org/matches/2372467/og-vs-atox-mesa-nomadic-masters-spring-2024) |
| `1263578` | Aurora – Lynn Vision | [BO3 比赛记录](https://www.hltv.org/matches/2372464/aurora-vs-lynn-vision-mesa-nomadic-masters-spring-2024) |
| `934500` | legacy – mibr | [BO3 比赛记录](https://www.hltv.org/matches/2370204/legacy-vs-mibr-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934501` | red-canids – oddik | [BO3 比赛记录](https://www.hltv.org/matches/2370202/red-canids-vs-oddik-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934502` | furia – complexity | [BO3 比赛记录](https://www.hltv.org/matches/2370203/furia-vs-complexity-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934503` | pain – imperial | [BO3 比赛记录](https://www.hltv.org/matches/2370201/pain-vs-imperial-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934504` | m80 – wildcard | [BO3 比赛记录](https://www.hltv.org/matches/2370200/m80-vs-wildcard-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934505` | boss – liquid | [BO3 比赛记录](https://www.hltv.org/matches/2370199/boss-vs-liquid-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `10066736` | pain – case | [BO3 比赛记录](https://www.hltv.org/matches/2369310/pain-vs-case-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066737` | red-canids – flamengo | [BO3 比赛记录](https://www.hltv.org/matches/2369311/red-canids-vs-flamengo-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066738` | bestia – w7m | [BO3 比赛记录](https://www.hltv.org/matches/2369308/bestia-vs-w7m-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `799131` | flamengo – galorys | [BO3 比赛记录](https://www.hltv.org/matches/2369302/flamengo-vs-galorys-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `799132` | case – adalyamigos | [BO3 比赛记录](https://www.hltv.org/matches/2369301/case-vs-adalyamigos-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066673` | legacy – red-canids | [BO3 比赛记录](https://www.hltv.org/matches/2369300/legacy-vs-red-canids-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066672` | mibr – bestia | [BO3 比赛记录](https://www.hltv.org/matches/2369299/mibr-vs-bestia-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066128` | FLUFFY AIMERS – LOS | [BO3 比赛记录](https://draft5.gg/partida/26930-FLUFFY-AIMERS-vs-LOS-PGL-CS2-Major-Copenhagen-2024%3A-North-American-RMR-Closed-Qualifier) |
| `10066122` | M80 – Wildcard | [BO3 比赛记录](https://www.hltv.org/matches/2369009/m80-vs-wildcard-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |
| `10066123` | Party Astronauts – Complexity | [BO3 比赛记录](https://www.hltv.org/matches/2369010/party-astronauts-vs-complexity-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |

`bestof_result_conflict` 标记赛制、系列赛比分和实际地图数不一致。缺任一字段时留空。含地图明细的 9 场冲突已修正。地图表现在有 0 条冲突，系列赛表有 49 条冲突和 76 条赛制缺失。

| 清洗输出 | 行数 | BO1 | BO3 | BO5 | `bestOf` 仍缺失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 地图表 | 7,796 | 593 | 6,964 | 239 | 0 |
| 系列赛表 | 5,163 | 1,119 | 3,900 | 68 | 76 |

清洗后的系列赛表为 **5,163 行 × 95 列**。原始逐列统计见 [审计 TXT](../utils/audit_raw_data.txt)。清洗输出见 [tier1_series_cleaned.csv](../output/tier1_series_cleaned.csv)。

## 比分与赛制冲突复核

`7298927`（NRG 对 Voca）的原始汇总写为 1–1，逐图比分是 Mirage 13–4、Inferno 13–3。PGL 官方赛程确认 NRG 以 2–0 赢得这场 BO3。两张表的系列赛比分改为 2–0，`team1_win` 改为 1。[PGL 官方赛程](https://www.pglesports.com/cs2/pgl-bucharest-2026/) · [逐图比分](https://www.hltv.org/matches/2393006/nrg-vs-voca-pgl-bucharest-2026)

以下 8 场是 2025 年 11 月 29 日布达佩斯 Major 第二阶段的单图比赛。逐图比分与原始地图记录相符，两张表的 `bestOf` 改为 1，并按已核实的最终比分同步 `team1_win`。比分顺序沿用本地表。[第二阶段比赛记录](https://www.hltv.org/results?event=8505)

| `match_id` | 对阵 | 地图比分 |
| --- | --- | --- |
| 5711839 | Liquid 对 PARIVISION | Dust2 3–13 |
| 5711840 | B8 对 fnatic | Ancient 13–11 |
| 5711841 | MIBR 对 Passion UA | Mirage 10–13 |
| 5711842 | Aurora 对 FaZe | Dust2 10–13 |
| 5711843 | Astralis 对 M80 | Ancient 11–13 |
| 5711844 | NAVI 对 Imperial | Mirage 13–10 |
| 5711845 | 3DMAX 对 FlyQuest | Inferno 13–7 |
| 5711846 | TYLOO 对 Ninjas in Pyjamas | Nuke 8–13 |

修正在 [series_results.py](../utils/series_results.py) 中维护。重跑会生成[待核实清单](../output/tier1_series_review_queue.tsv)，包含 49 场赛制与结果冲突和 76 场赛制缺失。这 125 场在地图表中均无对应行，系列赛记录保留。当前做 BO3 比例统计时，仅纳入赛制已知且结果无冲突的系列赛。

## 统一队伍编号

原始队伍 ID 各自只出现在一个系列赛中。去重后，[team_ids.py](../utils/team_ids.py) 从系列赛的两侧建立[队伍对照表](../output/tier1_team_id_crosswalk.tsv)，用原 ID 将新编号回填到所有地图。两张主表保留原 ID 和队名，新增 `team1_canonical_id` 和 `team2_canonical_id`。

- 队名先做 Unicode NFKC 规范化，折叠大小写和多余空白。用处理后的队名生成固定编号，同一个名称键重跑时得到相同编号。
- `BetBoom Team` 和 `BETBOOM TEAM` 合并为同一个编号。原始全量表的 `match_id=7298778` 中，原 ID `289157` 出现过这两种写法。对照表将此例标为 `verified_case_alias`，其余记录标为 `normalized_name`。
- 主队、青训队和其他不同名称各有自己的编号。MOUZ 与 MOUZ NXT、Natus Vincere Junior 与 FUT Esports 分别保留独立编号。跨组织阵容延续、改名、跨语言别名与同名歧义仍需逐案核实。579 是本版按队名生成的编号数。
- 对照表收录 10,326 个原 ID，每个原 ID 只对应一个系列赛参赛方。两张表双方的新编号均齐全，所有地图都与所属系列赛的队伍编号逐侧一致，同场双方没有被归为同一队。
