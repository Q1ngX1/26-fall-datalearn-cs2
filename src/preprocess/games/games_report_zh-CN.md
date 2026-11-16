# Tier 1 地图表报告

[English](games_report.md)

本报告覆盖 Kaggle v10 单地图记录的原始审计、修复证据和验收。系列赛汇总及共用赛制修正见 [Series 报告](../series/series_report_zh-CN.md)。复跑方式见 [流程 README](../README_zh-CN.md)。

## 字段字典

比赛表有 18 个比赛字段，以及双方十个选手槽位各 8 个字段，共 98 列。

| 类别 | 字段 | 含义与用途 |
| --- | --- | --- |
| 记录标识 | `match_id`, `game_id`, `is_total` | 系列赛 ID、地图记录 ID、汇总标记。`match_id` 用于系列赛分组，`game_id` 用于地图级去重和关联。 |
| 赛事和时间 | `tournament`, `datetime` | 赛事名称、源数据时间戳。按时间建立历史窗口，时间戳精度见下文。 |
| 双方队伍 | `team1_id`, `team1`, `team2_id`, `team2` | 两队的原始 ID 和显示名称。跨系列赛历史使用统一队伍 ID。 |
| 赛制与系列赛结果 | `bestOf`, `games_played`, `score1_match`, `score2_match`, `team1_win` | BO 赛制、源数据记录的实际地图数、双方系列赛比分和原始 Team 1 胜负标记。实际地图数和系列赛最终比分仅用于核对及历史分析。 |
| 地图与地图结果 | `map_id`, `map_name`, `score1_game`, `score2_game` | 地图标识与名称，以及双方在这张地图上赢下的回合数。 |
| 选手身份 | `team{t}_player{i}_id`, `team{t}_player{i}` | 选手 ID 和显示名。`t` 为 1 或 2，`i` 为 1 到 5。历史按选手 ID 连接，槽位用于记录本行的队伍和位置。 |
| 选手赛后表现 | 同一选手前缀加 `_kills`, `_deaths`, `_assists`, `_adr`, `_kast`, `_kddiff` | 击杀、死亡、助攻、每回合平均伤害、KAST 百分比、击杀减死亡。KAST 在源表里是百分数尺度。计算赛前特征时只读取更早且已结束地图上的表现。 |

维表可用来补查显示名和验证键。Tier 1 单地图行中，已有的选手 ID、队伍 ID 和赛事名称均能在对应维表中找到。

| 文件 | 字段 | 缺失与处理 |
| --- | --- | --- |
| `players.csv` | `player_id`, `player_name` | ID 无空白或重复，226 个名称缺失。保留 ID；显示名可用比赛表里同一 ID 的可核实名字补齐，有别名歧义时保留源值或显示 ID。 |
| `teams.csv` | `team_id`, `team_name` | ID 无空白或重复，2 个名称缺失（`234049`、`234050`）。按 ID 查找可核实名称，找不到时显示 ID。 |
| `tournaments.csv` | `tournament` | 402 个名称均非空且唯一。可核对赛事名称。源表只提供赛事名称，分阶段、赛事级别等属性需有额外来源。 |

## 缺失值审计

按字符串读取原 CSV 后，检查了空白、`NA`、`N/A`、`NaN`、`NULL`、`None` 和 `<NA>` 等标记。本批七个文件中观察到的缺失都是空白。预处理时把空白统一为 `pd.NA`，按字段转换类型，并将非空但解析失败的值另列为异常。实际的 `0` 保留。Tier 1 地图记录的十个助攻列中有 1,316 个真实的零值。

Tier 1 的 141,975 个空白单元格中，126,344 个来自系列赛汇总行，15,631 个来自单地图行。直接使用整表缺失率会混入汇总行上的地图字段空白。下表以 7,796 条 Tier 1 地图行为分母。涉及十个选手槽位的项目同时列出空白单元格数和受影响地图数，地图之间的缺失项目可以重叠。

| 缺失字段 | Tier 1 地图中观测到的缺失 | 处理规则 |
| --- | --- | --- |
| `bestOf` | 7 张 | 将 `1`/`1.0`、`3`/`3.0`、`5`/`5.0` 统一为可空整数。可从同一 `match_id` 的可信非空赛制补齐，有冲突或查无资料时保留 NA。`games_played` 是打了几张图，BO3 可能只打两张。 |
| `score1_game`, `score2_game` | 同一批 25 张，两列同时为空 | 保留待查记录。双方比分可核实后再生成标签、总回合数和历史胜率更新。缺比分时，`team1_map_win` 保留 NA，并排除出有监督训练和胜率分母。 |
| `map_id`, `map_name` | 同一批 44 张，两列同时为空，含全部 25 张缺比分记录 | 保留 NA，排除出需要已知地图的训练样本和按地图汇总的历史。其余 19 张有比分的记录仍可用于整体队伍胜率。若后续某一列有值，可通过已核实的一对一地图映射补另一列。 |
| `team{t}_player{i}_id` | 1,689 格，涉及 515 张 | 保留缺失并标记阵容不完整。只有身份可通过独立记录唯一核实时才补 ID。该槽位暂不参与按人历史或完整五人阵容统计，同张地图的其他可用选手仍可保留。 |
| `team{t}_player{i}` | 1,971 格，涉及 682 张 | 有 ID 时从 `players.csv` 或同 ID 的可靠名字补显示名。无可靠名称时留空。名称只用于展示，按人关联使用 ID。 |
| `*_kills`, `*_deaths` | 每项 1,971 格，各涉及 682 张 | 保留 NA。历史 K/D 用同一批击杀和死亡均有效的记录，先分别求和，再相除。分母为 0 或可用记录数为 0 时，K/D 保留 NA。 |
| `*_assists` | 1,971 格，涉及 682 张 | 保留 NA。计算历史每回合助攻时，仅纳入助攻和总回合数均有效的地图，并用同一批地图求分子与分母。真实零助攻正常计入。 |
| `*_adr`, `*_kast` | 每项 1,971 格，各涉及 682 张 | 保留 NA。各指标分别使用该指标和总回合数均有效的历史地图计算回合数加权平均，记录可用地图数与回合数。 |
| `*_kddiff` | 1,971 格，涉及 682 张 | 若击杀和死亡均有效，可由 `kills - deaths` 重算。本批缺失与击杀、死亡同步，因此这些空值保留 NA。 |

Tier 1 地图行的 `match_id`、`game_id`、`datetime`、`tournament`、双方队伍 ID 和名称、`score1_match`、`score2_match`、`is_total`、`team1_win`、`games_played` 均无空白，`game_id` 无重复。共 720 张地图至少有一项字段缺失。选手姓名和六项表现的空白在各槽位同时出现，其中有 282 个槽位仍有选手 ID。该 ID 可用于记录已知阵容，表现字段继续保留 NA。

作为覆盖率对照，Tier 2 有 1,529 / 4,277 张地图存在任一空白，Tier 3 有 170 / 496 张。两档缺失字段属于同一批类别。Tier 2 缺 `bestOf` 14 张、缺地图比分 9 张、缺地图标识 40 张；Tier 3 分别是 0、1、6 张。Tier 2 和 Tier 3 有选手 ID 缺失的地图分别为 931 和 105 张，有选手名字或表现缺失的地图分别为 1,496 和 166 张。系列赛汇总行还会缺 `game_id`、地图字段、部分阵容或选手统计、赛制和系列赛结果，个别 Tier 2 汇总行也缺队名。汇总行的这些字段不参与地图级填补。补查系列赛赛制只使用同 `match_id` 下明确且一致的 `bestOf`。

## 供建模使用的检查

### 系列赛与单地图的胜负字段

下表以 `match_id=7311743` 的 Ancient 地图为例。Team 1 是 BETBOOM TEAM，Team 2 是 FURIA Esports。

| 字段 | 层级 | 含义 | Ancient 示例 |
| --- | --- | --- | --- |
| `match_id` | 系列赛 | 系列赛汇总行和所属地图行共用的 ID。 | `7311743` |
| `game_id` | 单地图 | 在地图行上标识具体一张地图。 | `155543` |
| `is_total` | 记录行 | `True` 表示系列赛汇总，`False` 表示单地图。 | `False` |
| `bestOf` | 系列赛 | 原定 BO 赛制，数值表示该赛制最多打几张地图。 | `5`（BO5） |
| `games_played` | 系列赛 | 源数据记录的实际出赛地图数。CSV 收录的地图行可能更少。 | 实际打了 `5` 张，CSV 收录 4 张 |
| `score1_match` | 系列赛 | Team 1 在整场系列赛中赢下的地图数。 | `2` |
| `score2_match` | 系列赛 | Team 2 在整场系列赛中赢下的地图数。 | `3` |
| `score1_game` | 单地图 | Team 1 在这一张地图上赢下的回合数。 | `19` |
| `score2_game` | 单地图 | Team 2 在这一张地图上赢下的回合数。 | `16` |
| `team1_win` | 本例为系列赛 | 原始胜负标记。在与地图比分冲突的 296 条 Tier 1 地图行中，这一列均与系列赛比分推导的胜负一致。 | `0`，BETBOOM 以 2–3 输掉系列赛 |
| `team1_map_win` | 单地图 | 根据单图比分生成的预测目标。双方比分有效且不相同时，Team 1 赢记 `1`，Team 2 赢记 `0`。比分缺失、无效或打平时保留缺失。 | `1`，BETBOOM 以 19–16 赢下 Ancient |

原始地图比分可生成 7,771 条标签。补齐 25 条已核实比分后，清洗后的地图 CSV 有 7,796 条有效 `team1_map_win` 标签。见下方补录记录。

1. **生成地图标签。** 双方比分有效且不相同时，令 `team1_map_win = int(score1_game > score2_game)`。Tier 1 有 296 张地图的源 `team1_win` 与地图比分不一致。保留原列供追溯。按有效比分和已知地图标识筛选后有 **7,752** 张地图，其中 **7,082** 张的十人 ID 及 `kills`、`deaths`、`assists`、`adr`、`kast` 均齐全。这个完整行数量用于衡量覆盖率。
2. **为不同用途选可用记录。** 例如，一张地图可以有可用标签，同时缺一名选手的 ADR。标签仍可用，其他选手的表现也可各自进入历史。构造双方五人聚合特征时，记录每项指标有数据的选手数。历史不足导致的 NA 留到特征构造之后处理；如果填补，每个时间折只用训练段拟合填补参数。
3. **确认时间边界。** Tier 1 有 2,868 个 `match_id` 内多张地图共享 `datetime`，原始时间戳也没有显式时区。第一版按 `match_id` 成组做时间切分，赛前特征只使用时间严格更早且已结束的历史，同一系列赛的地图不互相提供历史结果。使用当前地图特征时，需要在预测时已知地图；如果评估时点设在 veto 前，则移除这类特征。

## 地图标识与比分补录

核查日期为 2026 年 11 月 12 日。范围是 Kaggle v10 地图表中双方地图比分同时为空的 25 条现有记录。按日期、赛事、队伍和系列赛结果定位比赛。BO1 对照唯一出赛地图，BO3 对照现有地图或同名选手的单图击杀、死亡和 ADR。下列比分均按 Kaggle 的 Team 1、Team 2 顺序。地图 ID 使用 Kaggle 的现有编码。

| match_id | game_id | 地图 | 地图 ID | 比分 | 对照依据及来源 |
| --- | --- | --- | ---: | --- | --- |
| `6908080` | `125742` | Ancient | 24 | 11–13 | b1t 17–17，ADR 95.9。汇总行的 Dust2 属于第三张图。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/222699/fut-vs-natus-vincere) |
| `5167054` | `124602` | Overpass | 4 | 9–13 | apEX 6–15，ADR 45.5。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/212515/vitality-vs-virtuspro) |
| `3051906` | `123280` | Inferno | 5 | 13–2 | BO1 唯一地图。 [比赛记录](https://www.hltv.org/matches/2382429/virtuspro-vs-og-blasttv-austin-major-2025-stage-2) |
| `3051908` | `123275` | Dust2 | 6 | 13–3 | BO1 唯一地图。 [比赛记录](https://www.hltv.org/matches/2382428/faze-vs-heroic-blasttv-austin-major-2025-stage-2) |
| `3037941` | `123241` | Inferno | 5 | 13–9 | BO1 唯一地图，比分按本地 Team 1（NRG）在前。 [比赛记录](https://www.hltv.org/matches/2382354/complexity-vs-nrg-blasttv-austin-major-2025-stage-1) |
| `2933834` | `123196` | Mirage | 8 | 9–13 | Train 和 Dust2 已收录，剩下 Mirage。比分按 HEROIC 在前。 [比赛记录](https://app.hltv.org/matches/2382690/aurora-vs-heroic-faze-winner-iem-dallas-2025) |
| `2398118` | `122403` | Ancient | 24 | 11–13 | d1Ledez 10–18，ADR 60.7。比分按 9Pandas 在前。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/196535/9-pandas-vs-betboom) |
| `1541155` | `119517` | Inferno | 5 | 13–2 | BO1 唯一地图，比分与原汇总一致。 [比赛记录](https://www.hltv.org/matches/2375037/nom-vs-al-ittihad-perfect-world-shanghai-major-2024-middle-east-rmr-closed-qualifier) |
| `1526582` | `119200` | Ancient | 24 | 13–7 | BO1，kRaSnaL 16–7，地图和比分与原汇总一致。 [比赛记录](https://www.hltv.org/stats/players/matches/20282/krasnal?teamId=11811) |
| `1518000` | `119136` | Mirage | 8 | 13–11 | BO1，gehji 12–16、ADR 69.9 与外部记录吻合。地图采用 HLTV 的 13–11，原汇总为 13–10。 [比赛记录](https://www.hltv.org/matches/2374732/quazar-vs-roflan-squad-iem-rio-2024-europe-open-qualifier-1) |
| `1435171` | `118866` | Nuke | 2 | 8–13 | Forester 14–16、ADR 75.5，hampus 11–13、ADR 86.2，均对应 Nuke。 [比赛记录](https://www.hltv.org/matches/2374206/amkal-vs-bleed-betboom-dacha-belgrade-season-2-europe-closed-qualifier) |
| `1435173` | `118848` | Inferno | 5 | 13–9 | 1eeR 13–9，ADR 65.5。原汇总的 Dust2 未打。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/180084/g2-ares-vs-nemiga) |
| `1252299` | `118221` | Anubis | 23 | 13–7 | magixx 11–10，ADR 63.4。Vertigo 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/175757/spirit-vs-falcons) |
| `1240288` | `118158` | Anubis | 23 | 13–9 | nafany 14–17，ADR 84.7。Vertigo 和 Nuke 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/175512/betboom-vs-falcons) |
| `1102175` | `117667` | Inferno | 5 | 5–13 | VINI 7–13，ADR 50.6。比分按 Imperial 在前。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/173378/pain-vs-imperial) |
| `844176` | `116863` | Mirage | 8 | 4–13 | acoR 7–14，ADR 42.1。Overpass 和 Nuke 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/170118/gamerlegion-vs-heroic) |
| `841904` | `116857` | Overpass | 4 | 5–13 | Grim 11–16，ADR 69.8。Ancient 和 Anubis 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/170107/falcons-vs-complexity) |
| `841469` | `116851` | Overpass | 4 | 14–16 | acoR 17–23，ADR 64.0。Ancient 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/170100/mouz-vs-gamerlegion) |
| `839543` | `116836` | Ancient | 24 | 13–3 | magixx 12–8，ADR 83.7。Overpass 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/170043/complexity-vs-spirit) |
| `787383` | `116714` | Vertigo | 9 | 13–8 | device 9–14，ADR 51.4。Ancient 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/169483/falcons-vs-astralis) |
| `792767` | `116603` | Overpass | 4 | 7–13 | BO1 唯一地图。 [比赛记录](https://www.hltv.org/matches/2369336/might-vs-wildcard-iem-chengdu-2024-north-america-open-qualifier-2) |
| `780417` | `116581` | Ancient | 24 | 13–1 | BO1 唯一地图。 [比赛记录](https://www.hltv.org/matches/2368989/complexity-vs-fluffy-aimers-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |
| `747511` | `116540` | Inferno | 5 | 13–11 | Noktse 20–14，ADR 88.9。Anubis 已收录，原汇总的 Overpass 未打。 [比赛记录](https://www.hltv.org/matches/2368600/bestia-vs-m80-esl-challenger-atlanta-2023) |
| `640014` | `116055` | Overpass | 4 | 13–10 | Mercury 19–15，ADR 98.0。原汇总的 Nuke 属于另一张图。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/166199/lynn-vision-vs-tyloo) |
| `610310` | `115994` | Nuke | 2 | 3–13 | Grim 8–11，ADR 52.8。原汇总的 Inferno 属于另一张图。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/165688/complexity-vs-mouz) |

上述 25 条均已补齐。流程填入地图名、地图 ID 和双方回合比分，再生成地图胜负标签。系列赛原始比分和地图行已有的选手统计供追溯。

### 仅缺地图标识的 19 条记录

核查日期为 2026 年 11 月 12 日。按赛事、对阵和单图比分匹配。两条原比分同为 `0–1` 的 Case 对 ODDIK 记录，按 DRAFT5 的逐图选手统计匹配。下表的外部比分按 Kaggle 的 Team 1、Team 2 顺序排列。本轮只写入地图名和地图 ID。

| match_id | game_id | 地图 | 地图 ID | 外部比分 | 对照依据及来源 |
| --- | --- | --- | ---: | --- | --- |
| `7311740` | `155563` | Cache | 1 | 9–13 | Betclic 对 BBL，第 1 图。 [比赛记录](https://www.hltv.org/matches/2399664/betclic-vs-bbl-pgl-bucharest-2027-closed-qualifier) |
| `7311740` | `155568` | Nuke | 2 | 13–11 | Betclic 对 BBL，第 2 图。 [比赛记录](https://www.hltv.org/matches/2399664/betclic-vs-bbl-pgl-bucharest-2027-closed-qualifier) |
| `7306265` | `154964` | Anubis | 23 | 13–9 | Voca 对 antivalue，第 1 图。来源页面的队伍顺序相反。 [比赛记录](https://www.hltv.org/stats/matches/130441/antivalue-vs-voca) |
| `7306265` | `154965` | Ancient | 24 | 13–8 | Voca 对 antivalue，第 2 图。 [比赛记录](https://www.hltv.org/stats/matches/130441/antivalue-vs-voca) |
| `7306273` | `154966` | Ancient | 24 | 14–16 | Marsborne 对 Without a Roof，第 1 图。 [比赛记录](https://www.hltv.org/matches/2397752/without-a-roof-vs-marsborne-pgl-masters-bucharest-2026-north-america-closed-qualifier) |
| `7306273` | `154967` | Inferno | 5 | 11–13 | Marsborne 对 Without a Roof，第 2 图。 [比赛记录](https://www.hltv.org/matches/2397752/without-a-roof-vs-marsborne-pgl-masters-bucharest-2026-north-america-closed-qualifier) |
| `6279564` | `125304` | Dust2 | 6 | 13–10 | Alliance 对 Johnny Speeds，第 1 图。 [比赛记录](https://www.hltv.org/matches/2390106/alliance-vs-johnny-speeds-iem-atlanta-2026-closed-qualifier) |
| `6279564` | `125306` | Inferno | 5 | 13–4 | Alliance 对 Johnny Speeds，第 2 图。 [比赛记录](https://www.hltv.org/matches/2390106/alliance-vs-johnny-speeds-iem-atlanta-2026-closed-qualifier) |
| `2054268` | `121690` | Nuke | 2 | 13–4 | Eternal Fire 对 Imperial Valkyries，第 2 图。Mirage 已收录。 [比赛记录](https://www.hltv.org/stats/matches/mapstatsid/192668/imperial-valkyries-vs-eternal-fire?csVersion=CSGO) |
| `1816341` | `120727` | Nuke | 2 | 10–13 | paiN 对 Wildcard，BO1 唯一地图。 [比赛记录](https://www.hltv.org/matches/2376976/wildcard-vs-pain-perfect-world-shanghai-major-2024-americas-rmr) |
| `1463733` | `118897` | Inferno | 5 | 11–13 | Case 对 ODDIK，第 1 图。DRAFT5 逐图记录中 yepz 为 15 杀、16 死、ADR 74.3。Kaggle 比分为 0–1。 [比赛记录](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier) |
| `1463733` | `118898` | Ancient | 24 | 7–13 | Case 对 ODDIK，第 2 图。DRAFT5 逐图记录中 yepz 为 8 杀、13 死、ADR 49.7。Kaggle 比分为 0–1。 [比赛记录](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier) |
| `1240289` | `118172` | Dust2 | 6 | 13–4 | MOUZ 对 Virtus.pro，第 1 图。 [比赛记录](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1240289` | `118177` | Vertigo | 9 | 13–16 | MOUZ 对 Virtus.pro，第 2 图。 [比赛记录](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1240289` | `118179` | Mirage | 8 | 13–2 | MOUZ 对 Virtus.pro，第 3 图。 [比赛记录](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1123908` | `117875` | Overpass | 4 | 13–11 | Virtus.pro 对 fnatic，第 1 图。 [比赛记录](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1123908` | `117879` | Vertigo | 9 | 9–13 | Virtus.pro 对 fnatic，第 2 图。 [比赛记录](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1123908` | `117881` | Ancient | 24 | 11–13 | Virtus.pro 对 fnatic，第 3 图。 [比赛记录](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1135543` | `117823` | Nuke | 2 | 6–13 | Rooster 对 Bad News Kangaroos，第 3 图。Anubis 和 Vertigo 已收录。 [比赛记录](https://www.hltv.org/matches/2371656/bad-news-kangaroos-vs-rooster-esports-world-cup-2024-oceania-closed-qualifier) |

原始 44 条缺地图标识的现有记录均已确认，清洗后的地图表两列均无空值。Case 对 ODDIK 的两条比分已在后续验收中按上述外部比分修正，见下方验收记录。源文件缺整条地图记录属于另一个覆盖问题，例如 NAVI 对 FUT 的 Dust2 和 Betclic 对 BBL 的 Mirage。

## 显示名

原有 ID 的 17 个空白名字涉及 5 个 ID。全档位比赛表里这 5 个 ID 均无已填名字。按比赛阵容补了 13 个槽位。两条 ViTaL 映射只补显示名，源数据的两个 ID 仍各自保留。

| 源选手 ID | 槽位数 | 处理与依据 |
| --- | ---: | --- |
| `1318` | 4 | 补 ViTaL。两场比赛的另外四名 JiJieHao 队员均已知，公开阵容的第五名为 ViTaL。 [对 Twisted Minds](https://www.hltv.org/matches/2370116/twisted-minds-vs-jijiehao-pgl-cs2-major-copenhagen-2024-asia-rmr) · [对 Grayhound](https://www.hltv.org/matches/2370118/grayhound-vs-jijiehao-pgl-cs2-major-copenhagen-2024-asia-rmr) |
| `5312` | 6 | 补 ViTaL。与 2024 年 4 月两场对阵的 JiJieHao 阵容相符。 [对 VC](https://escorenews.com/en/csgo/esports-world-cup-2024/middle-east/jijiehao-vs-vc-uae-550086) · [对 Onyx Ravens](https://www.hltv.org/matches/2371651/onyx-ravens-vs-jijiehao-esports-world-cup-2024-mena-closed-qualifier) |
| `26751` | 3 | 补 d0jca。该 ID 也出现在全档位表的 Drama 对 magic 中，公开阵容里其余四人均能按名字对应，第五人为 d0jca。他也在 G2 Ares 的对应阵容里。 [Drama 对 magic](https://www.hltv.org/matches/2393060/magic-vs-drama-hlc-belgrade-pro-2026) · [G2 Ares 对 fnatic](https://www.hltv.org/matches/2374203/g2-ares-vs-fnatic-betboom-dacha-belgrade-season-2-europe-closed-qualifier) |
| `1334` | 1 | 保留空白。500 对 Space 的公开阵容和本地已关联的阵容存在差异，无法将这个 ID 唯一对应到公开队员。 [比赛阵容](https://www.hltv.org/matches/2368977/500-vs-space-pgl-cs2-major-copenhagen-2024-europe-rmr-open-qualifier-3) |
| `1872` | 3 | 保留空白。Insilio 对 Guild Eagles 的本地名单有多个缺名槽位，无法把这个 ID 唯一对应到个人。 [比赛记录](https://www.hltv.org/stats/teams/matches/12124/insilio?country=United%20Kingdom) |

## 地图比分与实际回合数

Case 对 ODDIK（`1463733`）的两条 `0–1` 依据逐图统计改为 Inferno `11–13`（`118897`）和 Ancient `7–13`（`118898`）。原始值留在 Kaggle CSV，胜负标签均为 0。 [DRAFT5 逐图比分](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier)

全表另有一条 `0–1`，HEROIC 对 NiP 的 Ancient（`119736`）实际打成 `13–10`，之后裁定 NiP 获胜。保留官方胜负与判罚比分，设置 `map_result_adjudicated=True`，并用实际打过的 23 回合作为 `map_round_count`。其余地图的该计数等于两队回合比分之和。按回合加权的选手统计使用 `map_round_count`。 [HLTV 判罚说明](https://www.hltv.org/matches/2375353/heroic-vs-ninjas-in-pyjamas-esl-pro-league-season-20)

## 选手覆盖字段

按 `players.csv` 的选手 ID 补了 265 个显示名，Team 1 为 129 个，Team 2 为 136 个。随后按公开阵容补录的 13 个显示名详见上节。

| 字段 | 每张地图的计数规则 | 计数为 5 的地图数 |
| --- | --- | ---: |
| `team1_known_player_id_count` | Team 1 的五个槽位中，ID 非空的槽位数。 | 7,546 |
| `team2_known_player_id_count` | Team 2 的五个槽位中，ID 非空的槽位数。 | 7,411 |
| `team1_player_performance_count` | Team 1 的五个槽位中，至少有一项可解析的数值表现的槽位数。 | 7,451 |
| `team2_player_performance_count` | Team 2 的五个槽位中，至少有一项可解析的数值表现的槽位数。 | 7,310 |

表现计数检查击杀、死亡、助攻、ADR、KAST 和击杀差六项，实际的 `0` 计为已观测。四个字段均为 0 到 5，放在选手明细列之前。表现计数反映本场的赛后数据覆盖，供数据质量检查和历史特征构造使用。

## 验收结果

| 检查项 | 结果 |
| --- | --- |
| 地图主键 | 7,796 个 `game_id` 全部非空且唯一。 |
| 地图、比分、标签、回合数 | 全部齐全。标签 4,262 个 1、3,534 个 0，含一条裁定结果。 |
| 原 BO1 多地图冲突 | 地图表和系列赛表均为 0。 |
| 带地图明细的赛制与结果冲突 | 修正 9 场系列赛涉及的 10 条地图记录后，地图表的 `bestof_result_conflict=True` 为 0。见 [Series 复核记录](../series/series_report_zh-CN.md#比分与赛制冲突复核)。 |
| 选手缺失 | 显示名剩 1,693 个空白，其中 4 个有 ID。另有 1,689 个槽位缺 ID，1,971 个槽位缺全部表现。各项覆盖数仍按地图保留，计算选手历史时只纳入有 ID 且指标有效的记录。 |
| 统一队伍编号 | `team1_canonical_id` 和 `team2_canonical_id` 可用于跨场追踪队伍。编号与所属系列赛逐侧一致，映射规则见 [Series 报告](../series/series_report_zh-CN.md#统一队伍编号)。 |
| 文件及复现 | 地图表 7,796 × 107。通过预处理入口可重新生成地图表、系列赛表和队伍对照表。 |

原始逐列统计见 [审计 TXT](../utils/audit_raw_data_zh-CN.txt)。清洗输出见 [tier1_games_cleaned.csv](../output/tier1_games_cleaned.csv)。
