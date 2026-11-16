# Ellie：赛事阶段资料

这两张 CSV 基于团队确认的 `src/align_match/output/` 最新 aligned（对齐后）数据。覆盖 **47 个赛事、1,652 场 series（系列赛）、3,569 张已记录的 maps（地图）**。原 series 表和 games 表均未修改。

## 两张表怎么读

1. `event_stage_metadata.csv`：每个 event/stage（赛事阶段）一行，共 98 行。记录阶段日期、LAN/Online（线下／线上）、地点、七图 map pool（地图池）、patch（版本）及 source（来源）。
2. `match_stage_mapping.csv`：每场 series 一行，共 1,652 行。`match_id` 对应原 series 表；`stage_id` 对应第一张表。`tournament` 和 `datetime_source` 从原表复制，便于人工核对。`datetime_source` 沿用底表格式；底表未注明 timezone（时区），因此这里不擅自命名为 UTC。

连接方法：先用 `match_id` 将第二张表接到原 series 表，再用 `stage_id` 将第一张表接上。例如同一赛事的多场小组赛只需在第一张表保留一行阶段资料，不必重复填写。

## 证据与限制

- `stage_date_evidence=source_checked`：已对照赛事页面或主办方赛程核对阶段日期。`date_gap_inferred`：根据底表日期分布和赛事格式推断阶段边界，**建议在 EDA（探索性数据分析）前逐项复核**。目前分别为 36 和 62 行阶段资料。
- `map_pool_evidence=seven_maps_observed_in_aligned_games`：原 games 表在该赛事中恰好记录了七张不同地图。这能证明七张图都被使用，但仍需要外部规则来源才能严格证明“可选择地图池只有这七张”。`source_completed_from_selected_subset`：William 选取的比赛只用到五或六张图，缺失地图由赛事页面补齐。`organizer_verified`：对照 BLAST 页面。
- `patch_version=unknown`：目前没有逐场核实游戏客户端的 build/version（构建号／版本号）。不能用赛事日期或地图池代替 patch。
- `venue_name=unknown` 表示只确认了城市或赛事所在地，尚未确认具体场馆。FISSURE Playground 1/2 的 group stage（小组赛）线上或线下资料不一致，`venue_type=unknown`；ESL Pro League Season 23 的前两阶段为 Online（线上），淘汰赛为 LAN（线下）。
- Esports World Cup 2025 整体为 Playoffs（淘汰赛）；不同轮次在同一天交错，因此只保留一个阶段，避免按日期错误分轮。
- 当前表是 **series-level（系列赛级）** 的 lookup（查找表）。Veto（地图禁选）、map start/end time（单图开始／结束时间）属于 match/map-level（比赛／地图级）信息，不能安全地填在所有比赛共用的 stage 行里；这些字段仍需另找逐场来源。

## 校验

运行 `python3 Ellie/build_metadata.py` 可重新生成这两张 CSV。脚本检查：47 个赛事名与底表完全一致、每个 `match_id` 唯一、每场比赛恰好落入一个阶段日期窗、每个 `stage_id` 在第一张表存在、每张已记录地图均属于该赛事列出的七图集合。此检查不能证明外部网页内容完全准确；尤其 `date_gap_inferred` 行仍需人工核查。
