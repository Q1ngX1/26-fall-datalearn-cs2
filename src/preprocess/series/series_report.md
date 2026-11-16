# Tier 1 Series Report

[简体中文](series_report_zh-CN.md)

This report covers Kaggle v10 series summaries, map coverage, shared format corrections, and validation. See the [Games report](../games/games_report.md) for map fields, score repairs, and player coverage. See the [preprocessing README](../README.md) for reproduction commands.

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

## Series fields and map coverage

`match_id` identifies a series. In the source, `is_total=True` marks the summary row. Series fields include `datetime`, `tournament`, both team IDs and names, `bestOf`, `games_played`, `score1_match`, `score2_match`, and the original `team1_win`. Series scores count maps won by each team. `games_played` records the number of maps played. Verify the summary row's `game_id`, map name, map score, and player stats against the source before using them for map analysis.

| Check | Tier 1 result |
| --- | ---: |
| Summary rows | 5,166 |
| Distinct `match_id` values | 5,164 |
| Series summaries with no map detail | 1,424 |
| Series with some map rows but fewer than `games_played` | 466 |
| Missing series result | 1 |
| Summary rows missing `map_name` | 3,466 |
| Summary rows missing each of `score1_game` and `score2_game` | 3,462 |

These counts describe the raw data. The raw and cleaned outputs are ordered newest first. Sort by `datetime` ascending for historical windows, group splits by `match_id`, and prevent records sharing a timestamp from supplying results to one another.

## Series deduplication

| `match_id` | Match | Kept summary `game_id` | Removed summary `game_id` | Evidence |
| --- | --- | --- | --- | --- |
| `7287899` | K27 vs. WW Team | `-153225` | `-153223` | K27 won Mirage 13–6 and Dust2 13–7, supporting the retained 2–0 result and `team1_win=1`. The removed row showed `team1_win=0` and Overpass 0–0. |
| `7298940` | Lavked vs. 100 Thieves | `-153267` | `-153266` | Both summaries show 1–2, consistent with three map rows. The retained tournament name agrees with those map rows. |

After deduplication, 1,424 of 5,164 summary rows (27.6%) lack a `game_id`. [clean_series.py](clean_series.py) drops this column from the export. Look up source summary identifiers using `match_id` in the raw CSV.

The summary for USA vs. Canada (`match_id=10095505`) lacks both final scores and has no corresponding maps. The pipeline removes this row after deduplication. The raw record remains available by `match_id`.

The series export also drops `score1_game`, `score2_game`, `map_id`, and `map_name`. The source summary may carry an unplayed map. For example, `match_id=7302876` records Nuke 0–0 on the summary after Falcons won the series 3–0. [HLTV match page](https://www.hltv.org/matches/2395002/furia-vs-falcons-iem-cologne-major-2026)

All 5,163 cleaned series have distinct, nonblank `match_id` values and complete series scores. All 7,796 map rows match when joined many to one on `match_id`. Use `games` for map identifiers, names, and scores. Use `score1_match` and `score2_match` for the series score.

`bestof.py` normalizes decimal representations to integers and fills from a consistent format recorded for the same `match_id`. When both tables lack a valid format, it checks team and series score agreement, distinct populated map IDs, a map row count equal to `games_played`, and map wins equal to the final series score. For qualifying multi-map series, two wins imply BO3 and three imply BO5 under the standard first-to-win rule. Single-map rows and cases with missing or conflicting evidence retain blanks. For pre-match modeling, use formats known before play because these inferences use final results.

## Verified formats from external records

On November 12, 2026, the following formats were verified. `utils/bestof.py` fills the missing values in both tables using the recorded `match_id` and format.

| `match_id` | Match | Filled `bestOf` | Evidence |
| --- | --- | ---: | --- |
| `1518000` | QUAZAR vs. ROFLAN SQUAD | `1` | HLTV lists BO1. Its Mirage result is 13–11, compared with 13–10 on the Kaggle summary. [HLTV match page](https://www.hltv.org/matches/2374732/quazar-vs-roflan-squad-iem-rio-2024-europe-open-qualifier-1) |
| `1518003` | B8 vs. BLEED | `1` | HLTV lists BO1 and Nuke 13–8, consistent with the original map record. [HLTV match page](https://www.hltv.org/matches/2374727/b8-vs-bleed-iem-rio-2024-europe-open-qualifier-1) · [HLTV BO1 results](https://www.hltv.org/results?bestOfX=BestOf1&player=13670) |

## Format corrections

The following 20 matches were recorded as BO1. Match records confirmed BO3, yielding corrections to 24 map rows and 20 summaries.

| match_id | Match | Format evidence |
| --- | --- | --- |
| `10080161` | EYEBALLERS – Hesta | [BO3 match record](https://www.hltv.org/stats/matches/mapstatsid/195864/hesta-vs-eyeballers) |
| `1820216` | Legacy – RED Canids | [BO3 match record](https://www.hltv.org/matches/2376995/legacy-vs-red-canids-perfect-world-shanghai-major-2024-americas-rmr) |
| `1263575` | OG – ATOX | [BO3 match record](https://www.hltv.org/matches/2372467/og-vs-atox-mesa-nomadic-masters-spring-2024) |
| `1263578` | Aurora – Lynn Vision | [BO3 match record](https://www.hltv.org/matches/2372464/aurora-vs-lynn-vision-mesa-nomadic-masters-spring-2024) |
| `934500` | legacy – mibr | [BO3 match record](https://www.hltv.org/matches/2370204/legacy-vs-mibr-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934501` | red-canids – oddik | [BO3 match record](https://www.hltv.org/matches/2370202/red-canids-vs-oddik-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934502` | furia – complexity | [BO3 match record](https://www.hltv.org/matches/2370203/furia-vs-complexity-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934503` | pain – imperial | [BO3 match record](https://www.hltv.org/matches/2370201/pain-vs-imperial-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934504` | m80 – wildcard | [BO3 match record](https://www.hltv.org/matches/2370200/m80-vs-wildcard-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `934505` | boss – liquid | [BO3 match record](https://www.hltv.org/matches/2370199/boss-vs-liquid-pgl-cs2-major-copenhagen-2024-americas-rmr) |
| `10066736` | pain – case | [BO3 match record](https://www.hltv.org/matches/2369310/pain-vs-case-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066737` | red-canids – flamengo | [BO3 match record](https://www.hltv.org/matches/2369311/red-canids-vs-flamengo-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066738` | bestia – w7m | [BO3 match record](https://www.hltv.org/matches/2369308/bestia-vs-w7m-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `799131` | flamengo – galorys | [BO3 match record](https://www.hltv.org/matches/2369302/flamengo-vs-galorys-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `799132` | case – adalyamigos | [BO3 match record](https://www.hltv.org/matches/2369301/case-vs-adalyamigos-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066673` | legacy – red-canids | [BO3 match record](https://www.hltv.org/matches/2369300/legacy-vs-red-canids-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066672` | mibr – bestia | [BO3 match record](https://www.hltv.org/matches/2369299/mibr-vs-bestia-pgl-cs2-major-copenhagen-2024-sa-rmr-closed-qualifier) |
| `10066128` | FLUFFY AIMERS – LOS | [BO3 match record](https://draft5.gg/partida/26930-FLUFFY-AIMERS-vs-LOS-PGL-CS2-Major-Copenhagen-2024%3A-North-American-RMR-Closed-Qualifier) |
| `10066122` | M80 – Wildcard | [BO3 match record](https://www.hltv.org/matches/2369009/m80-vs-wildcard-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |
| `10066123` | Party Astronauts – Complexity | [BO3 match record](https://www.hltv.org/matches/2369010/party-astronauts-vs-complexity-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |

`bestof_result_conflict` flags inconsistencies among format, series score, and the recorded number of maps played. It is blank when a required value is missing. The nine conflicts with map details were corrected. The maps table has zero conflicts. The series table retains 49 conflicts and 76 missing formats.

| Cleaned output | Rows | BO1 | BO3 | BO5 | Missing `bestOf` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maps | 7,796 | 593 | 6,964 | 239 | 0 |
| Series | 5,163 | 1,119 | 3,900 | 68 | 76 |

The [cleaned series table](../output/tier1_series_cleaned.csv) has **5,163 rows × 95 columns**. The [raw audit](../utils/audit_raw_data.txt) has per-field counts.

## Review of result and format conflicts

The original NRG vs. Voca summary (`7298927`) showed 1–1. NRG won Mirage 13–4 and Inferno 13–3. PGL confirms a 2–0 BO3 win for NRG. Both tables now record 2–0 and `team1_win=1`. [PGL bracket](https://www.pglesports.com/cs2/pgl-bucharest-2026/) · [Map results](https://www.hltv.org/matches/2393006/nrg-vs-voca-pgl-bucharest-2026)

These eight single-map matches took place in Stage 2 of the Budapest Major on November 29, 2025. The map scores agree with the source. Both tables now record `bestOf=1` and the verified series winner. Scores use the local team's ordering. [Stage 2 results](https://www.hltv.org/results?event=8505)

| `match_id` | Match | Map score |
| --- | --- | --- |
| 5711839 | Liquid vs. PARIVISION | Dust2 3–13 |
| 5711840 | B8 vs. fnatic | Ancient 13–11 |
| 5711841 | MIBR vs. Passion UA | Mirage 10–13 |
| 5711842 | Aurora vs. FaZe | Dust2 10–13 |
| 5711843 | Astralis vs. M80 | Ancient 11–13 |
| 5711844 | NAVI vs. Imperial | Mirage 13–10 |
| 5711845 | 3DMAX vs. FlyQuest | Inferno 13–7 |
| 5711846 | TYLOO vs. Ninjas in Pyjamas | Nuke 8–13 |

[series_results.py](../utils/series_results.py) applies the corrections. Each run exports a [review queue](../output/tier1_series_review_queue.tsv) containing 49 format/result conflicts and 76 missing formats. All 125 have no map rows and remain in the series table. Include only series with a known, conflict-free format in BO3 proportion estimates.

## Canonical team IDs

Each source team ID appears in only one series. After deduplication, [team_ids.py](../utils/team_ids.py) builds the [team crosswalk](../output/tier1_team_id_crosswalk.tsv) from the two sides of each series and uses the source IDs to attach the canonical IDs to every map. Both tables retain source IDs and names and add `team1_canonical_id` and `team2_canonical_id`.

- Team names use Unicode NFKC normalization, case folding, and collapsed whitespace. The same name key produces the same canonical ID on repeated runs.
- `BetBoom Team` and `BETBOOM TEAM` share one ID. Source ID `289157` appears with both spellings in the all-tiers file under `match_id=7298778`. The crosswalk marks this reviewed case as `verified_case_alias` and the other mappings as `normalized_name`.
- Different names for main teams, academy teams, and other teams retain separate IDs, including MOUZ and MOUZ NXT, and Natus Vincere Junior and FUT Esports. Roster moves, renames, multilingual aliases, and ambiguous identical names need individual review. The 579 IDs are the current name-based count.
- The crosswalk contains 10,326 source IDs, each identifying one series side. The canonical IDs are present and agree by side in both tables. Opponents in the same match have distinct IDs.
