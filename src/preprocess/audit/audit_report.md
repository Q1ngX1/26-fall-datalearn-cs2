# CS2 Raw Data Audit

[简体中文](audit_report_zh-CN.md)

The audit counts describe the raw input. The current cleaning decisions and validation results are recorded in the [Games report](../games/games_report.md) and [Series report](../series/series_report.md).

## Audit scope

**Audit date** November 12, 2026  
**Scope** Seven source CSVs in `data/raw/`, with detailed cleaning rules for Tier 1 single-map records.

The project aims to predict Team 1's probability of winning an individual map using information available before play. This audit documents the source fields, observed missing values, and proposed cleaning rules. The counts describe the raw files before any cleaning. [Kaggle source dataset](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches/data)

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

The four game files share the same schema. The all-tiers file contains exactly the rows in the three tier-specific files combined, including row multiplicity. Read the all-tiers file once to use the full dataset. Use `is_total=False` for individual maps and `is_total=True` for series summaries. Map labels and map-level historical statistics come from the individual map rows. Series summaries can supply verified series metadata. The source records scores and player statistics at the map level and provides no round-level or event-level records. Summing the two final map scores gives total rounds when both scores are valid.

## Field dictionary

Each game table has 18 match and map fields plus eight fields for each of ten player slots. In the player field names, `t` is the team number (1 or 2) and `i` is the player slot (1 through 5).

| Group | Fields | Meaning |
| --- | --- | --- |
| Record keys | `match_id`, `game_id`, `is_total` | Series ID, map record ID, and series summary flag. |
| Tournament and time | `tournament`, `datetime` | Tournament name and source timestamp. |
| Teams | `team1_id`, `team1`, `team2_id`, `team2` | Team IDs and display names. Use IDs to link team histories. |
| Series format and result | `bestOf`, `games_played`, `score1_match`, `score2_match` | Scheduled best-of format, actual number of maps played, and final series scores for both teams. |
| Map and result | `map_id`, `map_name`, `score1_game`, `score2_game`, `team1_win` | Map identity, final map scores for both teams, and source Team 1 win flag. |
| Player identity | `team{t}_player{i}_id`, `team{t}_player{i}` | Player ID and display name. Use the ID to link a player's history across maps. |
| Player performance | `team{t}_player{i}` with suffixes `_kills`, `_deaths`, `_assists`, `_adr`, `_kast`, `_kddiff` | Kills, deaths, assists, average damage per round, KAST on a 0–100 scale, and kill differential. |

| Lookup table | Fields | Observed gaps and handling |
| --- | --- | --- |
| `players.csv` | `player_id`, `player_name` | 226 names are blank. Keep the ID and use a verified name associated with that ID where available. Otherwise, leave the name blank or display the ID. |
| `teams.csv` | `team_id`, `team_name` | Names are blank for IDs `234049` and `234050`. Use a verified name for the same ID where available. Otherwise, display the ID. |
| `tournaments.csv` | `tournament` | All 402 names are present and unique. The table supplies tournament names only. |

Player and team lookup IDs are present and unique. Every populated Tier 1 map-level player ID, team ID, and tournament name matched its lookup table.

## Missing values and proposed handling

The audit checked the raw strings for blanks and common null markers such as `NA`, `N/A`, `NaN`, and `NULL`. All observed missing values were blank. Convert blanks to `pd.NA`, then parse each field according to its type and flag populated values that fail parsing. Preserve recorded zeros. The ten Tier 1 map-level assist columns contain **1,316 observed zeros**.

Of the **141,975 blank cells** in the Tier 1 file, **126,344** are on series summary rows and **15,631** are on map rows. Many blanks on summary rows occur in map-specific fields. **720 of 7,796 Tier 1 map rows** have at least one blank field. Counts below can overlap.

| Field | Tier 1 map-level finding | Proposed handling |
| --- | --- | --- |
| `bestOf` | 7 maps | Normalize values such as `3` and `3.0` to nullable integers. Fill from a verified, consistent format within the same `match_id` where available. Keep unresolved values missing. `games_played` describes the realized series length and cannot establish the scheduled format on its own. |
| `score1_game`, `score2_game` | Both scores are blank on the same 25 maps. | Keep these records for review. Exclude unresolved scores from supervised labels, round counts, and win-rate denominators. |
| `map_id`, `map_name` | Both are blank on 44 maps, including all 25 maps with missing scores. | Exclude unresolved maps from analyses requiring a known map. The other 19 rows have scores and can contribute to overall team win-rate history. If a future row has one map field populated, use a verified one-to-one mapping to recover the other. |
| Player ID | 1,689 missing cells across 515 maps. | Flag the affected slot. Recover an ID only when independent records uniquely establish the player's identity. Skip unresolved slots when building individual histories or identifying a complete lineup. |
| Player display name | 1,971 missing cells across 682 maps. | Use a verified name for the known ID when available. Keep unresolved names missing. Player-level joins use IDs. |
| Kills and deaths | 1,971 missing cells per field across the same 682 maps. | Keep missing source values. Calculate historical K/D as total kills divided by total deaths over records where both are present. Leave the ratio missing when there are no eligible maps or the denominator is zero. |
| Assists | 1,971 missing cells across 682 maps. | Calculate historical assists per round from maps with both assists and valid round counts. Sum the numerator and denominator over the same maps. |
| ADR and KAST | 1,971 missing cells per field across the same 682 maps. | For each metric, use a round-weighted average over maps where the metric and round count are present. Track the contributing maps and rounds. |
| Kill differential | 1,971 missing cells across 682 maps. | Recompute as kills minus deaths when both are present. The observed blanks coincide with missing kills and deaths, so they remain missing in this snapshot. |

Within each affected slot, the player display name and all six performance fields are missing together. **282 slots** still have a player ID despite missing performance. Keep those IDs for lineup coverage and preserve the usable records for other players on the same map. Tier 2 and Tier 3 have higher rates of maps with at least one blank field, at **1,529 of 4,277** and **170 of 496**, respectively. [Full per-column counts](../utils/audit_raw_data.txt)

All Tier 1 map rows have populated `match_id`, `game_id`, `datetime`, `tournament`, both team IDs and names, `score1_match`, `score2_match`, `is_total`, `team1_win`, and `games_played`. The map-level `game_id` is unique.

| Field missing on at least one slot or column | Tier 2 maps | Tier 3 maps |
| --- | ---: | ---: |
| `bestOf` | 14 | 0 |
| Map scores | 9 | 1 |
| Map identity | 40 | 6 |
| Player ID | 931 | 105 |
| Player name or performance | 1,496 | 166 |

Series summary rows can also have gaps in `game_id`, map fields, lineups, player statistics, series format, and series results. A few Tier 2 summary rows have missing team names. Use a clear, consistent `bestOf` from the same `match_id` when checking the series format. Map-level fields are filled only from verified map-level evidence.

## Label and time checks

- **Derive the label from map scores.** The source `team1_win` disagrees with the score-derived map result on **296** Tier 1 rows. Preserve that source field for traceability. For valid, unequal map scores, set `team1_map_win` to `1` when `score1_game > score2_game` and `0` otherwise.
- **Measure coverage before filtering on player completeness.** Tier 1 has **7,752** map records with usable keys, timestamps, map identifiers, and scores. Of these, **7,082** have all ten player IDs and all five core performance fields (`kills`, `deaths`, `assists`, `adr`, `kast`) populated. A map with an incomplete player record can still supply a valid label or usable history for other players.
- **Respect series and prediction boundaries.** Tier 1 map timestamps are all parseable and have no explicit time zone. **2,868 series** contain multiple maps with the same `datetime`. Keep each `match_id` in a single chronological split and build features from earlier, completed series. Use the current map's identity only when it is known at prediction time. Final scores and current-map player statistics are available after play and belong in labels or historical features for later observations.
- **Handle insufficient history during feature construction.** Record the number of contributing maps and players for each historical feature. If imputation is needed, fit it on the training portion of each chronological split and apply the fitted values to the corresponding validation or test portion.

## Reproduce the audit

Run the [audit script](../utils/audit_raw_data.py) from the repository root to regenerate the [full text output](../utils/audit_raw_data.txt). Use `--raw-dir` to point the script to a different source directory.

```bash
uv run --no-sync python -X utf8 src/preprocess/utils/audit_raw_data.py > src/preprocess/utils/audit_raw_data.txt
```
