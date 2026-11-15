# Phase 2 Alignment Audit

[简体中文](alignment_report_zh-CN.md)

William's selection contains 3,569 map rows and 1,703 series summaries. All selected maps matched one to one to the phase 1 output by `game_id`, with agreement on `match_id`. They cover 1,652 distinct series. The other 51 summaries have no map in the selection, so they fall outside the map-defined scope of this export. The 1,652 retained summaries carry full-series results.

| Check | Result |
| --- | --- |
| Selected map retention | 3,569 / 3,569 (100%) |
| Share of the phase 1 maps | 3,569 / 7,796 (45.78%) |
| Map labels | 1,951 Team 1 wins and 1,618 Team 2 wins |
| Maps with complete player fields | 3,554 / 3,569 (99.58%) |
| Series with fewer selected maps than `games_played` | 197 / 1,652 |
| Missing formats or recorded format/result conflicts | 0 in both outputs |
| BetBoom display name | Both exports use `BetBoom Team` for the two source spellings. The team covers 125 maps and 62 series under one canonical team ID. |
| Traceability | Every map references one exported series. Use `game_id` or `match_id` to look up the phase 1 records and their original display names. |

William's file defines sample membership. Scores, formats, labels, team names, and IDs in the exports come from the cleaned tables. Use the series summaries for full-series scores. The selected map rows can represent only part of a series. For map prediction, use `team1_map_win` and group maps by `match_id` when creating time splits.
