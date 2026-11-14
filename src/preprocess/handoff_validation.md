# Tier 1 Handoff Validation

[简体中文](handoff_validation_zh-CN.md)

The local cleaning snapshot is `d7c9ed7`. William's files come from `11.13 William/` in remote commit `4e02025`. Run the following from the repository root. The validation script reads the handoff files directly from Git.

```bash
uv run --no-sync python src/preprocess/run_pipeline.py
uv run --no-sync python -X utf8 src/preprocess/utils/validate_handoff.py
```

## Core data

- The maps table contains 7,796 rows with nonblank, unique `game_id` values. Map identifiers, scores, counts of rounds, and `team1_map_win` are complete. Labels agree with the cleaned scores. The adjudicated map uses the official result for its label and records the actual number of rounds separately.
- The series table contains 5,163 rows with nonblank, unique `match_id` values. Every map joins to one series and agrees on both sides' source IDs, names, and canonical IDs. The two canonical team IDs differ within each match.
- The maps table contains zero format conflicts. Player fields are missing on 682 maps. The series review queue contains 125 matches with no corresponding map rows, including 49 format/result conflicts and 76 missing formats.
- The SHA-256 checksums for the two cleaned tables, team crosswalk, and review queue matched before and after rerunning the pipeline.

## Matching William's subset to the cleaned tables

| Item | Validation result |
| --- | --- |
| Matches | Of 5,272 rows, all 3,569 map rows matched one to one on `game_id` and all 1,703 summary rows matched on `match_id`. The maps cover 1,652 series. The other 51 summaries have no map row in the subset. |
| Map fields | `match_id`, timestamp, both source team IDs, and all player ID slots agree. Map scores differ on 6 maps, map names on 7, `bestOf` on 8, and the series winner flag on 2. The script lists the corresponding map IDs. William's `team1_win` differs from the local map label on 203 maps. Use local `team1_map_win` for map training labels. |
| Team names | On 62 maps dated January 24 to March 29, 2025, a side named `Eternal Fire` locally appears as `Aurora Gaming` in William's subset. Match by `game_id` and side to use William's name for the metadata join. Combining the two teams' histories requires separate confirmation. |
| Player roles | The 606 rows cover 436 player IDs, and 127 IDs occur more than once. Joining on player ID alone duplicates records. Matching by player ID, William's team name, and a date within the row's range uniquely matched all 35,690 player slots. The local names leave 310 unmatched slots. Successful joins establish coverage. The role's applicability to each match and its availability before play still need confirmation. |
| Lineups and communication language | The 300 rows include 75 team summaries and 225 lineups. Using local team names and exact sets of five player IDs matched 7,076 of the subset's 7,138 map sides. The remaining 62 correspond to the naming difference. Match the communication language to the specific lineup. |
| Tournament weights | All 47 tournament names are unique and have weights. Exact name matching covers all 3,569 subset maps and 3,584 of the 7,796 maps in the full cleaned table. |

The team still needs to agree on the modeling sample, chronological split manifest, and which supplementary fields are available before prediction. Recompute aggregate `matches_played` from games before the prediction time when using it as a feature.
