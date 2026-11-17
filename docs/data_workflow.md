# Data workflow and research readiness

The research release joins committed competition-cleaning outputs with the existing frozen feature release. Its source snapshot is `4194a27b74a53309275aee6dd0ca6b5251b037c5`. New research code does not replace raw handoffs or rewrite the historical feature pipeline.

## Canonical sources

| Purpose | Table |
| --- | --- |
| Full cleaned Tier 1 maps | `src/preprocess/output/tier1_games_cleaned.csv` |
| Full cleaned series, including summary-only cases | `src/preprocess/output/tier1_series_cleaned.csv` |
| Selected map population | `src/align_match/output/tier1_games_aligned.csv` |
| Selected map-observed series | `src/align_match/output/tier1_series_aligned.csv` |
| Pre-series features and canonical labels | `data/prepared/feature_snapshots.csv` |
| Player-map statistics and period annotations | `data/prepared/eda_player_map.csv.gz` |
| Selected legacy series membership | `data/prepared/eda_series.csv` |
| Event/stage evidence | `Ellie/event_stage_metadata.csv`, `Ellie/match_stage_mapping.csv` |

`Final csv/` remains a preserved earlier import. The research loader uses the newly aligned competition tables and verifies that their map keys, names, scores and labels match the frozen prediction release. If new target maps or repaired scores arrive, the loader fails instead of silently mixing releases; rebuild and validate features before analysis.

## Checks performed

- Independent reconstruction from the original v10 CSVs reproduced both cleaned tables, the team crosswalk and review queue byte for byte. The raw Tier 1 SHA-256 is `56e51c3da85fcbdec5e8b6b766e4184a0ca55f3e74715d7f116c995c66a54142`.
- Existing preprocessing tests and the independent validator pass, including the saved 288 train-only transformation states.
- Research joins require one stage mapping per map-observed series, one player identity per map and ten identity slots per map. Missing performance remains metric-specific missingness.
- Score patterns are classified under completed MR12 regulation and three-round overtime halves. Nonstandard/adjudicated cases cannot be silently treated as ordinary maps.
- Input hashes, scope counts and E1–E9 readiness are saved in `reports/data_readiness/readiness.json`.
- Git attributes preserve exact dataset/config bytes when Windows uses `core.autocrlf=true`; code retains LF endings. The research validator exercises the checkout filter against all nine research input hashes. This checks line-ending compatibility, not execution on a Windows machine.

The historical validation file under `reports/rain_data_v2/` records the earlier preparation run, which did not fit models. The newer `reports/part2_model/` records subsequent model development. These are different operations, not conflicting claims about one run.

## Analysis-specific role correction

The legacy `role_primary_5` column uses IGL, AWPer, Lurker, Support and Entry Fragger, with generic Rifleman left unknown. This differs from the plan's five duty profiles. The research layer derives:

| Source annotation | `role_primary_plan` | `weapon_role` |
| --- | --- | --- |
| IGL | IGL | unknown |
| Rifleman + Entry Fragger | Entry | rifle |
| Rifleman + Support | Support | rifle |
| Rifleman + Lurker | Lurker | rifle |
| Rifleman without a specific duty | Rifler | rifle |
| AWPer | unknown | AWP |
| Unmatched/ambiguous annotation | unknown | unknown |

Original annotations and the legacy column remain available. Derived Rifler is the plan's generic rifle profile, not proof of duties on each map. AWPer supplies weapon evidence rather than an invented duty. All roles remain retrospective team-period scouting estimates and stay outside prediction inputs.

## Question-by-question readiness

- **E1:** Recorded BO3 length, with format/status and missing-map limitations.
- **E2:** Map-margin descriptions and an event-adjusted common-support comparison. Small per-pool event counts and patch uncertainty limit broader formal claims.
- **E3:** Overtime rates, blocks and rounds. Elapsed minutes require timestamps.
- **E4:** Played-map occurrence and complete-series exposure. Active picks require vetoes.
- **E5:** Conditional comparisons of period-label groups with player/event covariance. Verified per-map role effects remain unestablished.
- **E6:** Fixed-window profiles with count gates and conditional pointwise intervals. Participation is assumed full-map; selected peak windows are descriptive.
- **E7:** A limited same-player/same-event playoff contrast. Swiss formats, knockout rounds and fully adjusted confirmatory inference need more evidence.
- **E8:** Label richness/entropy can be computed, but only one recent fixed-20 player has multiple duty labels. It cannot establish the intended actual-flexibility relationship.
- **E9:** Traceable same-map role-group and player-pair differences, rather than direct duel statistics or stable skill rankings.

## Population and time boundaries

The approved target remains wanted. It uses retrospective full-period appearance information and selected events. The same-period and same-event audit is more informative than comparing older history with a later target, but does not eliminate selection bias.

Part I and model development use data before `2026-07-01`. Final reserved outcomes through the November source snapshot are not evaluated. Timestamps retain the existing UTC parsing convention; raw timezone and real publication times remain unverified.

Part II freezes information at series start and uses a 24-hour proxy delay. It assumes the recorded map and lineup are known for prediction. Player histories follow identities across team changes; roster continuity and workload remain separate variables. Current-map outcomes, retrospective roles and country-based language proxies are excluded.

## Running and reviewing results

Install `requirements-analysis.txt` in Python 3.12. The notebooks and generic entry points in the README are the public interface. Shared modules contain reusable calculations; formulas and interpretation remain in the notebooks.

The standard model profile uses all eligible maps in each time prefix and all seven families. The extended profile expands the fixed candidate grid. The optional seven-window study rebuilds features under `data/processed/window_study/` with `--no-publish` and must be run before claiming an optimized player-history interval.

Joblib models are local generated files and require matching code/environment. Configurations, preprocessing provenance and predictions are saved for review. The candidate configuration is explicitly not yet frozen; final testing follows review.

Executed notebooks, figures and the compact result/trace tables are committed. Code-hidden HTML exports and the full same-role group-difference table are generated locally when the notebook runs, avoiding duplicate large reading exports in the repository.

For detailed feature formulas and the historical preparation audit, see [the preserved preparation handoff](Rain_data_handoff.md). Legacy implementation filenames remain stable for checksum and reproduction compatibility; the homepage uses this research workflow.
