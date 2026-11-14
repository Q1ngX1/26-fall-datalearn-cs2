# Tier 1 Games Report

[简体中文](games_report_zh-CN.md)

This report covers the Kaggle v10 map audit, repair evidence, and validation. See the [Series report](../series/series_report.md) for series summaries and shared format corrections, and the [preprocessing README](../README.md) for reproduction commands.

## Field dictionary

The source has 98 columns. Eighteen describe the match and eight describe each of the ten player slots.

| Group | Fields | Meaning and use |
| --- | --- | --- |
| Record identifiers | `match_id`, `game_id`, `is_total` | Series ID, individual map ID, and summary flag. Group series by `match_id` and use `game_id` for map joins and deduplication. |
| Event and time | `tournament`, `datetime` | Event name and source timestamp. Use time to build historical windows. |
| Teams | `team1_id`, `team1`, `team2_id`, `team2` | Source team IDs and display names. Use the canonical team IDs for cross-series history. |
| Format and series result | `bestOf`, `games_played`, `score1_match`, `score2_match`, `team1_win` | Scheduled format, recorded number of maps played, series score, and source Team 1 winner flag. Use final series scores and played-map counts for checks and historical analyses. |
| Map and map result | `map_id`, `map_name`, `score1_game`, `score2_game` | Map identifiers and rounds won by each team. |
| Player identity | `team{t}_player{i}_id`, `team{t}_player{i}` | ID and display name. `t` is 1 or 2 and `i` is 1 through 5. Match player history by ID. Slots describe the player's team and position on the source row. |
| Player performance | Each player prefix plus `_kills`, `_deaths`, `_assists`, `_adr`, `_kast`, `_kddiff` | Kills, deaths, assists, average damage per round, KAST percentage, and kills minus deaths. Use stats from earlier completed maps for pre-match features. |

All populated Tier 1 map player IDs, team IDs, and tournament names occur in the corresponding lookup tables.

| File | Fields | Missing values and handling |
| --- | --- | --- |
| `players.csv` | `player_id`, `player_name` | Unique, populated IDs and 226 missing names. A verified name from a match row with the same ID can fill a blank. Keep the source value or show the ID when aliases are ambiguous. |
| `teams.csv` | `team_id`, `team_name` | Unique, populated IDs and two missing names, `234049` and `234050`. Use a verified name when available or display the ID. |
| `tournaments.csv` | `tournament` | All 402 names are unique and populated. Stages, tiers, and other attributes require separate sources. |

## Missing values audit

The audit reads strings and checks blanks, `NA`, `N/A`, `NaN`, `NULL`, `None`, and `<NA>`. Only blanks occur in these seven files. Treat blanks as missing, flag invalid nonblank values, and keep observed zeros. The ten Tier 1 map assist columns contain 1,316 observed zeros.

Of the 141,975 Tier 1 blanks, 126,344 are on summaries and 15,631 on map rows. The following counts use 7,796 map rows. A map can contribute to several fields.

| Field | Missing on Tier 1 map rows | Handling |
| --- | --- | --- |
| `bestOf` | 7 maps | Normalize decimal spellings to nullable integers. Use a verified, consistent format for the same `match_id` or retain NA. A BO3 can end after two maps. |
| Map scores | Both columns blank on the same 25 maps | Verify scores before deriving labels, round counts, or historical wins. Exclude unresolved values from supervised labels and win-rate denominators. |
| Map ID and name | Both blank on 44 maps, including the 25 with missing scores | Keep unknown maps out of map-specific analysis. The other 19 already have scores and can contribute to overall team history. Use a verified one-to-one map lookup if only one map field is known. |
| Player IDs | 1,689 slots across 515 maps | Fill only when independent evidence uniquely identifies the player. Preserve the usable data from other slots. |
| Player names | 1,971 slots across 682 maps | Fill from a verified name for the same ID where available. Use IDs to build player history. |
| Kills and deaths | 1,971 slots per field across 682 maps | Keep NA. Compute historical K/D as total kills divided by total deaths over the same eligible maps. Leave it missing if there are no eligible maps or total deaths are zero. |
| Assists | 1,971 slots across 682 maps | Sum assists and rounds over the same maps with both fields present. Include observed zero assists. |
| ADR and KAST | 1,971 slots per field across 682 maps | Compute separate round-weighted averages on eligible maps and record contributing map and round counts. |
| Kill differential | 1,971 slots across 682 maps | Recompute from kills and deaths when possible. In this snapshot the missing values coincide. |

All raw Tier 1 map rows have populated `match_id`, `game_id`, `datetime`, tournament, team IDs and names, both series scores, `is_total`, `team1_win`, and `games_played`. The map IDs in `game_id` are unique. Some field is missing on 720 maps. Display names and all six stats are missing together in affected slots, including 282 slots with a known player ID.

For comparison, at least one value is missing on 1,529 of 4,277 Tier 2 maps and 170 of 496 Tier 3 maps. Tier 2 and Tier 3 respectively lack `bestOf` on 14 and 0 maps, scores on 9 and 1, map identity on 40 and 6, player IDs on 931 and 105, and a name or performance value on 1,496 and 166. Series summaries can have missing map fields, player fields, formats, and results. Some Tier 2 summaries also lack a team name. Summary-level map fields supply no automatic fills. Use consistent format evidence for the same `match_id`.

## Modeling checks

### Series and map winner fields

The example is Ancient in `match_id=7311743`, with BETBOOM TEAM first and FURIA Esports second.

| Field | Level | Meaning | Ancient example |
| --- | --- | --- | --- |
| `match_id` | Series | Shared by the summary and its maps | `7311743` |
| `game_id` | Map | ID for one played map | `155543` |
| `is_total` | Row | `True` for a summary and `False` for a map | `False` |
| `bestOf` | Series | Scheduled maximum number of maps | `5` (BO5) |
| `games_played` | Series | Number played according to the source | 5 played, 4 present as map rows |
| `score1_match` | Series | Maps won by Team 1 | `2` |
| `score2_match` | Series | Maps won by Team 2 | `3` |
| `score1_game` | Map | Rounds won by Team 1 | `19` |
| `score2_game` | Map | Rounds won by Team 2 | `16` |
| `team1_win` | Series in this example | Source winner flag. It matches the series result on all 296 raw Tier 1 map rows where it disagrees with the map score. | `0`, BETBOOM lost the series 2–3 |
| `team1_map_win` | Map | Derived target. With valid, unequal scores, Team 1 winning gives `1` and Team 2 winning gives `0`. Missing, invalid, or tied scores produce NA. | `1`, BETBOOM won Ancient 19–16 |

The raw scores give 7,771 labels. Filling 25 verified scores brings the cleaned table to 7,796 labels.

1. **Measure coverage before filtering.** The raw data have 7,752 maps with valid scores and known map identifiers. Of these, 7,082 have all ten player IDs and `kills`, `deaths`, `assists`, `adr`, and `kast` for every slot.
2. **Use the eligible records for each analysis.** A map with missing ADR can still provide a label and other players' history. Track contributing players for lineup features. If imputing after historical feature construction, fit imputation on the training portion of each time split.
3. **Respect time boundaries.** Maps share a timestamp within 2,868 series, and the source has no explicit timezone. Group splits by `match_id` and use only strictly earlier, completed history. Maps from the same series cannot supply history to one another. Use the current map only if it is already known at prediction time, and exclude it for predictions made before the veto.

## Verified map identities and scores

The November 12, 2026 review covered 25 existing Kaggle v10 map rows with both scores missing. Matches were identified by date, event, teams, and series result. For BO1, the only played map was checked. For BO3, recorded maps or matching player kills, deaths, and ADR identified the map. Scores follow the Kaggle team order, and map IDs use Kaggle's coding.

| match_id | game_id | Map | Map ID | Score | Evidence |
| --- | --- | --- | ---: | --- | --- |
| `6908080` | `125742` | Ancient | 24 | 11–13 | b1t 17–17, ADR 95.9. Dust2 on the summary was map 3. [Match record](https://www.hltv.org/stats/matches/mapstatsid/222699/fut-vs-natus-vincere) |
| `5167054` | `124602` | Overpass | 4 | 9–13 | apEX 6–15, ADR 45.5. [Match record](https://www.hltv.org/stats/matches/mapstatsid/212515/vitality-vs-virtuspro) |
| `3051906` | `123280` | Inferno | 5 | 13–2 | Only map in the BO1. [Match record](https://www.hltv.org/matches/2382429/virtuspro-vs-og-blasttv-austin-major-2025-stage-2) |
| `3051908` | `123275` | Dust2 | 6 | 13–3 | Only map in the BO1. [Match record](https://www.hltv.org/matches/2382428/faze-vs-heroic-blasttv-austin-major-2025-stage-2) |
| `3037941` | `123241` | Inferno | 5 | 13–9 | Only map in the BO1, with NRG first in local order. [Match record](https://www.hltv.org/matches/2382354/complexity-vs-nrg-blasttv-austin-major-2025-stage-1) |
| `2933834` | `123196` | Mirage | 8 | 9–13 | Train and Dust2 already recorded. HEROIC is first. [Match record](https://app.hltv.org/matches/2382690/aurora-vs-heroic-faze-winner-iem-dallas-2025) |
| `2398118` | `122403` | Ancient | 24 | 11–13 | d1Ledez 10–18, ADR 60.7. 9Pandas is first. [Match record](https://www.hltv.org/stats/matches/mapstatsid/196535/9-pandas-vs-betboom) |
| `1541155` | `119517` | Inferno | 5 | 13–2 | Only map in the BO1. The score agrees with the summary. [Match record](https://www.hltv.org/matches/2375037/nom-vs-al-ittihad-perfect-world-shanghai-major-2024-middle-east-rmr-closed-qualifier) |
| `1526582` | `119200` | Ancient | 24 | 13–7 | BO1. kRaSnaL 16–7. The map and score agree with the summary. [Match record](https://www.hltv.org/stats/players/matches/20282/krasnal?teamId=11811) |
| `1518000` | `119136` | Mirage | 8 | 13–11 | BO1. gehji 12–16, ADR 69.9. HLTV has 13–11, while the raw summary shows 13–10. [Match record](https://www.hltv.org/matches/2374732/quazar-vs-roflan-squad-iem-rio-2024-europe-open-qualifier-1) |
| `1435171` | `118866` | Nuke | 2 | 8–13 | Forester 14–16, ADR 75.5 and hampus 11–13, ADR 86.2 both identify Nuke. [Match record](https://www.hltv.org/matches/2374206/amkal-vs-bleed-betboom-dacha-belgrade-season-2-europe-closed-qualifier) |
| `1435173` | `118848` | Inferno | 5 | 13–9 | 1eeR 13–9, ADR 65.5. Dust2 on the source summary was unplayed. [Match record](https://www.hltv.org/stats/matches/mapstatsid/180084/g2-ares-vs-nemiga) |
| `1252299` | `118221` | Anubis | 23 | 13–7 | magixx 11–10, ADR 63.4. Vertigo already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/175757/spirit-vs-falcons) |
| `1240288` | `118158` | Anubis | 23 | 13–9 | nafany 14–17, ADR 84.7. Vertigo and Nuke already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/175512/betboom-vs-falcons) |
| `1102175` | `117667` | Inferno | 5 | 5–13 | VINI 7–13, ADR 50.6. Imperial is first. [Match record](https://www.hltv.org/stats/matches/mapstatsid/173378/pain-vs-imperial) |
| `844176` | `116863` | Mirage | 8 | 4–13 | acoR 7–14, ADR 42.1. Overpass and Nuke already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/170118/gamerlegion-vs-heroic) |
| `841904` | `116857` | Overpass | 4 | 5–13 | Grim 11–16, ADR 69.8. Ancient and Anubis already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/170107/falcons-vs-complexity) |
| `841469` | `116851` | Overpass | 4 | 14–16 | acoR 17–23, ADR 64.0. Ancient already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/170100/mouz-vs-gamerlegion) |
| `839543` | `116836` | Ancient | 24 | 13–3 | magixx 12–8, ADR 83.7. Overpass already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/170043/complexity-vs-spirit) |
| `787383` | `116714` | Vertigo | 9 | 13–8 | device 9–14, ADR 51.4. Ancient already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/169483/falcons-vs-astralis) |
| `792767` | `116603` | Overpass | 4 | 7–13 | Only map in the BO1. [Match record](https://www.hltv.org/matches/2369336/might-vs-wildcard-iem-chengdu-2024-north-america-open-qualifier-2) |
| `780417` | `116581` | Ancient | 24 | 13–1 | Only map in the BO1. [Match record](https://www.hltv.org/matches/2368989/complexity-vs-fluffy-aimers-pgl-cs2-major-copenhagen-2024-na-rmr-closed-qualifier) |
| `747511` | `116540` | Inferno | 5 | 13–11 | Noktse 20–14, ADR 88.9. Anubis already recorded. Overpass on the summary was unplayed. [Match record](https://www.hltv.org/matches/2368600/bestia-vs-m80-esl-challenger-atlanta-2023) |
| `640014` | `116055` | Overpass | 4 | 13–10 | Mercury 19–15, ADR 98.0. Nuke on the summary was another map. [Match record](https://www.hltv.org/stats/matches/mapstatsid/166199/lynn-vision-vs-tyloo) |
| `610310` | `115994` | Nuke | 2 | 3–13 | Grim 8–11, ADR 52.8. Inferno on the summary was another map. [Match record](https://www.hltv.org/stats/matches/mapstatsid/165688/complexity-vs-mouz) |

The pipeline fills map name, ID, and both scores for all 25 rows before deriving the winner. Original series scores and existing map player stats support traceability.

### Nineteen rows missing map identity only

These rows were reviewed on November 12, 2026 using the event, matchup, and map score. The two Case vs. ODDIK rows that originally shared a 0–1 score were identified using DRAFT5 player stats. External scores below use Kaggle team order. This pass filled only map names and IDs.

| match_id | game_id | Map | Map ID | External score | Evidence |
| --- | --- | --- | ---: | --- | --- |
| `7311740` | `155563` | Cache | 1 | 9–13 | Betclic vs. BBL, map 1. [Match record](https://www.hltv.org/matches/2399664/betclic-vs-bbl-pgl-bucharest-2027-closed-qualifier) |
| `7311740` | `155568` | Nuke | 2 | 13–11 | Betclic vs. BBL, map 2. [Match record](https://www.hltv.org/matches/2399664/betclic-vs-bbl-pgl-bucharest-2027-closed-qualifier) |
| `7306265` | `154964` | Anubis | 23 | 13–9 | Voca vs. antivalue, map 1. The source page reverses team order. [Match record](https://www.hltv.org/stats/matches/130441/antivalue-vs-voca) |
| `7306265` | `154965` | Ancient | 24 | 13–8 | Voca vs. antivalue, map 2. [Match record](https://www.hltv.org/stats/matches/130441/antivalue-vs-voca) |
| `7306273` | `154966` | Ancient | 24 | 14–16 | Marsborne vs. Without a Roof, map 1. [Match record](https://www.hltv.org/matches/2397752/without-a-roof-vs-marsborne-pgl-masters-bucharest-2026-north-america-closed-qualifier) |
| `7306273` | `154967` | Inferno | 5 | 11–13 | Marsborne vs. Without a Roof, map 2. [Match record](https://www.hltv.org/matches/2397752/without-a-roof-vs-marsborne-pgl-masters-bucharest-2026-north-america-closed-qualifier) |
| `6279564` | `125304` | Dust2 | 6 | 13–10 | Alliance vs. Johnny Speeds, map 1. [Match record](https://www.hltv.org/matches/2390106/alliance-vs-johnny-speeds-iem-atlanta-2026-closed-qualifier) |
| `6279564` | `125306` | Inferno | 5 | 13–4 | Alliance vs. Johnny Speeds, map 2. [Match record](https://www.hltv.org/matches/2390106/alliance-vs-johnny-speeds-iem-atlanta-2026-closed-qualifier) |
| `2054268` | `121690` | Nuke | 2 | 13–4 | Eternal Fire vs. Imperial Valkyries, map 2. Mirage already recorded. [Match record](https://www.hltv.org/stats/matches/mapstatsid/192668/imperial-valkyries-vs-eternal-fire?csVersion=CSGO) |
| `1816341` | `120727` | Nuke | 2 | 10–13 | paiN vs. Wildcard. Only map in the BO1. [Match record](https://www.hltv.org/matches/2376976/wildcard-vs-pain-perfect-world-shanghai-major-2024-americas-rmr) |
| `1463733` | `118897` | Inferno | 5 | 11–13 | Case vs. ODDIK, map 1. DRAFT5 shows yepz with 15 kills, 16 deaths, and 74.3 ADR. Kaggle shows 0–1. [Match record](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier) |
| `1463733` | `118898` | Ancient | 24 | 7–13 | Case vs. ODDIK, map 2. DRAFT5 shows yepz with 8 kills, 13 deaths, and 49.7 ADR. Kaggle shows 0–1. [Match record](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier) |
| `1240289` | `118172` | Dust2 | 6 | 13–4 | MOUZ vs. Virtus.pro, map 1. [Match record](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1240289` | `118177` | Vertigo | 9 | 13–16 | MOUZ vs. Virtus.pro, map 2. [Match record](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1240289` | `118179` | Mirage | 8 | 13–2 | MOUZ vs. Virtus.pro, map 3. [Match record](https://www.hltv.org/matches/2371995/mouz-vs-virtuspro-betboom-dacha-belgrade-2024) |
| `1123908` | `117875` | Overpass | 4 | 13–11 | Virtus.pro vs. fnatic, map 1. [Match record](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1123908` | `117879` | Vertigo | 9 | 9–13 | Virtus.pro vs. fnatic, map 2. [Match record](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1123908` | `117881` | Ancient | 24 | 11–13 | Virtus.pro vs. fnatic, map 3. [Match record](https://www.hltv.org/stats/matches/104250/virtuspro-vs-fnatic) |
| `1135543` | `117823` | Nuke | 2 | 6–13 | Rooster vs. Bad News Kangaroos, map 3. Anubis and Vertigo already recorded. [Match record](https://www.hltv.org/matches/2371656/bad-news-kangaroos-vs-rooster-esports-world-cup-2024-oceania-closed-qualifier) |

All 44 existing rows with missing map IDs and names were identified. Both columns are complete in the cleaned table. The two Case vs. ODDIK scores were corrected during later validation. Maps entirely absent from the source are a separate coverage issue, such as Dust2 in NAVI vs. FUT and Mirage in Betclic vs. BBL.

## Display names

Seventeen blank names with known IDs covered five IDs. None of these IDs had display names in the all-tiers file. Public lineups resolved 13 slots. The two source IDs mapped to the ViTaL display name remain distinct IDs.

| Source player ID | Slots | Decision and evidence |
| --- | ---: | --- |
| `1318` | 4 | Filled ViTaL. The other four JiJieHao players were known in both matches, and ViTaL was the fifth in the public lineups. [vs. Twisted Minds](https://www.hltv.org/matches/2370116/twisted-minds-vs-jijiehao-pgl-cs2-major-copenhagen-2024-asia-rmr) · [vs. Grayhound](https://www.hltv.org/matches/2370118/grayhound-vs-jijiehao-pgl-cs2-major-copenhagen-2024-asia-rmr) |
| `5312` | 6 | Filled ViTaL. The identification agrees with JiJieHao’s lineups in both April 2024 matches. [vs. VC](https://escorenews.com/en/csgo/esports-world-cup-2024/middle-east/jijiehao-vs-vc-uae-550086) · [vs. Onyx Ravens](https://www.hltv.org/matches/2371651/onyx-ravens-vs-jijiehao-esports-world-cup-2024-mena-closed-qualifier) |
| `26751` | 3 | Filled d0jca. This ID also occurs in Drama vs. magic in the all-tiers file. Four players match the public lineup by name and d0jca is the fifth. He also appears in the corresponding G2 Ares lineup. [Drama vs. magic](https://www.hltv.org/matches/2393060/magic-vs-drama-hlc-belgrade-pro-2026) · [G2 Ares vs. fnatic](https://www.hltv.org/matches/2374203/g2-ares-vs-fnatic-betboom-dacha-belgrade-season-2-europe-closed-qualifier) |
| `1334` | 1 | Kept blank. The public lineup for 500 vs. Space differs from the locally linked lineup, so the ID could not be uniquely assigned. [Match lineup](https://www.hltv.org/matches/2368977/500-vs-space-pgl-cs2-major-copenhagen-2024-europe-rmr-open-qualifier-3) |
| `1872` | 3 | Kept blank. The local Insilio vs. Guild Eagles lineup has several unnamed slots, so the ID could not be uniquely assigned. [Match record](https://www.hltv.org/stats/teams/matches/12124/insilio?country=United%20Kingdom) |

## Map scores and actual rounds played

The two Case vs. ODDIK (`1463733`) 0–1 scores were replaced with Inferno 11–13 (`118897`) and Ancient 7–13 (`118898`). Both labels are 0, and the original scores remain in the Kaggle CSV. [DRAFT5 map scores](https://draft5.gg/partida/31429-Case-Esports-vs-ODDIK-BetBoom-Dacha-Belgrade-2024-2%3A-South-American-Qualifier)

Ancient in HEROIC vs. NiP (`119736`) was played to 13–10, then awarded to NiP. The export keeps the official result and the adjudicated 0–1 score, sets `map_result_adjudicated=True`, and records 23 actual rounds in `map_round_count`. For other maps, round counts equal the sum of the scores. Use `map_round_count` when weighting player stats by rounds. [HLTV ruling](https://www.hltv.org/matches/2375353/heroic-vs-ninjas-in-pyjamas-esl-pro-league-season-20)

## Player coverage fields

Matching IDs to `players.csv` filled 265 names, including 129 for Team 1 and 136 for Team 2. Public lineups resolved another 13 names as described above.

| Field | Count per map | Maps with all five |
| --- | --- | ---: |
| `team1_known_player_id_count` | Team 1 slots with a populated ID | 7,546 |
| `team2_known_player_id_count` | Team 2 slots with a populated ID | 7,411 |
| `team1_player_performance_count` | Team 1 slots with at least one parseable numeric stat | 7,451 |
| `team2_player_performance_count` | Team 2 slots with at least one parseable numeric stat | 7,310 |

The stat count checks kills, deaths, assists, ADR, KAST, and kill differential. An observed zero counts. All four fields range from 0 to 5 and precede the player columns. Use this post-match coverage for quality checks and later historical features.

## Validation

| Check | Result |
| --- | --- |
| Map primary key | All 7,796 `game_id` values are populated and unique. |
| Map names, scores, labels, and rounds | Complete. There are 4,262 positive and 3,534 negative labels, including one adjudicated result. |
| Original multi-map BO1 issues | Zero in both tables. |
| Format/result conflicts with map details | After correcting 10 rows across nine series, zero map rows have `bestof_result_conflict=True`. [Series review](../series/series_report.md#review-of-result-and-format-conflicts) |
| Missing player fields | 1,693 missing display names, including four slots with known IDs. A total of 1,689 slots lack IDs and 1,971 lack all performance fields. Coverage is recorded by map. Use only slots with a known ID and a valid metric for player history. |
| Canonical team IDs | `team1_canonical_id` and `team2_canonical_id` agree with the parent series by side and support cross-series history. [Canonical team ID rules](../series/series_report.md#canonical-team-ids) |
| Reproduction | The maps table has 7,796 rows × 107 columns. The preprocessing pipeline regenerates the maps table, series table, and team crosswalk. |

See the [raw audit](../utils/audit_raw_data.txt) for per-field counts and the [cleaned maps table](../output/tier1_games_cleaned.csv) for the output.
