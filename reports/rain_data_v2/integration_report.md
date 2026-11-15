# Rain preprocessing integration V2
2026-11-15. Data source commit: d6bf3aa7def949f017722d326e4c82497d3e2215. Main source: Final csv.

## Prepared data
- 3,569 target maps, 1,652 target series; 35,690 player-map rows.
- 7 map names and 6 missing score pairs supplied by upstream are now used; the repair ledger records 54 changed context cells.
- All player performance values match the archive. No median-filled or series-aggregate stats were imported into map history.
- 203 original source flags disagree with the repaired map outcome; all map labels are independently rederived.
- 76 supplied canonical team IDs are integrated. Eternal Fire and Aurora remain separate organizations.
- 1703 series remain available for independent EDA, including 51 without aligned map observations; summary player totals never become map data.
- Four feature blocks, original/swapped inputs, outer and inner train-only preprocessing: 288 states.
- Historical membership checks: 9,108,401; same-series and future-availability violations: zero.

## Coverage and unresolved source facts
DOB and verified actual communication language are absent. The 16-column candidate schema is preserved; all-missing training fields are inactive. Nationality is not language.
LAN/stage, actual TO pool/patch, veto, participation rounds, map end and real stats-publication times remain unverified. Minutes and active-pick indicators are not invented.
Current outputs support retrospective all-environment research. Confirmed prospective/LAN primary eligibility remains zero until evidence is supplied.
Roles uniquely match 35,690 rows; five-role unknown rows: 12,663. Role facts are period scouting estimates.

## Selection and validation boundaries
The latest target map keys are unchanged. The earlier team-volume rule removed 16 series (0.93%) and 15 maps (0.42%) inside the 47-event list.
The rule uses full-period participation; conditional-sample and new-team limitations persist. No prediction-error benefit from this filter is claimed.
Wanted targets start in 2025, so some 18/24m outer windows are incomplete. Inner prefixes are shorter again; their actual calendar span and completeness are explicit.
EDA-ready metric rows are separate from pregame X. No hypothesis tests, new rating model, win-model fitting, or reserved-test scoring are performed here.

## Handoff
Committed handoff tables and fitted preprocessing states: data/prepared/.
Full local build, matrices and exact historical memberships: data/processed/rain_v2/.
Run python scripts/prepare_rain_data.py, python -m unittest discover -s tests -v, then python scripts/validate_rain_outputs.py.
