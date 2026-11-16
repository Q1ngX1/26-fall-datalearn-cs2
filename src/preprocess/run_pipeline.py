"""Regenerate the raw-data audit and both Tier 1 cleaned CSVs."""

from pathlib import Path

from games.clean_games import clean_games
from series.clean_series import clean_series
from utils.audit_raw_data import localize_audit_zh_cn, render_audit
from utils.bestof import resolve_formats, write_cleaned
from utils.series_results import repair_series_results, write_series_review_queue
from utils.split import load_tier1_tables
from utils.team_ids import add_team_ids


def main():
    root = Path(__file__).resolve().parent
    audit_output = render_audit()
    reports = {'audit_raw_data.txt': audit_output,
               'audit_raw_data_zh-CN.txt': localize_audit_zh_cn(audit_output)}
    for filename, report in reports.items():
        (root / 'utils' / filename).write_text(report, encoding='utf-8', newline='\n')
        print(f'Wrote {filename}')

    games, series = load_tier1_tables()
    repair_series_results(games, series)
    consistent_formats, inferred_formats = resolve_formats(games, series)
    series = clean_series(series)
    output_dir = root / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)
    add_team_ids(games, series, output_dir / 'tier1_team_id_crosswalk.tsv')
    games = clean_games(games, consistent_formats, inferred_formats, output_dir)
    series = write_cleaned(series, consistent_formats, inferred_formats, output_dir / 'tier1_series_cleaned.csv')
    write_series_review_queue(series, games, output_dir / 'tier1_series_review_queue.tsv')


if __name__ == '__main__':
    main()
