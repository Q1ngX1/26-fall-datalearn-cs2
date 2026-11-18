"""Synthetic checks for the Part 2 feature challengers and time boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.features import METRICS
from src.part2_features import (
    HistoryData,
    monthly_kd_features,
    raw_history_features,
    roster_features,
    schedule_features,
    sealed_event_features,
)

ROSTERS = ("a|b|c|d|e", "f|g|h|i|j")


def _fixture():
    maps, players, teams, context = [], [], [], []
    records = [
        ("regular", "regular-s", "2025-02-18", "open", ROSTERS[0], 1),
        ("overlap", "overlap-s", "2025-02-20", "held", "a|b|c|d|k", 0),
        ("month-delay", "month-delay-s", "2025-02-28", "open", ROSTERS[0], 1),
        ("same-series", "target-s", "2025-03-05", "open", ROSTERS[0], 1),
        ("map-delay", "map-delay-s", "2025-03-09", "open", ROSTERS[0], 1),
        ("target", "target-s", "2025-03-10", "held", ROSTERS[0], 1),
        ("future", "future-s", "2025-03-11", "open", ROSTERS[0], 1),
    ]
    for i, (key, series, date, tournament, roster_a, winner) in enumerate(records):
        start = pd.Timestamp(date, tz="UTC")
        meta = dict(map_key=key, series_id=series, series_start=start, map_name_clean="Ancient")
        maps.append(
            dict(
                meta,
                roster1=roster_a,
                roster2=ROSTERS[1],
                team1_key="A",
                team2_key="B",
                tournament=tournament,
                in_wanted=key == "target",
                roster_valid=True,
                flip_teams=False,
                raw_label_disagrees=False,
                y=winner,
            )
        )
        for side, (team, roster, opponent) in enumerate(
            [
                ("A", roster_a, ROSTERS[1]),
                ("B", ROSTERS[1], roster_a),
            ]
        ):
            teams.append(
                dict(
                    meta,
                    team_key=team,
                    roster_key=roster,
                    roster_valid=True,
                    win=winner if side == 0 else 1 - winner,
                )
            )
            context.append(
                dict(
                    map_key=key,
                    team_key=team,
                    own_form_180_before_map=0.4,
                    opponent_form_180_before_map=0.2 + 0.1 * i,
                    opponent_form_history_maps=i,
                )
            )
            for slot, pid in enumerate(roster.split("|")):
                players.append(
                    dict(
                        meta,
                        player_id=pid,
                        team_key=team,
                        opponent_roster_key=opponent,
                        identity_valid=True,
                        rounds=20,
                        kills=10 + slot + side,
                        deaths=12,
                        assists=3,
                        kast=70,
                        adr=80,
                        valid_kd=True,
                        valid_apr=True,
                        valid_kast=True,
                        valid_adr=True,
                    )
                )
    history = HistoryData(*(pd.DataFrame(rows) for rows in (maps, players, teams, context)))
    frame = history.maps.loc[
        history.maps.map_key.eq("target"),
        [
            "map_key",
            "series_id",
            "series_start",
            "team1_key",
            "team2_key",
            "y",
        ],
    ].assign(
        map_name="Ancient",
        flip_from_source=False,
        age_diff=np.nan,
        native_language_diff=np.nan,
        team1_kd=-1,
        team2_kd=-1,
    )
    return history, frame


def _exclude(history, keys):
    # Keep the target identity map while withholding chosen observed-result rows.
    tables = [
        table.loc[~table.map_key.isin(keys)].copy()
        for table in (
            history.players,
            history.teams,
            history.context,
        )
    ]
    return HistoryData(history.maps, *tables)


class Part2FeaturesTests(unittest.TestCase):
    def test_roster_policies_and_schedule_exclude_same_series_unavailable_and_future(self):
        history, frame = _fixture()
        past_only = _exclude(history, {"same-series", "map-delay", "target", "future"})
        organization = roster_features(frame, history)
        exact = roster_features(frame, history, policy="exact_five")
        overlap = roster_features(frame, history, policy="four_overlap")
        self.assertAlmostEqual(organization.form_diff.iloc[0], 1 / 13)
        self.assertAlmostEqual(exact.form_diff.iloc[0], 7 / 12 - 6 / 13)
        self.assertAlmostEqual(overlap.form_diff.iloc[0], organization.form_diff.iloc[0])
        self.assertEqual(exact.audit_team1_roster_days.iloc[0], 2)
        for policy in ("organization", "exact_five", "four_overlap"):
            pd.testing.assert_frame_equal(
                roster_features(frame, history, policy),
                roster_features(frame, past_only, policy),
            )
        actual, names = schedule_features(frame, history)
        expected, _ = schedule_features(frame, past_only)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(len(names), 8)
        self.assertAlmostEqual(actual.team2_sos.iloc[0], np.mean([0.2, 0.3, 0.4]))
        self.assertAlmostEqual(actual.team2_opponent_prior_fraction.iloc[0], 1 / 3)

        history.context = history.context.loc[~history.context.map_key.eq("future")]
        pd.testing.assert_frame_equal(actual, schedule_features(frame, history)[0])
        history.context = history.context.loc[~history.context.map_key.eq("regular")]
        with self.assertRaisesRegex(ValueError, "missing for an eligible"):
            schedule_features(frame, history)

    def test_raw_history_requires_all_ten_players_and_every_metric(self):
        history, frame = _fixture()
        snapshots = []
        for team, roster in zip(["A", "B"], ROSTERS):
            for slot, pid in enumerate(roster.split("|")):
                row = dict(series_id="target-s", team_key=team, roster_key=roster, player_id=pid)
                for metric in METRICS:
                    row.update(
                        {
                            f"{metric}_raw": float(slot),
                            f"{metric}_valid_maps": 20,
                            f"{metric}_valid_rounds": 400,
                        }
                    )
                snapshots.append(row)
        records = pd.DataFrame(snapshots)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            records.to_csv(path, index=False)
            raw = raw_history_features(frame, path, history)
            self.assertTrue(raw.audit_sufficient_raw_history.iloc[0])
            self.assertEqual(raw.team1_kd.iloc[0], 2)
            self.assertEqual(raw.team2_adr.iloc[0], 2)
            records.loc[0, "apr_valid_rounds"] = 399
            records.to_csv(path, index=False)
            insufficient = raw_history_features(frame, path, history)
            self.assertFalse(insufficient.audit_sufficient_raw_history.iloc[0])
            self.assertEqual(insufficient.team1_apr.iloc[0], 2)
            records.loc[0, "player_id"] = "imposter"
            records.to_csv(path, index=False)
            invalid = raw_history_features(frame, path, history)
            self.assertFalse(invalid.audit_sufficient_raw_history.iloc[0])
            self.assertTrue(np.isnan(invalid.team1_apr.iloc[0]))

    def test_sealed_event_rebuild_excludes_event_histories_and_preserves_target(self):
        history, frame = _fixture()
        cfg = dict(player_days=90, half_life_days=None, availability_delay_hours=24, pseudo_rounds=100)
        rebuilt, audit = sealed_event_features(frame, history, {"held"}, cfg)
        expected, _ = sealed_event_features(frame, _exclude(history, {"overlap", "target"}), set(), cfg)
        pd.testing.assert_frame_equal(rebuilt, expected)
        unsealed, _ = sealed_event_features(frame, history, set(), cfg)
        self.assertNotEqual(rebuilt.form_diff.iloc[0], unsealed.form_diff.iloc[0])
        self.assertEqual(rebuilt.map_key.tolist(), ["target"])
        self.assertEqual(audit["excluded_history_maps"], 2)
        self.assertEqual(audit["forbidden_history_used"], 0)
        self.assertGreater(audit["history_memberships_checked"], 0)

    def test_monthly_kd_uses_month_start_and_reports_actual_temporal_window(self):
        history, frame = _fixture()
        adjusted, reference, states = monthly_kd_features(frame, history)
        before_month_and_delay = _exclude(
            history,
            {
                "month-delay",
                "same-series",
                "map-delay",
                "target",
                "future",
            },
        )
        expected_adjusted, expected_reference, _ = monthly_kd_features(frame, before_month_and_delay)
        pd.testing.assert_frame_equal(adjusted, expected_adjusted)
        pd.testing.assert_frame_equal(reference, expected_reference)
        self.assertTrue((adjusted[["team1_kd", "team2_kd"]] > 0).all().all())
        self.assertEqual(states[0]["latest_available_series_start"], "2025-02-20T00:00:00+00:00")
        self.assertEqual(states[0]["asof"]["cutoff"], "2025-03-01T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
