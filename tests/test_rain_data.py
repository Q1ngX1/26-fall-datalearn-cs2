"""Adversarial checks for temporal leakage, row grain and annotation joins."""
from copy import deepcopy
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data import clean_data,completed_mr12_score,attach_william_labels,stable_team_id
from src.features import build_features,FeatureConfig,ALL_FEATURES,history_before
from src.preprocessing import TrainOnlyPreprocessor
from src.splits import build_split_manifest
from src.opponents import build_opponent_context,player_schedule_snapshots


def record(series,game,date,score=(13,7),map_name="Mirage"):
    row = dict(match_id=series,game_id=game,tournament="Example",team1_id=series*10,
               team1="Alpha",team2_id=series*10+1,team2="Beta",score1_match=2,
               score2_match=0,is_total=False,bestOf=3,score1_game=score[0],score2_game=score[1],
               map_id=1,map_name=map_name,datetime=date,team1_win=int(score[0]>score[1]),games_played=2)
    for s in (1,2):
        for k in range(1,6):
            prefix=f"team{s}_player{k}"
            row[prefix+"_id"]=(s-1)*5+k
            row[prefix]=f"p{(s-1)*5+k}"
            for stat,value in {"kills":12,"deaths":10,"assists":3,"adr":80,"kast":70,"kddiff":2}.items():
                row[prefix+"_"+stat]=value
    return row


def example():
    raw=pd.DataFrame([record(1,11,"2025-01-01 12:00:00"),record(2,21,"2025-01-05 12:00:00"),
                      record(3,31,"2025-01-10 12:00:00"),record(3,32,"2025-01-10 12:00:00",map_name="Nuke")])
    return raw,raw.loc[raw.match_id.eq(3)].copy()


class DataSafetyTests(unittest.TestCase):
    def test_mr12_completion_and_zero_round_loss(self):
        pairs=[(13,0),(13,11),(16,12),(16,14),(19,17),(0,1),(13,12),(16,15),(14,8),(12,12)]
        got=completed_mr12_score(pd.Series([a for a,b in pairs]),pd.Series([b for a,b in pairs]))
        self.assertEqual(got.tolist(),[True]*5+[False]*5)

    def test_map_label_uses_map_score_and_keeps_source_flag(self):
        raw,wanted=example();raw.loc[raw.game_id.eq(31),"team1_win"]=0;wanted.loc[wanted.game_id.eq(31),"team1_win"]=0
        clean=clean_data(raw,wanted);target=clean.maps.loc[clean.maps.game_id.eq(31)].iloc[0]
        self.assertTrue(target.raw_label_disagrees)
        self.assertEqual(target.y,1-int(target.flip_teams))

    def test_current_stats_missing_does_not_drop_target(self):
        raw,wanted=example()
        for c in [c for c in raw if c.endswith(("_kills","_deaths","_assists","_adr","_kast","_kddiff"))]:
            raw.loc[raw.match_id.eq(3),c]=np.nan;wanted[c]=np.nan
        clean=clean_data(raw,wanted)
        self.assertEqual(clean.targets.target_eligible.sum(),2)
        self.assertEqual(len(build_features(clean).snapshots),2)

    def test_future_and_entire_current_series_cannot_change_X(self):
        raw,wanted=example();baseline=build_features(clean_data(raw,wanted)).snapshots
        changed=raw.copy()
        for c in [c for c in raw if c.endswith(("_kills","_assists","_adr"))]:
            changed.loc[changed.match_id.eq(3),c]=50
        future=record(4,41,"2025-01-20 12:00:00")
        future["team1_player1_kills"]=100
        changed=pd.concat([changed,pd.DataFrame([future])],ignore_index=True)
        wanted_changed=changed.loc[changed.match_id.eq(3)].copy()
        result=build_features(clean_data(changed,wanted_changed)).snapshots
        assert_frame_equal(baseline[ALL_FEATURES],result[ALL_FEATURES])

    def test_availability_boundary_and_same_series_are_strict(self):
        cutoff=pd.Timestamp("2025-01-10 12:00:00",tz="UTC")
        frame=pd.DataFrame({"series_start":pd.to_datetime(["2025-01-09 12:00Z","2025-01-09 11:59Z","2025-01-01 12:00Z"],utc=True),"series_id":["a","b","target"]})
        h=history_before(frame,cutoff,90,24,"target")
        self.assertEqual(h.series_id.tolist(),["b"])

    def test_player_history_follows_transfer_while_org_form_does_not(self):
        raw,wanted=example();raw.loc[raw.match_id.eq(3),"team1"]="Gamma";wanted["team1"]="Gamma"
        result=build_features(clean_data(raw,wanted))
        gamma=result.player_snapshots.loc[result.player_snapshots.team_key.eq(stable_team_id("Gamma"))]
        self.assertTrue(gamma.kd_valid_maps.eq(2).all())
        snapshots=result.snapshots
        source_side=1 if snapshots.team1_key.iloc[0]==stable_team_id("Gamma") else 2
        self.assertTrue(snapshots[f"audit_team{source_side}_form_maps"].eq(0).all())

    def test_invalid_player_scope_does_not_delete_valid_team_result(self):
        raw,wanted=example();raw.loc[raw.game_id.eq(11),"team1_player1_deaths"]=99
        clean=clean_data(raw,wanted)
        self.assertEqual(len(clean.maps),4)
        invalid=clean.players.loc[clean.players.map_key.str.endswith(":11")&clean.players.player_id.eq("1")]
        self.assertFalse(invalid.valid_kd.any())
        self.assertEqual(len(clean.teams),8)

    def test_duplicate_roster_id_quarantines_target_identity_only(self):
        raw,wanted=example();raw.loc[raw.game_id.eq(31),"team1_player2_id"]=1;wanted.loc[wanted.game_id.eq(31),"team1_player2_id"]=1
        clean=clean_data(raw,wanted)
        self.assertEqual(clean.targets.target_eligible.sum(),1)
        self.assertEqual(len(clean.maps),4)

    def test_annotation_overlap_does_not_expand_rows_or_choose_arbitrarily(self):
        raw,wanted=example();clean=clean_data(raw,wanted)
        roles=pd.DataFrame([dict(player_id=1,team_name="Alpha",first_match_date="2025-01-01",last_match_date="2025-01-20",role_1=role,role_2="",nationality="X") for role in ("IGL","AWPer")])
        lineups=pd.DataFrame([dict(row_type="lineup",team_name="Alpha",player_ids="1|2|3|4|5",native_language_comms="Yes",region="X")])
        labeled,_,_,audit=attach_william_labels(clean.players,roles,lineups)
        self.assertEqual(len(labeled),20)
        self.assertEqual(audit["role_join_ambiguous"],2)
        self.assertTrue(labeled.loc[labeled.player_id.eq("1"),"role_primary_5"].eq("unknown").all())

    def test_source_team_swap_preserves_canonical_X_and_y(self):
        raw,wanted=example();baseline=build_features(clean_data(raw,wanted)).snapshots
        def swap(frame):
            out=frame.copy()
            for col in frame:
                if col.startswith("team1") and col!="team1_win":
                    other="team2"+col[5:];out[col]=frame[other];out[other]=frame[col]
                if col.startswith("score1"):
                    other="score2"+col[6:];out[col]=frame[other];out[other]=frame[col]
            out["team1_win"]=1-frame.team1_win
            return out
        result=build_features(clean_data(swap(raw),swap(wanted))).snapshots
        assert_frame_equal(baseline[ALL_FEATURES+["y"]],result[ALL_FEATURES+["y"]])

    def test_pooled_scaler_uses_training_rows_only_and_drops_unobserved_age(self):
        train=pd.DataFrame({"team1_kd":[1.,np.nan],"team2_kd":[2.,3.],"age_diff":[np.nan,np.nan]})
        prep=TrainOnlyPreprocessor(list(train)).fit(train)
        before=deepcopy(prep.as_dict())
        transformed=prep.transform(pd.DataFrame({"team1_kd":[100.],"team2_kd":[-100.],"age_diff":[30.]}))
        self.assertEqual(before,prep.as_dict())
        self.assertEqual(prep.parameters["team1_kd"],prep.parameters["team2_kd"])
        self.assertEqual(prep.inactive["age_diff"],"all_missing_in_train")
        self.assertNotIn("age_diff",transformed)

    def test_time_split_excludes_unavailable_training_label(self):
        snapshots=pd.DataFrame({"map_key":["a","b","c"],"series_id":["1","2","3"],"series_start":pd.to_datetime(["2025-12-30 12:00Z","2025-12-31 12:00Z","2026-01-01 12:00Z"],utc=True)})
        manifest,summary=build_split_manifest(snapshots)
        a=manifest.loc[manifest.fold.eq("A")&manifest.horizon.eq("18m")]
        self.assertEqual(a.loc[a.split.eq("train"),"map_key"].tolist(),["a"])
        self.assertEqual(a.loc[a.split.eq("validation"),"map_key"].tolist(),["c"])
        self.assertFalse(summary.loc[summary.fold.eq("A")&summary.horizon.eq("18m"),"full_horizon_available"].iloc[0])

    def test_unverified_country_proxy_does_not_fill_native_language(self):
        raw,wanted=example();result=build_features(clean_data(raw,wanted))
        self.assertTrue(result.snapshots.native_language_diff.isna().all())

    def test_missing_quarantined_map_result_is_never_encoded_as_loss(self):
        raw,wanted=example()
        raw.loc[raw.game_id.eq(31),"score1_game"]=np.nan
        wanted.loc[wanted.game_id.eq(31),"score1_game"]=np.nan
        clean=clean_data(raw,wanted)
        self.assertTrue(clean.quarantine.source_y.isna().all())
        self.assertTrue(clean.quarantine.y.isna().all())

    def test_opponent_form_is_measured_before_historical_map(self):
        raw,wanted=example();clean=clean_data(raw,wanted)
        context=build_opponent_context(clean)
        earliest=context.loc[context.series_id.eq("1")]
        self.assertTrue(earliest.opponent_form_history_maps.eq(0).all())
        self.assertTrue(earliest.opponent_form_180_before_map.eq(.5).all())
        features=build_features(clean)
        schedule=player_schedule_snapshots(clean,features.player_snapshots,context)
        self.assertTrue(schedule.valid_kd_history_maps.eq(2).all())
        changed=raw.copy();changed.loc[changed.match_id.eq(3),"score1_game"]=7;changed.loc[changed.match_id.eq(3),"score2_game"]=13
        future_context=build_opponent_context(clean_data(changed,changed.loc[changed.match_id.eq(3)].copy()))
        columns=["map_key","team_key","opponent_form_180_before_map","opponent_form_history_maps"]
        assert_frame_equal(context[columns],future_context[columns])

    def test_future_language_publication_cannot_enter_X(self):
        raw,wanted=example();clean=clean_data(raw,wanted)
        a=clean.maps.iloc[-1]
        c=pd.DataFrame([dict(team_key=a.team1_key,roster_key=a.roster1,valid_from="2025-01-01",valid_to="2025-02-01",published_at="2025-01-11",review_status="verified",source_url="https://example.org/comms",comms_language="X",native_matching_players=5)])
        features=build_features(clean,communications=c)
        self.assertTrue(features.snapshots.native_language_diff.isna().all())


if __name__=="__main__":
    unittest.main()
