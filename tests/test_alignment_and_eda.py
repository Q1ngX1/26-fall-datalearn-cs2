"""Contracts for the newly supplied alignment, EDA units and nested splits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from test_rain_data import example,record
from src.alignment import ALIGNED_FILES,load_aligned_source,canonical_registry
from src.data import clean_data,attach_william_labels
from src.eda import prepare_eda
from src.features import ALL_FEATURES,swap_raw_features,FeatureConfig
from src.preprocessing import TrainOnlyPreprocessor
from src.splits import build_split_manifest,build_inner_split_manifest
from scripts.prepare_rain_data import publish_destination,ROOT


def aligned_example():
    raw,wanted=example()
    summary=record(3,-3,"2025-01-10 12:00:00")
    summary.update(is_total=True,map_name=None,score1_game=np.nan,score2_game=np.nan)
    raw=pd.concat([raw,pd.DataFrame([summary])],ignore_index=True)
    wanted=raw.loc[raw.match_id.eq(3)].copy()
    maps=raw.loc[raw.match_id.eq(3)&~raw.is_total].copy()
    series=raw.loc[raw.match_id.eq(3)&raw.is_total].copy()
    for frame in (maps,series):
        frame["team1_canonical_id"]="canonical-alpha"
        frame["team2_canonical_id"]="canonical-beta"
        frame["bestof_result_conflict"]=False
    maps["map_round_count"]=maps.score1_game+maps.score2_game
    maps["team1_map_win"]=maps.score1_game.gt(maps.score2_game).astype(int)
    maps["map_result_adjudicated"]=False
    players=[]
    teams=[]
    for side,name in ((1,"Alpha"),(2,"Beta")):
        ids=list(range((side-1)*5+1,(side-1)*5+6))
        teams.extend([dict(team_name=name,row_type="total",matches_played=1,player_ids="",player_names="",native_language_comms="",region="X"),
                      dict(team_name=name,row_type="lineup",matches_played=1,player_ids=" | ".join(map(str,ids)),player_names="",native_language_comms="Unknown",region="X")])
        for pid in ids:
            players.append(dict(player_id=pid,player_name=f"p{pid}",nationality="X",matches_played=1,role_1="Rifleman",role_2="",team_name=name,first_match_date="2025-01-01",last_match_date="2025-01-20"))
            maps[f"team{side}_player{pid-(side-1)*5}_nationality"]="X"
    tables={"maps":maps,"series":series,"players":pd.DataFrame(players),"teams":pd.DataFrame(teams),
            "events":pd.DataFrame({"tournament":["Example"],"weight":[7.5]})}
    archive={"raw":raw,"wanted":wanted,"players":tables["players"],"teams":tables["teams"],"events":tables["events"]}
    return archive,tables


def write_tables(folder,tables):
    for key,name in ALIGNED_FILES.items():
        tables[key].to_csv(Path(folder)/name,index=False)


class AlignedDataTests(unittest.TestCase):
    def test_repairs_overlay_without_changing_source_or_player_stats(self):
        archive,tables=aligned_example()
        archive["raw"].loc[archive["raw"].game_id.eq(31),["map_name","score1_game","score2_game"]]=[None,np.nan,np.nan]
        archive["wanted"]=archive["raw"].loc[archive["raw"].match_id.eq(3)].copy()
        original=archive["raw"].copy(deep=True)
        with TemporaryDirectory() as folder:
            write_tables(folder,tables)
            inputs,ids,_,ledger,meta=load_aligned_source(Path(folder),archive)
        assert_frame_equal(original,archive["raw"])
        self.assertEqual(meta["filled_map_names"],1)
        self.assertEqual(meta["filled_map_scores"],1)
        self.assertTrue(meta["player_performance_unchanged"])
        self.assertIn("score1_game",ledger.field.tolist())
        clean=clean_data(inputs["raw"],inputs["wanted"],canonical_ids=ids)
        self.assertEqual(clean.targets.target_eligible.sum(),2)
        self.assertTrue(clean.maps.loc[clean.maps.in_wanted,"team1_key"].eq("canonical-alpha").all())

    def test_aligned_performance_fill_is_rejected(self):
        archive,tables=aligned_example()
        tables["maps"].loc[tables["maps"].game_id.eq(31),"team1_player1_kills"]=90
        with TemporaryDirectory() as folder:
            write_tables(folder,tables)
            with self.assertRaisesRegex(ValueError,"performance"):
                load_aligned_source(Path(folder),archive)

    def test_aligned_round_count_must_equal_score(self):
        archive,tables=aligned_example()
        tables["maps"].loc[:,"map_round_count"]=999
        with TemporaryDirectory() as folder:
            write_tables(folder,tables)
            with self.assertRaisesRegex(ValueError,"round count"):
                load_aligned_source(Path(folder),archive)

    def test_canonical_registry_refuses_to_merge_different_organizations(self):
        frame=pd.DataFrame({"team1":["Eternal Fire","Aurora Gaming"],"team1_canonical_id":["same","same"],
                            "team2":["Beta","Beta"],"team2_canonical_id":["beta","beta"]})
        with self.assertRaisesRegex(ValueError,"merges"):
            canonical_registry(frame,frame)

    def test_updated_eternal_fire_roles_use_exact_organization(self):
        raw,wanted=example();raw.loc[raw.match_id.eq(3),"team1"]="Eternal Fire";wanted["team1"]="Eternal Fire"
        clean=clean_data(raw,wanted,canonical_ids={"eternal fire":"org-ef"})
        roles=pd.DataFrame([dict(player_id=1,player_name="p1",team_name=name,first_match_date="2025-01-01",last_match_date="2025-01-20",role_1=role,role_2="",nationality="X") for name,role in (("Eternal Fire","IGL"),("Aurora Gaming","AWPer"))])
        lineups=pd.DataFrame([dict(team_name="Eternal Fire",row_type="lineup",player_ids="1|2|3|4|5",native_language_comms="Unknown",region="X")])
        labels,_,_,_=attach_william_labels(clean.players,roles,lineups)
        player=labels.loc[labels.player_id.eq("1")]
        self.assertTrue(player.role_1.eq("IGL").all())
        self.assertFalse(player.annotation_alias_only.any())

    def test_eda_keeps_summary_only_series_and_uses_round_units(self):
        archive,tables=aligned_example()
        extra=record(4,-4,"2025-01-15 12:00:00")
        extra.update(is_total=True,map_name=None,score1_game=np.nan,score2_game=np.nan,score1_match=2,score2_match=1,games_played=3)
        archive["raw"]=pd.concat([archive["raw"],pd.DataFrame([extra])],ignore_index=True)
        archive["wanted"]=pd.concat([archive["wanted"],pd.DataFrame([extra])],ignore_index=True)
        for frame in (archive["raw"],tables["maps"]):
            frame.loc[frame.game_id.eq(31),["score1_game","score2_game"]]=[16,14]
        tables["maps"]["map_round_count"]=tables["maps"].score1_game+tables["maps"].score2_game
        with TemporaryDirectory() as folder:
            write_tables(folder,tables)
            inputs,ids,_,_,_=load_aligned_source(Path(folder),archive)
        clean=clean_data(inputs["raw"],inputs["wanted"],canonical_ids=ids)
        labels,_,_,_=attach_william_labels(clean.players,inputs["players"],inputs["teams"])
        eda=prepare_eda(clean,labels,{3,4},{3})
        ot=eda["eda_maps"].loc[eda["eda_maps"].map_key.str.endswith(":31")].iloc[0]
        self.assertEqual((ot.round_margin,ot.ot_blocks,ot.ot_rounds),(2,1,6))
        self.assertTrue(eda["eda_maps"].map_minutes.isna().all())
        self.assertEqual(len(eda["eda_series"]),2)
        extra_series=eda["eda_series"].loc[eda["eda_series"].series_id.eq("4")].iloc[0]
        self.assertFalse(extra_series.in_aligned_map_cohort)
        self.assertEqual(extra_series.bo3_length_class,"full")
        self.assertFalse(eda["eda_player_sample_counts"].radar_sample_gate.any())

    def test_team_swap_is_involution_and_does_not_swap_shared_flags(self):
        frame=pd.DataFrame({c:[.2,np.nan] for c in ALL_FEATURES})
        frame["archive_left_censored_any"]=[1,0]
        frame["language_unknown_any"]=[0,1]
        swapped=swap_raw_features(frame)
        assert_frame_equal(frame,swap_raw_features(swapped))
        self.assertTrue(swapped.archive_left_censored_any.equals(frame.archive_left_censored_any))
        self.assertTrue(swapped.form_diff.iloc[0]==-frame.form_diff.iloc[0])

    def test_nested_splits_never_touch_outer_evaluation(self):
        dates=pd.to_datetime(["2025-03-01","2025-09-01","2025-10-10","2025-11-10","2025-12-10","2026-01-10","2026-04-10","2026-07-10"],utc=True)
        frame=pd.DataFrame({"map_key":[f"m{i}" for i in range(len(dates))],"series_id":[str(i) for i in range(len(dates))],"series_start":dates})
        outer,_=build_split_manifest(frame)
        inner=build_inner_split_manifest(frame,outer)
        for (fold,horizon),group in inner.groupby(["fold","horizon"]):
            allowed=set(outer.loc[outer.fold.eq(fold)&outer.horizon.eq(horizon)&outer.split.eq("train"),"map_key"])
            self.assertTrue(set(group.map_key)<=allowed)
        a=inner.loc[inner.fold.eq("A")&inner.horizon.eq("18m")]
        self.assertTrue(a.loc[a.split.eq("train"),"series_start"].lt(a.loc[a.split.eq("train"),"model_fit_cutoff"]).all())
        self.assertFalse(a.full_horizon_available.any())

    def test_saved_transform_supports_imputed_unscaled_tree_inputs(self):
        train=pd.DataFrame({"team1_kd":[1.,np.nan],"team2_kd":[2.,3.]})
        prep=TrainOnlyPreprocessor(list(train)).fit(train)
        restored=TrainOnlyPreprocessor.from_dict(prep.as_dict())
        assert_frame_equal(prep.transform(train),restored.transform(train))
        unscaled=restored.transform(train,standardize=False)
        self.assertEqual(unscaled.team1_kd.iloc[1],2.)
        self.assertEqual(unscaled.team2_kd.iloc[1],3.)

    def test_sensitivity_run_does_not_overwrite_primary_prepared_data(self):
        self.assertEqual(publish_destination(FeatureConfig()),ROOT/"data/prepared")
        self.assertIsNone(publish_destination(FeatureConfig(availability_delay_hours=48)))
        self.assertIsNone(publish_destination(FeatureConfig(),reference_input=False))
        self.assertIsNone(publish_destination(FeatureConfig(),disabled=True))
        path=ROOT/"data/alternative_prepared"
        self.assertEqual(publish_destination(FeatureConfig(player_days=30),requested=path),path)


if __name__=="__main__":
    unittest.main()
