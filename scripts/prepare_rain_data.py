"""Prepare the current aligned CS2 dataset and immutable Tier 1 history."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.alignment import load_aligned_source
from src.data import load_inputs,clean_data,attach_william_labels,audit_selection
from src.eda import prepare_eda
from src.features import FeatureConfig,build_features,validate_lineage,ALL_FEATURES,FEATURE_BLOCKS,swap_raw_features
from src.opponents import build_opponent_context,player_schedule_snapshots
from src.preprocessing import TrainOnlyPreprocessor
from src.splits import build_split_manifest,build_inner_split_manifest


def write_json(value,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(frame,path,compressed=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding="utf-8",float_format="%.12g")
    if compressed:
        frame.to_csv(str(path)+".gz",index=False,encoding="utf-8",float_format="%.12g",compression={"method":"gzip","mtime":0})


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def publish_destination(config,requested=None,disabled=False,reference_input=True):
    if disabled:
        return None
    if requested is not None:
        return Path(requested).resolve()
    return ROOT/"data/prepared" if config==FeatureConfig() and reference_input else None


def fit_preprocessing(snapshots,outer,inner,output,default_horizon):
    summaries=[]
    for level,manifest in (("outer",outer),("inner",inner)):
        group_columns=["fold","horizon"]+(["inner_id"] if level=="inner" else [])
        for group,rows in manifest.groupby(group_columns,sort=False):
            fold,horizon=group[:2]
            train_keys=rows.loc[rows.split.eq("train"),"map_key"]
            train=snapshots.loc[snapshots.map_key.isin(set(train_keys))]
            if train.empty:
                raise ValueError(f"No training rows in {level} {group}")
            suffix=Path(level)/fold/horizon
            if level=="inner":
                suffix=suffix/group[2]
            for block,columns in FEATURE_BLOCKS.items():
                prep=TrainOnlyPreprocessor(columns).fit(train)
                state=prep.as_dict()
                state.update(level=level,fold=fold,training_horizon=horizon,block=block,
                             training_maps=len(train),fit_cutoff=str(rows.model_fit_cutoff.iloc[0]),
                             full_horizon_available=bool(rows.full_horizon_available.iloc[0]),
                             training_keys_sha256=sha256("\n".join(sorted(train_keys)).encode()).hexdigest())
                if level=="inner":
                    state["inner_id"]=group[2]
                    state["inner_prefix_calendar_months"]=int(rows.inner_prefix_calendar_months.iloc[0])
                write_json(state,output/"preprocessing"/suffix/(block+".json"))
                summaries.append({key:state[key] for key in ("level","fold","training_horizon","block","training_maps","full_horizon_available")}|{"active_columns":len(prep.parameters),"inactive":prep.inactive})
                if level=="outer" and horizon==default_horizon:
                    frame=snapshots.set_index("map_key").loc[rows.map_key].reset_index()
                    for label,values in (("X",frame),("X_swapped",swap_raw_features(frame))):
                        X=prep.transform(values)
                        X.insert(0,"map_key",frame.map_key.to_numpy())
                        write_csv(X,output/"matrices"/fold/(block+"_"+label+".csv"),compressed=False)
    return summaries


def publish_curated(output,reports,publish):
    names=[
        "features_X_raw.csv","features_X_swapped_raw.csv","targets_y.csv","feature_snapshots.csv","feature_lineage.csv",
        "split_manifest.csv.gz","inner_split_manifest.csv.gz","wanted_target_manifest.csv","team_crosswalk.csv.gz",
        "maps_clean.csv.gz","maps_quarantine.csv.gz","series_clean.csv.gz","player_map_history.csv.gz","team_map_history.csv.gz",
        "player_feature_snapshots.csv.gz","wanted_player_map_labels.csv.gz","wanted_lineup_proxies.csv.gz","historical_opponent_context.csv.gz",
        "player_schedule_snapshots.csv.gz","eda_maps.csv","eda_series.csv","eda_player_map.csv.gz",
        "eda_player_sample_counts.csv","eda_role_window_counts.csv","metadata_requirements.csv"]
    sources=[output/name for name in names]+sorted((output/"preprocessing").rglob("*.json"))
    publish.mkdir(parents=True,exist_ok=True)
    previous=publish/"dataset_manifest.json"
    if previous.exists():
        old=json.loads(previous.read_text())
        desired={str(path.relative_to(output)) for path in sources}
        for entry in old.get("files",[]):
            if entry["path"] not in desired:
                stale=publish/entry["path"]
                if stale.is_file():
                    stale.unlink()
    entries=[]
    for source in sources:
        relative=source.relative_to(output)
        target=publish/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        entries.append({"path":str(relative),"bytes":target.stat().st_size,"sha256":sha(target)})
    write_json({"schema_version":2,"source_folder":"Final csv","target_unit":"one played map",
                "full_build_directory":str(output.relative_to(ROOT)),"reports":str(reports.relative_to(ROOT)),
                "files":entries,"history_membership_registry":"regenerate with scripts/prepare_rain_data.py; summary and digest in reports"},
               publish/"dataset_manifest.json")
    return entries


def run(args):
    started=time.monotonic()
    output,reports=args.output.resolve(),args.reports.resolve()
    output.mkdir(parents=True,exist_ok=True)
    reports.mkdir(parents=True,exist_ok=True)
    archive=load_inputs(args.raw_input)
    inputs,ids,registry,repairs,alignment=load_aligned_source(args.input,archive)
    input_paths=sorted(args.raw_input.glob("*.csv"))+sorted(args.input.glob("*.csv"))
    input_hashes={str(path.resolve().relative_to(ROOT)):sha(path) for path in input_paths}
    clean=clean_data(inputs["raw"],inputs["wanted"],canonical_ids=ids)
    roles,lineups,ambiguities,annotation=attach_william_labels(clean.players,inputs["players"],inputs["teams"])
    selection,by_event,by_year,removed=audit_selection(inputs["raw_original"],inputs["legacy_wanted"],inputs["events"])
    settings=json.loads((ROOT/"config/rain_data.json").read_text())
    config=FeatureConfig(player_days=args.player_days,half_life_days=args.half_life,
                         availability_delay_hours=args.delay_hours,pseudo_rounds=args.pseudo_rounds)
    publish_folder=publish_destination(config,args.publish,args.no_publish,
                                       args.input.resolve()==(ROOT/"Final csv").resolve())
    optional={}
    for name in ("player_biographies","verified_communications"):
        path=ROOT/"data/annotations"/(name+".csv")
        optional[name]=pd.read_csv(path,dtype={"player_id":"string"}) if path.exists() else None
        if path.exists():
            input_hashes[str(path.relative_to(ROOT))]=sha(path)
    result=build_features(clean,config,biographies=optional["player_biographies"],communications=optional["verified_communications"])
    lineage=validate_lineage(result,clean,config)
    snapshots=result.snapshots
    opponent=build_opponent_context(clean,config)
    schedules=player_schedule_snapshots(clean,result.player_snapshots,opponent,config)
    outer,split_summary=build_split_manifest(snapshots,config.availability_delay_hours,settings["target_scope_start"])
    inner=build_inner_split_manifest(snapshots,outer,config.availability_delay_hours)
    eda=prepare_eda(clean,roles,set(inputs["legacy_wanted"].match_id),set(inputs["wanted"].match_id))
    tables={"maps_clean":clean.maps,"maps_quarantine":clean.quarantine,"player_map_history":clean.players,
            "team_map_history":clean.teams,"series_clean":clean.series,"team_crosswalk":clean.crosswalk,
            "wanted_target_manifest":clean.targets,"wanted_player_map_labels":roles,"wanted_lineup_proxies":lineups,
            "player_feature_snapshots":result.player_snapshots,"feature_snapshots":snapshots,"feature_lineage":result.lineage,
            "split_manifest":outer,"inner_split_manifest":inner,"historical_opponent_context":opponent,
            "player_schedule_snapshots":schedules,**eda}
    for name,frame in tables.items():
        write_csv(frame,output/(name+".csv"))
    X=snapshots[["map_key"]+ALL_FEATURES]
    write_csv(X,output/"features_X_raw.csv")
    write_csv(swap_raw_features(X),output/"features_X_swapped_raw.csv")
    write_csv(snapshots[["map_key","y"]],output/"targets_y.csv")
    with (output/"history_sets.jsonl.gz").open("wb") as binary:
        with gzip.GzipFile(fileobj=binary,mode="wb",filename="",mtime=0) as zipped:
            with io.TextIOWrapper(zipped,encoding="utf-8") as stream:
                for key,value in result.history_sets.items():
                    stream.write(json.dumps({"history_set_id":key,"map_keys":value},separators=(",",":"))+"\n")
    preprocessing=fit_preprocessing(snapshots,outer,inner,output,settings["default_training_horizon"])
    for name,frame in {"alignment_repairs":repairs,"canonical_team_registry":registry,"role_interval_ambiguities":ambiguities,
                       "selection_by_event":by_event,"selection_by_year":by_year,"selection_removed_series":removed,
                       "split_summary":split_summary,"metadata_requirements":eda["metadata_requirements"]}.items():
        write_csv(frame,reports/(name+".csv"),compressed=False)
    coverage=pd.DataFrame([{"feature":c,"nonmissing":int(X[c].notna().sum()),"total":len(X),"missing_fraction":float(X[c].isna().mean())} for c in ALL_FEATURES])
    write_csv(coverage,reports/"feature_coverage.csv",compressed=False)
    write_json(selection,reports/"selection_audit.json")
    write_json(alignment,reports/"alignment_audit.json")
    default_states=[x for x in preprocessing if x["level"]=="outer" and x["training_horizon"]==settings["default_training_horizon"]]
    audit={"schema_version":2,"config":asdict(config),"data":clean.audit,"alignment":alignment,"annotations":annotation,
           "lineage":lineage,"preprocessing":default_states,"preprocessing_state_count":len(preprocessing),
           "target_rows":len(snapshots),"target_series":int(snapshots.series_id.nunique()),
           "eda_series_rows":len(eda["eda_series"]),"eda_player_map_rows":len(roles),
           "formal_primary_rows":int(snapshots.formal_primary_eligible.sum()),
           "first_target_utc":str(snapshots.series_start.min()),"last_target_utc":str(snapshots.series_start.max()),
           "model_training_performed":False,"test_performance_examined":False}
    write_json(audit,reports/"data_audit.json")
    before=archive["wanted"].loc[~archive["wanted"].is_total]
    duplicate_versions=[]
    alignment_folder=ROOT/"Player Roles - William"
    for path in sorted(args.input.glob("*.csv")):
        older=alignment_folder/path.name
        if older.exists():
            duplicate_versions.append({"file":path.name,"same_values_as_11_14":pd.read_csv(path).equals(pd.read_csv(older))})
    write_csv(pd.DataFrame(duplicate_versions),reports/"upstream_duplicate_versions.csv",compressed=False)
    for relative,digest in input_hashes.items():
        if sha(ROOT/relative)!=digest:
            raise AssertionError("Source changed during run: "+relative)
    code=sorted((ROOT/"src").glob("*.py"))+[Path(__file__).resolve(),ROOT/"config/rain_data.json"]
    commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    manifest={"repository":"Q1ngX1/26-fall-datalearn-cs2","base_commit":commit,
              "data_source_commit":settings["data_source_commit"],"input_files_sha256":input_hashes,
              "source_sha256":{path.name:sha(path) for path in args.input.glob("*.csv")},
              "pipeline_sha256":{str(path.relative_to(ROOT)):sha(path) for path in code},"feature_config":asdict(config),
              "versions":{"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__},
              "settings":settings,"raw_sources_unchanged":True}
    write_json(manifest,reports/"run_manifest.json")
    write_json({"sets":len(result.history_sets),"registry_sha256":sha(output/"history_sets.jsonl.gz"),**lineage},reports/"lineage_registry_summary.json")
    checklist=[
        ("latest aligned inputs / source hashes","implemented","Final csv; older version audited, never concatenated"),
        ("stable map/series/player/team keys","implemented","76 supplied canonical team IDs; provisional fallback outside target names"),
        ("map outcomes / quarantines / repair ledger","implemented","All outcomes rederived; adjudicated maps require review"),
        ("Part I map/series/player units","implemented","EDA units and metric-specific denominators; 51 summary-only series preserved"),
        ("role / roster / nationality joins","implemented","Unique period join; retrospective labels remain outside X"),
        ("16 candidate predictors + quality flags","implemented_input_missing","DOB/verified communication unavailable; X15/X16 remain NA"),
        ("as-of priors / windows / availability","implemented","Series frozen; 24h proxy; CLI supports 48h and planned lookbacks"),
        ("outer + inner chronological splits","implemented","6/12/18/24m and fixed starts; incomplete horizons explicit"),
        ("A/B/C/D / train-only transforms / swaps","implemented","Outer and inner configs; original/swapped matrices share state"),
        ("LAN / stage / TO pool / veto / real minutes","external_input_missing","Unknown retained; requirements table provided"),
        ("hypothesis tests / fitted player ratings / win models","analysis_later","No model training or reserved-test performance inspected")]
    write_csv(pd.DataFrame(checklist,columns=["plan_step","status","evidence"]),reports/"plan_completion.csv",compressed=False)
    report=f"""# Rain preprocessing integration V2
2026-11-15. Data source commit: {settings['data_source_commit']}. Main source: Final csv.

## Prepared data
- {len(snapshots):,} target maps, {int(snapshots.series_id.nunique()):,} target series; {len(roles):,} player-map rows.
- {alignment['filled_map_names']} map names and {alignment['filled_map_scores']} missing score pairs supplied by upstream are now used; the repair ledger records {len(repairs)} changed context cells.
- All player performance values match the archive. No median-filled or series-aggregate stats were imported into map history.
- {clean.audit['wanted_map_label_conflicts']} original source flags disagree with the repaired map outcome; all map labels are independently rederived.
- {alignment['provided_canonical_teams']} supplied canonical team IDs are integrated. Eternal Fire and Aurora remain separate organizations.
- {len(eda['eda_series'])} series remain available for independent EDA, including {alignment['series_without_aligned_maps']} without aligned map observations; summary player totals never become map data.
- Four feature blocks, original/swapped inputs, outer and inner train-only preprocessing: {len(preprocessing)} states.
- Historical membership checks: {lineage['history_memberships_checked']:,}; same-series and future-availability violations: zero.

## Coverage and unresolved source facts
DOB and verified actual communication language are absent. The 16-column candidate schema is preserved; all-missing training fields are inactive. Nationality is not language.
LAN/stage, actual TO pool/patch, veto, participation rounds, map end and real stats-publication times remain unverified. Minutes and active-pick indicators are not invented.
Current outputs support retrospective all-environment research. Confirmed prospective/LAN primary eligibility remains zero until evidence is supplied.
Roles uniquely match {annotation['role_join_matched']:,} rows; five-role unknown rows: {annotation['five_role_unknown']:,}. Role facts are period scouting estimates.

## Selection and validation boundaries
The latest target map keys are unchanged. The earlier team-volume rule removed {selection['series_removed']} series ({selection['series_removed_fraction']:.2%}) and {selection['maps_removed']} maps ({selection['maps_removed_fraction']:.2%}) inside the 47-event list.
The rule uses full-period participation; conditional-sample and new-team limitations persist. No prediction-error benefit from this filter is claimed.
Wanted targets start in 2025, so some 18/24m outer windows are incomplete. Inner prefixes are shorter again; their actual calendar span and completeness are explicit.
EDA-ready metric rows are separate from pregame X. No hypothesis tests, new rating model, win-model fitting, or reserved-test scoring are performed here.

## Handoff
Committed handoff tables and fitted preprocessing states: data/prepared/.
Full local build, matrices and exact historical memberships: data/processed/rain_v2/.
Run python scripts/prepare_rain_data.py, python -m unittest discover -s tests -v, then python scripts/validate_rain_outputs.py.
"""
    (reports/"integration_report.md").write_text(report,encoding="utf-8")
    published=publish_curated(output,reports,publish_folder) if publish_folder is not None else []
    print(json.dumps({"target_maps":len(snapshots),"target_series":int(snapshots.series_id.nunique()),"player_map_rows":len(roles),
                      "preprocessing_states":len(preprocessing),"published_files":len(published),
                      "seconds":round(time.monotonic()-started,2)},ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"Final csv")
    parser.add_argument("--raw-input",type=Path,default=ROOT/"11.13 William")
    parser.add_argument("--output",type=Path,default=ROOT/"data/processed/rain_v2")
    parser.add_argument("--reports",type=Path,default=ROOT/"reports/rain_data_v2")
    parser.add_argument("--publish",type=Path,default=None)
    parser.add_argument("--no-publish",action="store_true")
    parser.add_argument("--player-days",type=int,default=90,choices=[30,60,90,180])
    parser.add_argument("--half-life",type=float,default=None)
    parser.add_argument("--delay-hours",type=int,default=24,choices=[24,48])
    parser.add_argument("--pseudo-rounds",type=float,default=100)
    run(parser.parse_args())
