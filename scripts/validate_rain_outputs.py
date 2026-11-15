"""Independently validate saved data, rates and train-only preprocessing."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.features import ALL_FEATURES,swap_raw_features


def table(data,name,**kwargs):
    path=data/(name+".csv")
    if not path.exists():
        path=data/(name+".csv.gz")
    return pd.read_csv(path,**kwargs)


def validate(data,reports,source):
    manifest=json.loads((reports/'run_manifest.json').read_text())
    audit=json.loads((reports/'data_audit.json').read_text())
    for name,digest in manifest['input_files_sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    for name,digest in manifest['pipeline_sha256'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    X=table(data,'features_X_raw')
    y=table(data,'targets_y')
    f=table(data,'feature_snapshots',parse_dates=['series_start'])
    maps=table(data,'maps_clean',parse_dates=['series_start'],dtype={'series_id':'string'})
    players=table(data,'player_map_history',parse_dates=['series_start'],dtype={'series_id':'string','player_id':'string'})
    splits=table(data,'split_manifest',parse_dates=['series_start','model_fit_cutoff'],dtype={'series_id':'string'})
    inner=table(data,'inner_split_manifest',parse_dates=['series_start','model_fit_cutoff'],dtype={'series_id':'string'})
    quarantine=table(data,'maps_quarantine')
    assert X.columns.tolist()==['map_key']+ALL_FEATURES
    assert X.map_key.is_unique and y.map_key.is_unique and X.map_key.equals(y.map_key)
    swapped=table(data,'features_X_swapped_raw')
    assert swapped.map_key.equals(X.map_key)
    assert np.allclose(swapped[ALL_FEATURES],swap_raw_features(X)[ALL_FEATURES],equal_nan=True)
    assert len(X)==audit['target_rows'] and len(maps)==audit['data']['valid_score_maps']
    assert set(X.map_key)==set(maps.loc[maps.in_wanted&maps.roster_valid,'map_key'])
    unknown=quarantine.loc[~quarantine.score_plausible]
    assert unknown.source_y.isna().all() and unknown.y.isna().all()
    m=maps.set_index('map_key').loc[y.map_key]
    expected=np.where(m.flip_teams,m.score2_game>m.score1_game,m.score1_game>m.score2_game).astype(int)
    assert np.array_equal(expected,y.y.to_numpy())
    for (_,horizon),s in splits.groupby(['fold','horizon']):
        assert s.groupby('series_id').split.nunique().le(1).all()
        train=s.loc[s.split.eq('train')]
        assert ((train.series_start+pd.Timedelta(hours=manifest['feature_config']['availability_delay_hours']))<train.model_fit_cutoff).all()
    for (fold,horizon,inner_id),s in inner.groupby(['fold','horizon','inner_id']):
        allowed=set(splits.loc[splits.fold.eq(fold)&splits.horizon.eq(horizon)&splits.split.eq('train'),'map_key'])
        assert set(s.map_key)<=allowed
        assert s.groupby('series_id').split.nunique().le(1).all()
        train=s.loc[s.split.eq('train')]
        assert ((train.series_start+pd.Timedelta(hours=manifest['feature_config']['availability_delay_hours']))<train.model_fit_cutoff).all()
    # These saved-data formula checks cover the default uniform baseline.
    cfg=manifest['feature_config'];rate_checks=0
    for i in sorted(set([0,len(f)//2,len(f)-1])):
        target=f.iloc[i];src=maps.loc[maps.map_key.eq(target.map_key)].iloc[0];time=target.series_start
        h=players.loc[(players.series_start+pd.Timedelta(hours=cfg['availability_delay_hours'])<time)
                      &players.series_start.ge(time-pd.Timedelta(days=cfg['prior_days']))&players.series_id.ne(str(src.series_id))]
        kd=h.loc[h.valid_kd];k0=kd.kills.sum()/kd['rounds'].sum();d0=kd.deaths.sum()/kd['rounds'].sum()
        prior={}
        for metric in ['apr','kast','adr']:
            v=h.loc[h['valid_'+metric]]
            num=v.assists.sum() if metric=='apr' else (v['rounds']*v[metric]*(.01 if metric=='kast' else 1)).sum()
            prior[metric]=num/v['rounds'].sum()
        for out_side,source_side in enumerate(([2,1] if src.flip_teams else [1,2]),1):
            values={metric:[] for metric in ['kd','apr','kast','adr']}
            for pid in src[f'roster{source_side}'].split('|'):
                ph=h.loc[h.player_id.eq(pid)&h.series_start.ge(time-pd.Timedelta(days=cfg['player_days']))]
                age=(time-ph.series_start).dt.total_seconds().to_numpy()/86400
                weights=pd.Series(np.ones(len(ph)) if cfg['half_life_days'] is None else np.exp2(-age/cfg['half_life_days']),index=ph.index)
                for metric in values:
                    v=ph.loc[ph['valid_'+metric]];w=weights.loc[v.index];r0=cfg['pseudo_rounds']
                    if metric=='kd':
                        estimate=((w*v.kills).sum()+r0*k0)/((w*v.deaths).sum()+r0*d0)
                    else:
                        num=(w*v.assists).sum() if metric=='apr' else (w*v['rounds']*v[metric]*(.01 if metric=='kast' else 1)).sum()
                        estimate=(num+r0*prior[metric])/((w*v['rounds']).sum()+r0)
                    values[metric].append(estimate)
            for metric,vals in values.items():
                assert np.isclose(np.mean(vals),target[f'team{out_side}_{metric}'],rtol=1e-9,atol=1e-9)
                rate_checks+=1
    roles=table(data,'wanted_player_map_labels',dtype={'player_id':'string'})
    assert len(roles)==10*len(X) and not roles.duplicated(['map_key','player_id']).any()
    assert not roles.role_usable_for_pregame.any()
    assert len(table(data,'historical_opponent_context'))==2*len(maps)
    assert audit['annotations']['role_phase_count_mismatches']==0
    assert audit['annotations']['lineup_count_mismatches']==0
    eda_maps=table(data,'eda_maps')
    assert len(eda_maps)==len(X)
    assert eda_maps['rounds'].eq(eda_maps.score1_game+eda_maps.score2_game).all()
    assert eda_maps.ot_blocks.eq(np.ceil(eda_maps.ot_rounds/6)).all()
    assert eda_maps.map_minutes.isna().all()
    eda_series=table(data,'eda_series')
    assert len(eda_series)==audit['eda_series_rows']
    assert int((~eda_series.in_aligned_map_cohort).sum())==audit['alignment']['series_without_aligned_maps']
    parameter_checks=0
    states=sorted((data/'preprocessing').rglob('*.json'))
    assert len(states)==audit['preprocessing_state_count']
    for file in states:
        s=json.loads(file.read_text())
        source_manifest=inner if s['level']=='inner' else splits
        selected=source_manifest.fold.eq(s['fold'])&source_manifest.horizon.eq(s['training_horizon'])&source_manifest.split.eq('train')
        if s['level']=='inner':
            selected &= source_manifest.inner_id.eq(s['inner_id'])
        trainkeys=set(source_manifest.loc[selected,'map_key'])
        assert len(trainkeys)==s['training_maps']
        assert sha256('\n'.join(sorted(trainkeys)).encode()).hexdigest()==s['training_keys_sha256']
        train=f.loc[f.map_key.isin(trainkeys)]
        for column,p in s['parameters'].items():
            vals=train[p['pooled_columns']].to_numpy(dtype=float).ravel();vals=vals[np.isfinite(vals)]
            median=0. if column=='native_language_diff' else np.median(vals)
            complete=train[p['pooled_columns']].fillna(median).to_numpy(dtype=float).ravel()
            assert np.isclose(p['median'],median,rtol=1e-9,atol=1e-9)
            assert np.isclose(p['mean'],complete.mean(),rtol=1e-9,atol=1e-9)
            assert np.isclose(p['std'],complete.std(),rtol=1e-9,atol=1e-9)
            parameter_checks+=1
    published=ROOT/'data/prepared'
    published_manifest=json.loads((published/'dataset_manifest.json').read_text())
    for entry in published_manifest['files']:
        assert sha256((published/entry['path']).read_bytes()).hexdigest()==entry['sha256']
    result={'status':'passed','source_csv_sha256_unchanged':True,'current_code_hashes_match_run':True,
            'X_exact_allowlist':True,'target_labels_match_map_scores':True,'unknown_quarantine_labels_remain_missing':True,
            'whole_series_splits':True,'nested_splits_exclude_outer_evaluation':True,'swapped_raw_feature_contract':True,
            'training_labels_available_before_fit':True,'independent_rate_formula_checks':rate_checks,
            'independent_preprocessing_parameter_checks':parameter_checks,'role_join_one_row_per_player_map':True,
            'preprocessing_states_validated':len(states),'published_files_hash_verified':len(published_manifest['files']),
            'win_models_trained':False,'reserved_test_scores_examined':False}
    (reports/'final_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed/rain_v2')
    parser.add_argument('--reports',type=Path,default=ROOT/'reports/rain_data_v2')
    parser.add_argument('--input',type=Path,default=ROOT/'Final csv')
    args=parser.parse_args()
    if not args.output.exists():
        args.output=ROOT/'data/prepared'
    validate(args.output,args.reports,args.input)
