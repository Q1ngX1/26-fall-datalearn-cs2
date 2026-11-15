"""Optional schedule context for researching opponent-adjusted performance.

These are causal historical summaries, not a fitted adjusted-KD rating. They
are exported separately and never silently appended to the main 16 predictors.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .features import FeatureConfig,history_before


def build_opponent_context(clean,config=FeatureConfig()):
    groups=dict(tuple(clean.teams.groupby("team_key",sort=False)))
    empty=clean.teams.iloc[:0]
    cache={}

    def form(team,time,series):
        key=(team,time,series)
        if key not in cache:
            h=history_before(groups.get(team,empty),time,180,config.availability_delay_hours,series)
            cache[key]=((h.win.sum()+5)/(len(h)+10),len(h))
        return cache[key]

    rows=[]
    for q in clean.teams.itertuples():
        own,own_n=form(q.team_key,q.series_start,q.series_id)
        opp,opp_n=form(q.opponent_team_key,q.series_start,q.series_id)
        rows.append({"map_key":q.map_key,"series_id":q.series_id,"series_start":q.series_start,
                     "team_key":q.team_key,"opponent_team_key":q.opponent_team_key,
                     "own_form_180_before_map":float(own),"own_form_history_maps":own_n,
                     "opponent_form_180_before_map":float(opp),"opponent_form_history_maps":opp_n,
                     "availability_delay_hours":config.availability_delay_hours})
    return pd.DataFrame(rows)


def player_schedule_snapshots(clean,player_snapshots,context,config=FeatureConfig()):
    history=clean.players.merge(context[["map_key","team_key","own_form_180_before_map","opponent_form_180_before_map","opponent_form_history_maps"]],on=["map_key","team_key"],how="left",validate="many_to_one")
    groups=dict(tuple(history.loc[history.valid_kd].groupby("player_id",sort=False)))
    empty=history.iloc[:0]
    rows=[]
    for q in player_snapshots.itertuples():
        h=history_before(groups.get(q.player_id,empty),q.series_start,config.player_days,config.availability_delay_hours,q.series_id)
        ages=(q.series_start-h.series_start).dt.total_seconds().to_numpy()/86400
        weights=np.ones(len(h)) if config.half_life_days is None else np.exp2(-ages/config.half_life_days)
        exposure=weights*h.rounds.to_numpy()
        den=exposure.sum()
        row={"series_id":q.series_id,"series_start":q.series_start,"team_key":q.team_key,"player_id":q.player_id,
             "valid_kd_history_maps":len(h),"weighted_rounds":float(den),"candidate_only_not_in_main_X":True}
        for c in ("own_form_180_before_map","opponent_form_180_before_map"):
            row["schedule_mean_"+c]=float(np.dot(exposure,h[c])/den) if den>0 else np.nan
        row["opponent_cold_prior_round_fraction"]=float(np.dot(exposure,h.opponent_form_history_maps.eq(0))/den) if den>0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
