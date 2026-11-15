"""EDA-ready units and denominators. No hypothesis tests or model selection."""
from hashlib import sha256
import numpy as np
import pandas as pd


def event_key(name):
    return "event:"+sha256(str(name).strip().casefold().encode()).hexdigest()[:16]


def prepare_eda(clean, labels, legacy_series_ids, aligned_series_ids):
    source=clean.maps.loc[clean.maps.in_wanted].copy()
    m=source[["map_key","series_id","tournament","series_start","map_name_clean","score1_game","score2_game","rounds","team1_key","team2_key","source_y","roster_valid","status_evidence"]].copy()
    m["event_id"]=m.tournament.map(event_key)
    m["calendar_year"]=m.series_start.dt.year
    m["calendar_half"]=m.calendar_year.astype(str)+"-H"+((m.series_start.dt.month-1)//6+1).astype(str)
    m["round_margin"]=(m.score1_game-m.score2_game).abs()
    m["overtime"]=m[["score1_game","score2_game"]].max(axis=1).ge(16)
    winner=m[["score1_game","score2_game"]].max(axis=1)
    m["ot_blocks"]=np.where(m.overtime,(winner-13)//3,0).astype(int)
    m["ot_rounds"]=np.where(m.overtime,m["rounds"]-24,0).astype(int)
    m["regulation_rounds"]=np.where(m.overtime,24,m["rounds"]).astype(int)
    m["regulation_only_margin"]=m.round_margin.where(~m.overtime)
    m["map_minutes"]=np.nan
    m["ot_minutes"]=np.nan
    for c in ("venue_kind","stage","actual_map_pool_era","patch_version"):
        m[c]="unknown"
    m["veto_role"]="unknown"
    m["occurrence_observed"]=True
    m["active_pick_verified"]=False

    s=clean.series.loc[clean.series.series_id.isin({str(x) for x in legacy_series_ids})].copy()
    s["in_aligned_map_cohort"]=s.series_id.isin({str(x) for x in aligned_series_ids})
    s["event_id"]=s.tournament.map(event_key)
    s["series_start"]=pd.to_datetime(s.datetime,utc=True)
    s["calendar_year"]=s.series_start.dt.year
    s["calendar_half"]=s.calendar_year.astype(str)+"-H"+((s.series_start.dt.month-1)//6+1).astype(str)
    s["bo3_eligible"]=s.bestOf.eq(3)&s.series_score_usable
    s["bo3_maps_from_score"]=(s.score1_match+s.score2_match).where(s.bo3_eligible)
    s["bo3_length_class"]=np.select([s.bo3_eligible&s.bo3_maps_from_score.eq(2),s.bo3_eligible&s.bo3_maps_from_score.eq(3)], ["sweep","full"],default="not_eligible")
    for c in ("venue_kind","stage","actual_map_pool_era"):
        s[c]="unknown"

    p=labels.merge(m[["map_key","event_id","tournament","calendar_year","calendar_half","actual_map_pool_era","stage","venue_kind"]],on="map_key",how="left",validate="many_to_one")
    p["kd"]=p.kills.div(p.deaths.where(p.deaths.gt(0))).where(p.valid_kd)
    p["kda"]=(p.kills+p.assists).div(p.deaths.where(p.deaths.gt(0))).where(p.valid_kd&p.valid_apr)
    kills_ok=p.identity_valid&p.kills.between(0,5*p["rounds"])&p.kills.mod(1).eq(0)
    deaths_ok=p.identity_valid&p.deaths.between(0,p["rounds"])&p.deaths.mod(1).eq(0)
    p["kpr"]=p.kills.div(p["rounds"]).where(kills_ok)
    p["apr"]=p.assists.div(p["rounds"]).where(p.valid_apr)
    p["kast_fraction"]=p.kast.div(100).where(p.valid_kast)
    p["adr_valid"]=p.adr.where(p.valid_adr)
    p["survival_fraction_full_map_assumption"]=(1-p.deaths.div(p["rounds"])).where(deaths_ok)
    p["approx_damage"]=p.adr_valid*p["rounds"]
    p["approx_damage_per_kill"]=p.approx_damage.div(p.kills.where(p.kills.gt(0))).where(kills_ok)
    p["kd_zero_death_undefined"]=p.valid_kd&p.deaths.eq(0)
    end=m.series_start.max().normalize()+pd.Timedelta(days=1)
    p["in_snapshot_recent90"]=p.series_start.ge(end-pd.Timedelta(days=90))&p.series_start.lt(end)
    p["eda_end_exclusive_utc"]=end
    p["is_prediction_input"]=False
    # Sample counts and memberships support later radar/diversity analysis.
    # No best/worst player, P90 reference, hypothesis test, or CI is selected here.
    windows=[]
    for window,part in (("study_period",p),("snapshot_recent90",p.loc[p.in_snapshot_recent90])):
        counts=part.groupby("player_id").agg(n_maps=("map_key","nunique"),n_series=("series_id","nunique"),
                                               n_events=("event_id","nunique"),observed_rounds=("rounds","sum"),
                                               known_role_maps=("role_primary_5",lambda x:int(x.ne("unknown").sum())))
        for metric,flag in (("kd","valid_kd"),("apr","valid_apr"),("kast","valid_kast"),("adr","valid_adr")):
            valid=part.loc[part[flag]]
            n=valid.groupby("player_id").map_key.nunique()
            rounds_=valid.groupby("player_id")["rounds"].sum()
            counts[metric+"_valid_maps"]=n.reindex(counts.index,fill_value=0)
            counts[metric+"_valid_rounds"]=rounds_.reindex(counts.index,fill_value=0)
        counts["radar_sample_gate"]=counts[[x+"_valid_maps" for x in ("kd","apr","kast","adr")]].min(axis=1).ge(20)&counts[[x+"_valid_rounds" for x in ("kd","apr","kast","adr")]].min(axis=1).ge(400)
        counts["window"]=window
        counts["window_end_exclusive_utc"]=end
        windows.append(counts.reset_index())
    role_counts=p.groupby(["player_id","calendar_half","role_primary_5"],dropna=False).size().reset_index(name="player_maps")
    requirements=pd.DataFrame([
        ("event/stage","stage",False,"Match-level evidence needed for stage comparisons"),
        ("map pool/patch","actual_map_pool_era",False,"Use TO adoption; client-date proxy is insufficient"),
        ("LAN/online","venue_kind",False,"Event name does not establish venue/stage"),
        ("veto","acting_team/pick/ban/decider",False,"Occurrence is available; active pick is not"),
        ("time","map/OT start/end",False,"Round counts available; minutes unavailable"),
        ("player","DOB",False,"No DOB in latest source; raw X15 remains missing"),
        ("communication","verified language/native share",False,"Country proxy retained outside main X"),
        ("roles","player-map primary role",True,"Unique period join; retrospective scouting estimates")
    ],columns=["domain","required_field","source_available","handling"])
    return {"eda_maps":m,"eda_series":s,"eda_player_map":p,
            "eda_player_sample_counts":pd.concat(windows,ignore_index=True),
            "eda_role_window_counts":role_counts,"metadata_requirements":requirements}
